"""Streaming video rendering pipeline, batch orchestrator, and fast preview generator."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .ffmpeg_utils import (
    VIDEO_EXTENSIONS,
    can_use_cuda_decode,
    choose_audio_args,
    choose_video_encoder,
    extract_sample_frames,
    find_ffmpeg,
    probe_video,
)
from .gpu_pipeline import CudaNV12RVMCompositor, is_gpu_compositor_available
from .matte import MatteConfig, RVMMattingEngine, composite_frame
from .presets import (
    BackgroundProvider,
    ResolvedBackground,
    effective_style,
    get_default_preset_id,
    load_presets,
    prepare_static_background_pil,
    resolve_background,
    style_background_pil_image,
)

PROGRESS_FILENAME = ".studio_backdrop_progress.json"


@dataclass
class RenderOptions:
    background: str = "executive-walnut-office"
    speed: str = "balanced"
    matte_max_side: int = 1920
    bg_blur: Optional[float] = None         # None = use each preset's calibrated DSLR depth-of-field
    bg_brightness: Optional[float] = None   # None = use each preset's balanced exposure
    bg_zoom: Optional[float] = None         # None = use each preset's calibrated framing
    edge_tightness: float = 0.0
    white_despill: bool = True
    crf: int = 19
    prefer_hw_encode: bool = True
    threads: Optional[int] = None
    skip_existing: bool = True
    suffix: Optional[str] = None
    force_fps: Optional[str] = None
    quiet: bool = False


@dataclass
class VideoRenderResult:
    input_path: str
    output_path: str
    status: str  # "rendered", "skipped", "error"
    background: str
    width: int = 0
    height: int = 0
    matte_width: int = 0
    matte_height: int = 0
    fps: float = 0.0
    frames_processed: int = 0
    elapsed_sec: float = 0.0
    render_fps: float = 0.0
    audio_mode: str = ""
    video_encoder: str = ""
    error: Optional[str] = None


def _write_progress_atomic(progress_path: Optional[Path], payload: dict) -> None:
    if progress_path is None:
        return
    try:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress_path.with_name(f"{progress_path.name}.tmp")
        payload_out = {
            **payload,
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        tmp.write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
        tmp.replace(progress_path)
    except Exception:
        # Never fail a video render over a progress file write
        pass


def discover_videos(
    inputs: list[Path],
    recursive: bool = False,
    exclude_dir: Optional[Path] = None,
) -> list[Path]:
    """Expand file/directory inputs into a deterministic sorted list of video paths."""
    exclude_resolved = exclude_dir.resolve() if exclude_dir else None
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = raw.expanduser()
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(iterator):
                if not child.is_file():
                    continue
                if child.name.startswith(".") or ".tmp." in child.name:
                    continue
                if child.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                rc = child.resolve()
                if exclude_resolved is not None:
                    try:
                        rc.relative_to(exclude_resolved)
                        continue
                    except ValueError:
                        pass
                if rc not in seen:
                    seen.add(rc)
                    found.append(child)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")

    return found


def render_single_video(
    input_path: Path,
    output_path: Path,
    resolved_bg: ResolvedBackground,
    engine: RVMMattingEngine,
    options: RenderOptions,
    ffmpeg_bin: Optional[str] = None,
    video_enc_args: Optional[list[str]] = None,
    progress_path: Optional[Path] = None,
    batch_index: int = 1,
    batch_total: int = 1,
) -> VideoRenderResult:
    """Stream-process one video with overlapped Decode -> ONNX/Composite -> Encode queues."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if options.skip_existing and output_path.is_file() and output_path.stat().st_size > 1024:
        return VideoRenderResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="skipped",
            background=resolved_bg.label,
        )

    ffmpeg_bin = ffmpeg_bin or find_ffmpeg()
    info = probe_video(input_path)
    fps_str = options.force_fps or info.fps_str
    enc_args = video_enc_args or choose_video_encoder(
        ffmpeg_bin, prefer_hw=options.prefer_hw_encode, crf=options.crf
    )
    enc_name = enc_args[1] if len(enc_args) >= 2 else "unknown"
    audio_args, audio_mode = choose_audio_args(info)
    use_cuda_dec = can_use_cuda_decode(ffmpeg_bin, input_path)
    use_gpu_comp = is_gpu_compositor_available()

    matte_w, matte_h = engine.config.matte_dimensions_for(info.width, info.height)
    downsample_ratio = engine.config.downsample_ratio_for(matte_w, matte_h)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    if tmp_output.exists():
        tmp_output.unlink(missing_ok=True)

    # Decode stream: use NVIDIA NVDEC when available, skip no-op Lanczos scale when dimensions match,
    # and output native NV12 on CUDA GPU (half bandwidth, zero CPU swscale!) or RGB24 on CPU.
    raw_pix_fmt = "nv12" if use_gpu_comp else "rgb24"
    decode_cmd = [ffmpeg_bin, "-v", "error"]
    if use_cuda_dec:
        decode_cmd += ["-hwaccel", "cuda"]
    decode_cmd += ["-i", str(input_path), "-map", "0:v:0"]
    needs_scale = (info.raw_width != info.width) or (info.raw_height != info.height) or (info.rotation != 0)
    if needs_scale:
        decode_cmd += ["-vf", f"scale={info.width}:{info.height}:flags=lanczos"]
    decode_cmd += [
        "-r", fps_str,
        "-f", "rawvideo",
        "-pix_fmt", raw_pix_fmt,
        "pipe:1",
    ]

    # Encode stream: reads composited rawvideo from stdin (input 0) and copies
    # original audio directly from input_path (input 1) without touching the voice.
    color_tags = (
        ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
        if use_gpu_comp
        else []
    )
    encode_cmd = [
        ffmpeg_bin,
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", raw_pix_fmt,
        "-s", f"{info.width}x{info.height}",
        "-r", fps_str,
        "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0",
        *audio_args,
        *enc_args,
        *color_tags,
        "-video_track_timescale", "90000",
        "-movflags", "+faststart",
        str(tmp_output),
    ]

    if not options.quiet:
        prec = "fp16" if getattr(engine, "is_fp16", False) else "fp32"
        comp_mode = f"cuda-nv12-{prec}-iobinding" if use_gpu_comp else f"cpu-pillow-{prec}"
        dec_mode = "cuda-nvdec" if use_cuda_dec else "cpu"
        print(
            f"[studio-backdrop] Pipeline: {info.width}x{info.height} -> matte {matte_w}x{matte_h} "
            f"| compositor={comp_mode} | decode={dec_mode} | encode={enc_name} | audio={audio_mode}",
            file=sys.stderr,
            flush=True,
        )

    frame_bytes = (info.width * info.height * 3) // 2 if use_gpu_comp else (info.width * info.height * 3)
    engine.reset()

    t0 = time.monotonic()
    frames_done = 0
    dec_proc: Optional[subprocess.Popen[bytes]] = None
    enc_proc: Optional[subprocess.Popen[bytes]] = None

    _write_progress_atomic(
        progress_path,
        {
            "status": "running",
            "video": input_path.name,
            "video_index": batch_index,
            "videos_total": batch_total,
            "background": resolved_bg.label,
            "speed": options.speed,
            "width": info.width,
            "height": info.height,
            "matte_width": matte_w,
            "matte_height": matte_h,
            "video_encoder": enc_name,
            "audio_mode": audio_mode,
            "frames_done": 0,
            "frames_total_est": info.frame_count_est,
            "percent": 0.0,
            "render_fps": 0.0,
            "elapsed_sec": 0.0,
            "eta_sec": None,
        },
    )

    ring_size = 6 if use_gpu_comp else 2
    read_q: queue.Queue = queue.Queue(maxsize=ring_size)
    write_q: queue.Queue = queue.Queue(maxsize=ring_size)
    in_free_q: queue.Queue = queue.Queue(maxsize=ring_size)
    out_free_q: queue.Queue = queue.Queue(maxsize=ring_size)
    stop_event = threading.Event()
    worker_errors: list[Exception] = []

    def _drain_queue(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _put_with_stop(q: queue.Queue, item) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _get_with_stop(q: queue.Queue):
        while not stop_event.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                continue
        return None

    def _read_exact_into(stream, mv: memoryview) -> bool:
        total = len(mv)
        offset = 0
        while offset < total:
            n = stream.readinto(mv[offset:])
            if not n:
                return False
            offset += n
        return True

    try:
        with BackgroundProvider(
            resolved=resolved_bg,
            target_w=info.width,
            target_h=info.height,
            fps=info.fps,
            blur=options.bg_blur,
            brightness=options.bg_brightness,
            zoom=options.bg_zoom,
        ) as bg_provider:
            gpu_comp: Optional[CudaNV12RVMCompositor] = None
            if use_gpu_comp:
                gpu_comp = CudaNV12RVMCompositor(
                    engine=engine,
                    full_w=info.width,
                    full_h=info.height,
                    matte_w=matte_w,
                    matte_h=matte_h,
                    downsample_ratio=downsample_ratio,
                    white_despill=options.white_despill,
                    edge_tightness=options.edge_tightness,
                    static_bg_pil=bg_provider._static_frame,
                    ring_size=ring_size,
                )
                for s in range(ring_size):
                    in_free_q.put(s)
                    out_free_q.put(s)

            dec_proc = subprocess.Popen(
                decode_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=min(frame_bytes * 2, 64 * 1024 * 1024),
            )
            enc_proc = subprocess.Popen(
                encode_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=min(frame_bytes * 2, 64 * 1024 * 1024),
            )
            assert dec_proc.stdout is not None
            assert enc_proc.stdin is not None

            def _reader_worker() -> None:
                try:
                    assert dec_proc is not None and dec_proc.stdout is not None
                    if gpu_comp is not None:
                        while not stop_event.is_set():
                            slot = _get_with_stop(in_free_q)
                            if slot is None:
                                break
                            if not _read_exact_into(dec_proc.stdout, gpu_comp.pin_in_views[slot]):
                                in_free_q.put(slot)
                                break
                            if not _put_with_stop(read_q, slot):
                                in_free_q.put(slot)
                                break
                    else:
                        while not stop_event.is_set():
                            raw = dec_proc.stdout.read(frame_bytes)
                            if not raw or len(raw) < frame_bytes:
                                break
                            if not _put_with_stop(read_q, raw):
                                break
                except Exception as exc:
                    worker_errors.append(exc)
                    stop_event.set()
                finally:
                    # Signal EOF cleanly
                    try:
                        read_q.put(None, timeout=1.0)
                    except queue.Full:
                        pass

            def _writer_worker() -> None:
                try:
                    assert enc_proc is not None and enc_proc.stdin is not None
                    if gpu_comp is not None:
                        while True:
                            slot = write_q.get()
                            if slot is None:
                                break
                            enc_proc.stdin.write(gpu_comp.pin_out_views[slot])
                            out_free_q.put(slot)
                    else:
                        while True:
                            chunk = write_q.get()
                            if chunk is None:
                                break
                            enc_proc.stdin.write(chunk)
                except Exception as exc:
                    worker_errors.append(exc)
                    stop_event.set()
                finally:
                    try:
                        if enc_proc is not None and enc_proc.stdin is not None:
                            enc_proc.stdin.close()
                    except Exception:
                        pass

            reader_t = threading.Thread(target=_reader_worker, daemon=True)
            writer_t = threading.Thread(target=_writer_worker, daemon=True)
            reader_t.start()
            writer_t.start()

            last_log = t0
            while True:
                item_in = read_q.get()
                if item_in is None or stop_event.is_set():
                    break

                if gpu_comp is not None:
                    out_slot = _get_with_stop(out_free_q)
                    if out_slot is None:
                        in_free_q.put(item_in)
                        break
                    dyn_bg = bg_provider.next_frame() if resolved_bg.is_video else None
                    gpu_comp.process_slot(item_in, out_slot, dynamic_bg_pil=dyn_bg)
                    in_free_q.put(item_in)
                    if not _put_with_stop(write_q, out_slot):
                        out_free_q.put(out_slot)
                        break
                else:
                    frame = np.frombuffer(item_in, dtype=np.uint8).reshape(
                        (info.height, info.width, 3)
                    )
                    matte_in = engine.prepare_matte_input(frame, matte_w, matte_h)

                    if frames_done == 0:
                        engine.warmup_on_frame(matte_in, downsample_ratio)

                    fgr, pha = engine.step(matte_in, downsample_ratio)
                    bg_img = bg_provider.next_frame()
                    comp_pil = composite_frame(
                        src_rgb_u8=frame,
                        fgr_hw3=fgr,
                        pha_hw1=pha,
                        bg_source=bg_img,
                        white_despill=options.white_despill,
                        edge_tightness=options.edge_tightness,
                        return_pil=True,
                    )
                    assert isinstance(comp_pil, Image.Image)
                    if not _put_with_stop(write_q, comp_pil.tobytes()):
                        break
                frames_done += 1

                now = time.monotonic()
                if now - last_log >= 2.0:
                    elapsed = max(now - t0, 1e-6)
                    cur_fps = frames_done / elapsed
                    pct = (
                        min(99.9, round(frames_done * 100.0 / info.frame_count_est, 1))
                        if info.frame_count_est > 0
                        else 0.0
                    )
                    eta = (
                        round(
                            max(0.0, (info.frame_count_est - frames_done) / max(cur_fps, 0.05)),
                            1,
                        )
                        if info.frame_count_est > 0
                        else None
                    )
                    _write_progress_atomic(
                        progress_path,
                        {
                            "status": "running",
                            "video": input_path.name,
                            "video_index": batch_index,
                            "videos_total": batch_total,
                            "background": resolved_bg.label,
                            "speed": options.speed,
                            "width": info.width,
                            "height": info.height,
                            "matte_width": matte_w,
                            "matte_height": matte_h,
                            "video_encoder": enc_name,
                            "audio_mode": audio_mode,
                            "frames_done": frames_done,
                            "frames_total_est": info.frame_count_est,
                            "percent": pct,
                            "render_fps": round(cur_fps, 2),
                            "elapsed_sec": round(elapsed, 1),
                            "eta_sec": eta,
                        },
                    )
                    if not options.quiet:
                        is_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
                        prefix = "\r" if is_tty else ""
                        end_ch = "" if is_tty else "\n"
                        if info.frame_count_est > 0 and eta is not None:
                            print(
                                f"{prefix}[studio-backdrop] {input_path.name}: {pct:5.1f}% "
                                f"({frames_done}/{info.frame_count_est} frames, "
                                f"{cur_fps:.2f} fps, ETA {eta:.0f}s)",
                                end=end_ch,
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            print(
                                f"{prefix}[studio-backdrop] {input_path.name}: "
                                f"{frames_done} frames ({cur_fps:.2f} fps)",
                                end=end_ch,
                                file=sys.stderr,
                                flush=True,
                            )
                    last_log = now

            # Signal writer to flush and close encoder stdin
            try:
                write_q.put(None, timeout=5.0)
            except queue.Full:
                stop_event.set()
                _drain_queue(write_q)
                write_q.put(None)

            reader_t.join(timeout=10.0)
            writer_t.join(timeout=30.0)

            dec_stderr = dec_proc.stderr.read().decode(errors="replace") if dec_proc.stderr else ""
            enc_stderr = enc_proc.stderr.read().decode(errors="replace") if enc_proc.stderr else ""
            for pipe in (dec_proc.stdout, dec_proc.stderr, enc_proc.stderr):
                if pipe is not None:
                    pipe.close()
            dec_rc = dec_proc.wait()
            enc_rc = enc_proc.wait()

            if not options.quiet:
                print("", file=sys.stderr, flush=True)

            if worker_errors:
                raise worker_errors[0]
            if dec_rc != 0:
                raise RuntimeError(f"FFmpeg decode failed (rc={dec_rc}): {dec_stderr.strip()}")
            if enc_rc != 0:
                raise RuntimeError(f"FFmpeg encode/mux failed (rc={enc_rc}): {enc_stderr.strip()}")
            if frames_done == 0 or not tmp_output.is_file():
                raise RuntimeError("No video frames were rendered.")

        tmp_output.replace(output_path)
        elapsed = max(time.monotonic() - t0, 1e-6)
        render_fps = round(frames_done / elapsed, 2)
        _write_progress_atomic(
            progress_path,
            {
                "status": "video_done",
                "video": input_path.name,
                "video_index": batch_index,
                "videos_total": batch_total,
                "background": resolved_bg.label,
                "speed": options.speed,
                "width": info.width,
                "height": info.height,
                "matte_width": matte_w,
                "matte_height": matte_h,
                "video_encoder": enc_name,
                "audio_mode": audio_mode,
                "frames_done": frames_done,
                "frames_total_est": frames_done,
                "percent": 100.0,
                "render_fps": render_fps,
                "elapsed_sec": round(elapsed, 2),
                "eta_sec": 0.0,
            },
        )
        return VideoRenderResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="rendered",
            background=resolved_bg.label,
            width=info.width,
            height=info.height,
            matte_width=matte_w,
            matte_height=matte_h,
            fps=round(info.fps, 3),
            frames_processed=frames_done,
            elapsed_sec=round(elapsed, 2),
            render_fps=render_fps,
            audio_mode=audio_mode,
            video_encoder=enc_name,
        )
    except Exception as exc:
        stop_event.set()
        _drain_queue(read_q)
        _drain_queue(write_q)
        _drain_queue(in_free_q)
        _drain_queue(out_free_q)
        for proc in (dec_proc, enc_proc):
            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
        if tmp_output.exists():
            tmp_output.unlink(missing_ok=True)
        return VideoRenderResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="error",
            background=resolved_bg.label,
            width=info.width,
            height=info.height,
            matte_width=matte_w,
            matte_height=matte_h,
            fps=round(info.fps, 3),
            frames_processed=frames_done,
            elapsed_sec=round(time.monotonic() - t0, 2),
            audio_mode=audio_mode,
            video_encoder=enc_name,
            error=str(exc),
        )


def render_batch(
    inputs: list[Path],
    output_dir: Optional[Path],
    options: RenderOptions,
    recursive: bool = False,
) -> dict:
    """Process one or many videos (or whole folders) with error isolation & summary report."""
    resolved_bg = resolve_background(options.background)

    single_file_output: Optional[Path] = None
    if output_dir is None:
        if len(inputs) == 1 and inputs[0].expanduser().is_dir():
            out_dir = inputs[0].expanduser() / "processed"
        elif len(inputs) == 1 and inputs[0].expanduser().is_file():
            out_dir = inputs[0].expanduser().parent / "processed"
        else:
            out_dir = Path.cwd() / "processed"
    else:
        out_path = output_dir.expanduser()
        if (
            len(inputs) == 1
            and inputs[0].expanduser().is_file()
            and out_path.suffix.lower() in VIDEO_EXTENSIONS
        ):
            single_file_output = out_path
            out_dir = out_path.parent
        else:
            out_dir = out_path

    videos = discover_videos(inputs, recursive=recursive, exclude_dir=out_dir)
    if not videos:
        raise FileNotFoundError(
            "No supported video files found. Supported extensions: "
            + ", ".join(sorted(VIDEO_EXTENSIONS))
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / PROGRESS_FILENAME

    matte_cfg = MatteConfig(
        speed=options.speed,
        matte_max_side=options.matte_max_side,
        threads=options.threads,
        white_despill=options.white_despill,
        edge_tightness=options.edge_tightness,
    )
    engine = RVMMattingEngine(matte_cfg, quiet=options.quiet)
    ffmpeg_bin = find_ffmpeg()
    video_enc_args = choose_video_encoder(
        ffmpeg_bin, prefer_hw=options.prefer_hw_encode, crf=options.crf
    )

    suffix_tag = options.suffix if options.suffix is not None else f"_{resolved_bg.label}"
    batch_t0 = time.monotonic()
    results: list[VideoRenderResult] = []

    base_root = (
        inputs[0].expanduser().resolve()
        if (len(inputs) == 1 and inputs[0].expanduser().is_dir() and recursive)
        else None
    )

    for idx, vid in enumerate(videos, start=1):
        if single_file_output is not None:
            dest = single_file_output
        elif base_root is not None:
            rel = vid.resolve().relative_to(base_root)
            dest = out_dir / rel.parent / f"{vid.stem}{suffix_tag}.mp4"
        else:
            dest = out_dir / f"{vid.stem}{suffix_tag}.mp4"

        if not options.quiet:
            print(
                f"[studio-backdrop] [{idx}/{len(videos)}] {vid.name} -> {dest.name}",
                file=sys.stderr,
                flush=True,
            )

        res = render_single_video(
            input_path=vid,
            output_path=dest,
            resolved_bg=resolved_bg,
            engine=engine,
            options=options,
            ffmpeg_bin=ffmpeg_bin,
            video_enc_args=video_enc_args,
            progress_path=progress_path,
            batch_index=idx,
            batch_total=len(videos),
        )
        results.append(res)

        if not options.quiet:
            if res.status == "rendered":
                matte_note = (
                    f", matte={res.matte_width}x{res.matte_height}"
                    if (res.matte_width != res.width or res.matte_height != res.height)
                    else ""
                )
                print(
                    f"[studio-backdrop]   Done in {res.elapsed_sec}s "
                    f"({res.render_fps} fps, {res.width}x{res.height}{matte_note}, "
                    f"audio={res.audio_mode}, encoder={res.video_encoder})",
                    file=sys.stderr,
                    flush=True,
                )
            elif res.status == "skipped":
                print(
                    f"[studio-backdrop]   Skipped (already exists): {dest}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[studio-backdrop]   ERROR: {res.error}",
                    file=sys.stderr,
                    flush=True,
                )

    total_elapsed = round(time.monotonic() - batch_t0, 2)
    summary = {
        "background": resolved_bg.label,
        "background_path": str(resolved_bg.path),
        "output_dir": str(out_dir),
        "speed": options.speed,
        "matte_max_side": options.matte_max_side,
        "total": len(results),
        "rendered": sum(1 for r in results if r.status == "rendered"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "errors": sum(1 for r in results if r.status == "error"),
        "total_elapsed_sec": total_elapsed,
        "items": [asdict(r) for r in results],
    }

    _write_progress_atomic(
        progress_path,
        {
            "status": "completed" if summary["errors"] == 0 else "completed_with_errors",
            "videos_total": len(results),
            "rendered": summary["rendered"],
            "skipped": summary["skipped"],
            "errors": summary["errors"],
            "percent": 100.0,
            "elapsed_sec": total_elapsed,
            "eta_sec": 0.0,
        },
    )

    if single_file_output is None:
        report_path = out_dir / "batch_report.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["report_path"] = str(report_path)

    summary["progress_path"] = str(progress_path)
    return summary


def generate_preview(
    input_path: Path,
    output_path: Path,
    background: str = "executive-walnut-office",
    all_presets: bool = False,
    timestamp_sec: Optional[float] = None,
    options: Optional[RenderOptions] = None,
) -> dict:
    """Render either a before/after PNG or a labeled 2x3 contact sheet of ALL studio presets.

    Runs RVM matting only once (~1-3 seconds total), making preset selection instant
    before kicking off a full batch render.
    """
    opts = options or RenderOptions(background=background)
    input_path = Path(input_path).expanduser()
    if input_path.is_dir():
        vids = discover_videos([input_path], recursive=False)
        if not vids:
            raise FileNotFoundError(f"No video files found in directory: {input_path}")
        input_path = vids[0]

    info = probe_video(input_path)
    ts = (
        timestamp_sec
        if timestamp_sec is not None
        else min(max(info.duration * 0.2, 0.5), max(info.duration - 0.5, 0.0))
    )

    frames = extract_sample_frames(input_path, info, timestamp_sec=ts, count=5)
    matte_cfg = MatteConfig(
        speed=opts.speed,
        matte_max_side=opts.matte_max_side,
        threads=opts.threads,
        white_despill=opts.white_despill,
        edge_tightness=opts.edge_tightness,
    )
    engine = RVMMattingEngine(matte_cfg, quiet=opts.quiet)
    matte_w, matte_h = engine.config.matte_dimensions_for(info.width, info.height)
    dsr = engine.config.downsample_ratio_for(matte_w, matte_h)

    fgr = pha = None
    for idx, frame in enumerate(frames):
        matte_in = engine.prepare_matte_input(frame, matte_w, matte_h)
        if idx == 0:
            engine.warmup_on_frame(matte_in, dsr)
        fgr, pha = engine.step(matte_in, dsr)

    assert fgr is not None and pha is not None
    target_frame = frames[-1]
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if all_presets:
        presets = load_presets()
        if not presets:
            raise RuntimeError("No bundled presets found in assets/backgrounds/presets.json.")

        cols = 3
        rows = (len(presets) + cols - 1) // cols
        tile_w = min(640, info.width)
        tile_h = max(1, int(round(tile_w * (info.height / info.width))))

        sheet = Image.new("RGB", (tile_w * cols, tile_h * rows), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)

        for idx, preset in enumerate(presets):
            resolved_p = ResolvedBackground(label=preset.id, path=preset.path, is_video=False, preset=preset)
            eff_blur, eff_bright, eff_zoom = effective_style(
                resolved_p, blur=opts.bg_blur, brightness=opts.bg_brightness, zoom=opts.bg_zoom
            )
            bg_img = prepare_static_background_pil(
                preset.path,
                info.width,
                info.height,
                blur=eff_blur,
                brightness=eff_bright,
                zoom=eff_zoom,
            )
            comp_pil = composite_frame(
                target_frame,
                fgr,
                pha,
                bg_img,
                white_despill=opts.white_despill,
                edge_tightness=opts.edge_tightness,
                return_pil=True,
            )
            assert isinstance(comp_pil, Image.Image)
            tile = comp_pil.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            x = (idx % cols) * tile_w
            y = (idx // cols) * tile_h
            sheet.paste(tile, (x, y))
            label = f" {preset.id} "
            box_w = min(tile_w - 20, max(160, len(label) * 7 + 16))
            draw.rectangle([x + 10, y + 10, x + 10 + box_w, y + 36], fill=(15, 23, 42))
            draw.text((x + 18, y + 17), label, fill=(255, 255, 255))

        sheet.save(output_path, quality=92)
        return {
            "mode": "all_presets_contact_sheet",
            "source_video": str(input_path),
            "timestamp_sec": round(ts, 2),
            "presets_rendered": [p.id for p in presets],
            "output_path": str(output_path),
        }

    resolved_bg = resolve_background(background)
    eff_blur, eff_bright, eff_zoom = effective_style(
        resolved_bg, blur=opts.bg_blur, brightness=opts.bg_brightness, zoom=opts.bg_zoom
    )
    if resolved_bg.is_video:
        bg_info = probe_video(resolved_bg.path)
        bg_frames = extract_sample_frames(resolved_bg.path, bg_info, timestamp_sec=0.0, count=1)
        bg_img = style_background_pil_image(
            Image.fromarray(bg_frames[0]),
            info.width,
            info.height,
            blur=eff_blur,
            brightness=eff_bright,
            zoom=eff_zoom,
        )
    else:
        bg_img = prepare_static_background_pil(
            resolved_bg.path,
            info.width,
            info.height,
            blur=eff_blur,
            brightness=eff_bright,
            zoom=eff_zoom,
        )

    comp_pil = composite_frame(
        target_frame,
        fgr,
        pha,
        bg_img,
        white_despill=opts.white_despill,
        edge_tightness=opts.edge_tightness,
        return_pil=True,
    )
    assert isinstance(comp_pil, Image.Image)

    panel_w = min(960, info.width)
    panel_h = max(1, int(round(panel_w * (info.height / info.width))))
    before_img = Image.fromarray(target_frame).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    after_img = comp_pil.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (panel_w * 2 + 6, panel_h), (24, 24, 30))
    canvas.paste(before_img, (0, 0))
    canvas.paste(after_img, (panel_w + 6, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([12, 12, 130, 40], fill=(15, 23, 42))
    draw.text((22, 20), "BEFORE", fill=(255, 255, 255))
    after_label = f"AFTER: {resolved_bg.label}"
    lbl_w = min(panel_w - 24, max(160, len(after_label) * 7 + 20))
    draw.rectangle([panel_w + 18, 12, panel_w + 18 + lbl_w, 40], fill=(15, 23, 42))
    draw.text((panel_w + 28, 20), after_label, fill=(255, 255, 255))

    canvas.save(output_path, quality=92)
    return {
        "mode": "before_after",
        "source_video": str(input_path),
        "timestamp_sec": round(ts, 2),
        "background": resolved_bg.label,
        "output_path": str(output_path),
    }
