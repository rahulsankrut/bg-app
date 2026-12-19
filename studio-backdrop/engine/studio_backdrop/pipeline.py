"""Streaming video rendering pipeline, batch orchestrator, and fast preview generator."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .ffmpeg_utils import (
    VIDEO_EXTENSIONS,
    choose_audio_args,
    choose_video_encoder,
    extract_sample_frames,
    find_ffmpeg,
    probe_video,
)
from .matte import MatteConfig, RVMMattingEngine, composite_frame
from .presets import (
    BackgroundProvider,
    ResolvedBackground,
    load_presets,
    prepare_static_background,
    resolve_background,
)


@dataclass
class RenderOptions:
    background: str = "warm-minimalist-office"
    speed: str = "balanced"
    bg_blur: float = 0.0
    bg_brightness: float = 1.0
    bg_zoom: float = 1.0
    edge_tightness: float = 0.0
    white_despill: bool = True
    crf: int = 19
    prefer_hw_encode: bool = True
    threads: Optional[int] = None
    skip_existing: bool = True
    suffix: Optional[str] = None
    quiet: bool = False


@dataclass
class VideoRenderResult:
    input_path: str
    output_path: str
    status: str  # "rendered", "skipped", "error"
    background: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames_processed: int = 0
    elapsed_sec: float = 0.0
    render_fps: float = 0.0
    audio_mode: str = ""
    video_encoder: str = ""
    error: Optional[str] = None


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
) -> VideoRenderResult:
    """Stream-process one video: decode -> RVM matte -> composite -> encode + lossless audio copy."""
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
    enc_args = video_enc_args or choose_video_encoder(
        ffmpeg_bin, prefer_hw=options.prefer_hw_encode, crf=options.crf
    )
    enc_name = enc_args[1] if len(enc_args) >= 2 else "unknown"
    audio_args, audio_mode = choose_audio_args(info)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    if tmp_output.exists():
        tmp_output.unlink(missing_ok=True)

    # Decode stream: FFmpeg auto-rotates, normalizes to even dimensions, and outputs CFR
    # matching the probed nominal FPS so audio stays locked in sync even for VFR phone clips.
    decode_cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-i", str(input_path),
        "-map", "0:v:0",
        "-vf", f"scale={info.width}:{info.height}:flags=lanczos",
        "-r", info.fps_str,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]

    # Encode stream: reads composited rawvideo from stdin (input 0) and copies
    # original audio directly from input_path (input 1) without touching the voice.
    encode_cmd = [
        ffmpeg_bin,
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{info.width}x{info.height}",
        "-r", info.fps_str,
        "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0",
        *audio_args,
        *enc_args,
        "-movflags", "+faststart",
        str(tmp_output),
    ]

    downsample_ratio = engine.config.downsample_ratio_for(info.width, info.height)
    frame_bytes = info.width * info.height * 3
    engine.reset()

    t0 = time.monotonic()
    frames_done = 0
    dec_proc: Optional[subprocess.Popen[bytes]] = None
    enc_proc: Optional[subprocess.Popen[bytes]] = None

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
            dec_proc = subprocess.Popen(
                decode_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            enc_proc = subprocess.Popen(
                encode_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert dec_proc.stdout is not None
            assert enc_proc.stdin is not None

            last_log = t0
            while True:
                raw = dec_proc.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) < frame_bytes:
                    break

                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (info.height, info.width, 3)
                )

                if frames_done == 0:
                    engine.warmup_on_frame(frame, downsample_ratio)

                fgr, pha = engine.step(frame, downsample_ratio)
                bg_f = bg_provider.next_frame()
                comp = composite_frame(
                    src_rgb_u8=frame,
                    fgr_hw3=fgr,
                    pha_hw1=pha,
                    bg_hw3=bg_f,
                    white_despill=options.white_despill,
                    edge_tightness=options.edge_tightness,
                )
                enc_proc.stdin.write(comp.tobytes())
                frames_done += 1

                now = time.monotonic()
                if not options.quiet and (now - last_log >= 2.0):
                    elapsed = max(now - t0, 1e-6)
                    cur_fps = frames_done / elapsed
                    if info.frame_count_est > 0:
                        pct = min(99, int(frames_done * 100 / info.frame_count_est))
                        eta = max(0.0, (info.frame_count_est - frames_done) / max(cur_fps, 0.1))
                        print(
                            f"\r[studio-backdrop] {input_path.name}: {pct:3d}% "
                            f"({frames_done}/{info.frame_count_est} frames, "
                            f"{cur_fps:.1f} fps, ETA {eta:.0f}s)",
                            end="",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        print(
                            f"\r[studio-backdrop] {input_path.name}: "
                            f"{frames_done} frames ({cur_fps:.1f} fps)",
                            end="",
                            file=sys.stderr,
                            flush=True,
                        )
                    last_log = now

            enc_proc.stdin.close()
            dec_stderr = dec_proc.stderr.read().decode(errors="replace") if dec_proc.stderr else ""
            enc_stderr = enc_proc.stderr.read().decode(errors="replace") if enc_proc.stderr else ""
            for pipe in (dec_proc.stdout, dec_proc.stderr, enc_proc.stderr):
                if pipe is not None:
                    pipe.close()
            dec_rc = dec_proc.wait()
            enc_rc = enc_proc.wait()

            if not options.quiet:
                print("", file=sys.stderr, flush=True)

            if dec_rc != 0:
                raise RuntimeError(f"FFmpeg decode failed (rc={dec_rc}): {dec_stderr.strip()}")
            if enc_rc != 0:
                raise RuntimeError(f"FFmpeg encode/mux failed (rc={enc_rc}): {enc_stderr.strip()}")
            if frames_done == 0 or not tmp_output.is_file():
                raise RuntimeError("No video frames were rendered.")

        tmp_output.replace(output_path)
        elapsed = max(time.monotonic() - t0, 1e-6)
        return VideoRenderResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="rendered",
            background=resolved_bg.label,
            width=info.width,
            height=info.height,
            fps=round(info.fps, 3),
            frames_processed=frames_done,
            elapsed_sec=round(elapsed, 2),
            render_fps=round(frames_done / elapsed, 2),
            audio_mode=audio_mode,
            video_encoder=enc_name,
        )
    except Exception as exc:
        for proc in (dec_proc, enc_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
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

    # Determine output directory when omitted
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

    matte_cfg = MatteConfig(
        speed=options.speed,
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

    # Anchor base root if single directory input + recursive so subfolders stay organized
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
        )
        results.append(res)

        if not options.quiet:
            if res.status == "rendered":
                print(
                    f"[studio-backdrop]   Done in {res.elapsed_sec}s "
                    f"({res.render_fps} fps, audio={res.audio_mode}, encoder={res.video_encoder})",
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

    summary = {
        "background": resolved_bg.label,
        "background_path": str(resolved_bg.path),
        "output_dir": str(out_dir),
        "speed": options.speed,
        "total": len(results),
        "rendered": sum(1 for r in results if r.status == "rendered"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "errors": sum(1 for r in results if r.status == "error"),
        "total_elapsed_sec": round(time.monotonic() - batch_t0, 2),
        "items": [asdict(r) for r in results],
    }

    # Write batch manifest when processing into a directory
    if single_file_output is None:
        report_path = out_dir / "batch_report.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["report_path"] = str(report_path)

    return summary


def generate_preview(
    input_path: Path,
    output_path: Path,
    background: str = "warm-minimalist-office",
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
    ts = timestamp_sec if timestamp_sec is not None else min(max(info.duration * 0.2, 0.5), max(info.duration - 0.5, 0.0))

    frames = extract_sample_frames(input_path, info, timestamp_sec=ts, count=5)
    matte_cfg = MatteConfig(
        speed=opts.speed,
        threads=opts.threads,
        white_despill=opts.white_despill,
        edge_tightness=opts.edge_tightness,
    )
    engine = RVMMattingEngine(matte_cfg, quiet=opts.quiet)
    dsr = engine.config.downsample_ratio_for(info.width, info.height)

    # Warm up recurrent state across the sampled sequence; use the final frame
    fgr = pha = None
    for idx, frame in enumerate(frames):
        if idx == 0:
            engine.warmup_on_frame(frame, dsr)
        fgr, pha = engine.step(frame, dsr)

    assert fgr is not None and pha is not None
    target_frame = frames[-1]
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if all_presets:
        presets = load_presets()
        if not presets:
            raise RuntimeError("No bundled presets found in assets/backgrounds/presets.json.")

        # Render 2x3 labeled contact sheet (+ original thumbnail optional or all 6 presets)
        cols = 3
        rows = (len(presets) + cols - 1) // cols
        # Keep tile crisp yet manageable (~640px wide per tile)
        tile_w = min(640, info.width)
        tile_h = max(1, int(round(tile_w * (info.height / info.width))))

        sheet = Image.new("RGB", (tile_w * cols, tile_h * rows), (18, 20, 26))
        draw = ImageDraw.Draw(sheet)

        for idx, preset in enumerate(presets):
            bg_f = prepare_static_background(
                preset.path,
                info.width,
                info.height,
                blur=opts.bg_blur,
                brightness=opts.bg_brightness,
                zoom=opts.bg_zoom,
            )
            comp = composite_frame(
                target_frame,
                fgr,
                pha,
                bg_f,
                white_despill=opts.white_despill,
                edge_tightness=opts.edge_tightness,
            )
            tile = Image.fromarray(comp).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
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

    # Single-background side-by-side Before | After preview
    resolved_bg = resolve_background(background)
    if resolved_bg.is_video:
        bg_info = probe_video(resolved_bg.path)
        bg_frames = extract_sample_frames(resolved_bg.path, bg_info, timestamp_sec=0.0, count=1)
        bg_img = Image.fromarray(bg_frames[0])
        from .presets import style_background_pil
        bg_f = style_background_pil(
            bg_img, info.width, info.height,
            blur=opts.bg_blur, brightness=opts.bg_brightness, zoom=opts.bg_zoom,
        )
    else:
        bg_f = prepare_static_background(
            resolved_bg.path,
            info.width,
            info.height,
            blur=opts.bg_blur,
            brightness=opts.bg_brightness,
            zoom=opts.bg_zoom,
        )

    comp = composite_frame(
        target_frame,
        fgr,
        pha,
        bg_f,
        white_despill=opts.white_despill,
        edge_tightness=opts.edge_tightness,
    )

    # Side-by-side Before | After scaled cleanly to <= 960px per panel
    panel_w = min(960, info.width)
    panel_h = max(1, int(round(panel_w * (info.height / info.width))))
    before_img = Image.fromarray(target_frame).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    after_img = Image.fromarray(comp).resize((panel_w, panel_h), Image.Resampling.LANCZOS)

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
