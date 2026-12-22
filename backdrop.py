# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["modal==1.7.1", "cbor2<6"]
# ///
"""Run Studio Backdrop on a Modal L4 GPU (supports local files AND Google Drive links!):

    uv run backdrop.py VIDEO_OR_GDRIVE_URL [PRESET_OR_FILE] [--speed balanced]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import modal

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

# Official Modal per-second compute rates (USD/sec):
#   T4: $0.000150/s | L4: $0.000206/s | A10/A10G: $0.000275/s
#   CPU core: $0.0000131/s | RAM GiB: $0.00000222/s
MODAL_GPU_RATES_PER_SEC: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "A10G": 0.000275,
}
MODAL_GPU_FALLBACK_ORDER = ["L4", "T4", "A10"]
MODAL_L4_GPU_RATE_PER_SEC = MODAL_GPU_RATES_PER_SEC["L4"]
MODAL_CPU_CORE_RATE_PER_SEC = 0.0000131
MODAL_MEM_GIB_RATE_PER_SEC = 0.00000222
WORKER_CPU_CORES = 2
WORKER_MEM_GIB = 6
MODAL_L4_WORKER_RATE_PER_SEC = (
    MODAL_L4_GPU_RATE_PER_SEC
    + WORKER_CPU_CORES * MODAL_CPU_CORE_RATE_PER_SEC
    + WORKER_MEM_GIB * MODAL_MEM_GIB_RATE_PER_SEC
)


def _normalize_gpu_key(gpu_name: Optional[str]) -> str:
    raw = (gpu_name or "").upper()
    if "T4" in raw:
        return "T4"
    if "A10G" in raw:
        return "A10G"
    if "A10" in raw:
        return "A10"
    if "L4" in raw:
        return "L4"
    return "L4"


def estimate_modal_cost(gpu_seconds: float, gpu_name: Optional[str] = "L4") -> dict[str, Any]:
    secs = max(0.0, float(gpu_seconds))
    gpu_key = _normalize_gpu_key(gpu_name)
    gpu_rate = MODAL_GPU_RATES_PER_SEC.get(gpu_key, MODAL_L4_GPU_RATE_PER_SEC)
    total_rate = (
        gpu_rate
        + WORKER_CPU_CORES * MODAL_CPU_CORE_RATE_PER_SEC
        + WORKER_MEM_GIB * MODAL_MEM_GIB_RATE_PER_SEC
    )
    usd = secs * total_rate
    return {
        "gpu": gpu_key,
        "gpu_raw": gpu_name or gpu_key,
        "cpu": WORKER_CPU_CORES,
        "memory_gib": WORKER_MEM_GIB,
        "gpu_seconds": round(secs, 2),
        "rate_per_sec": round(total_rate, 8),
        "estimated_usd": round(usd, 5),
    }


def estimate_modal_l4_cost(gpu_seconds: float) -> dict[str, Any]:
    return estimate_modal_cost(gpu_seconds, "L4")


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip().lstrip("$").replace(",", "")
        return float(s)
    except Exception:
        return None


def fetch_modal_billing_summary() -> dict[str, Any]:
    """Query Modal workspace month-to-date metered spend and adjustments via SDK / CLI."""
    out: dict[str, Any] = {
        "available": False,
        "cycle": "this month",
        "workspace": None,
        "metered_cost_usd": None,
        "billed_cost_usd": None,
        "credits_applied_usd": None,
        "adjustments": [],
        "rate_per_sec": round(MODAL_L4_WORKER_RATE_PER_SEC, 8),
        "rate_per_min_usd": round(MODAL_L4_WORKER_RATE_PER_SEC * 60.0, 4),
        "billing_url": "https://modal.com/settings",
        "error": None,
    }

    # Resolve workspace name if available for direct billing URL
    try:
        from modal.config import config as modal_cfg

        prof = modal_cfg.get("profile")
        if prof:
            out["workspace"] = str(prof)
    except Exception:
        pass

    # 1. Try Modal Python SDK Workspace billing API (modal >= 1.x)
    sdk_err: Optional[str] = None
    try:
        ws_cls = getattr(modal, "Workspace", None)
        ws = None
        if ws_cls is not None:
            for factory in ("from_context", "current"):
                fn = getattr(ws_cls, factory, None)
                if callable(fn):
                    ws = fn()
                    break
        if ws is not None:
            ws_name = getattr(ws, "name", None) or getattr(ws, "workspace_name", None)
            if ws_name:
                out["workspace"] = str(ws_name)
                out["billing_url"] = f"https://modal.com/settings/{ws_name}/billing"
            billing = getattr(ws, "billing", None)
            if billing is not None and callable(getattr(billing, "summary", None)):
                summary = billing.summary(cycle="this month")
                metered = _to_float_or_none(getattr(summary, "metered_cost", None))
                billed = _to_float_or_none(getattr(summary, "billed_cost", None))
                raw_adj = getattr(summary, "adjustments", None) or []
                adj_list = []
                for item in raw_adj:
                    if isinstance(item, dict):
                        adj_list.append(item)
                    else:
                        adj_list.append(
                            {
                                "label": str(
                                    getattr(item, "description", None)
                                    or getattr(item, "name", None)
                                    or getattr(item, "type", None)
                                    or "Adjustment"
                                ),
                                "amount": _to_float_or_none(
                                    getattr(item, "amount", None) or getattr(item, "cost", None)
                                ),
                            }
                        )
                out["metered_cost_usd"] = round(metered, 4) if metered is not None else None
                out["billed_cost_usd"] = round(billed, 4) if billed is not None else None
                if metered is not None and billed is not None:
                    out["credits_applied_usd"] = round(max(0.0, metered - billed), 4)
                out["adjustments"] = adj_list
                out["available"] = metered is not None or billed is not None
                if out["available"]:
                    return out
    except Exception as exc:
        sdk_err = str(exc)

    # 2. Fallback: run `modal billing summary --for "this month" --json` CLI in same env
    try:
        res = subprocess.run(
            [sys.executable, "-m", "modal", "billing", "summary", "--for", "this month", "--json"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            if isinstance(data, list) and data:
                data = data[0]
            if isinstance(data, dict):
                metered = _to_float_or_none(
                    data.get("metered_cost") or data.get("metered_cost_usd") or data.get("total_cost")
                )
                billed = _to_float_or_none(
                    data.get("billed_cost") or data.get("billed_cost_usd")
                )
                out["metered_cost_usd"] = round(metered, 4) if metered is not None else None
                out["billed_cost_usd"] = round(billed, 4) if billed is not None else None
                if metered is not None and billed is not None:
                    out["credits_applied_usd"] = round(max(0.0, metered - billed), 4)
                if isinstance(data.get("adjustments"), list):
                    out["adjustments"] = data["adjustments"]
                if data.get("workspace"):
                    out["workspace"] = str(data["workspace"])
                    out["billing_url"] = f"https://modal.com/settings/{data['workspace']}/billing"
                out["available"] = metered is not None or billed is not None
                if out["available"]:
                    return out
        else:
            err_txt = (res.stderr or res.stdout or "").strip()
            out["error"] = err_txt or sdk_err or "Modal billing summary unavailable."
    except Exception as exc:
        out["error"] = str(exc) or sdk_err

    return out


def _is_gdrive(val: str) -> bool:
    low = (val or "").strip().lower()
    return (
        "drive.google.com" in low
        or "drive.usercontent.google.com" in low
        or "docs.google.com/uc" in low
    )


def prepare_chunks(
    video: str,
    volume: modal.Volume,
    max_workers: int = 4,
    allow_chunking: bool = True,
    gdrive_source: Optional[str] = None,
) -> dict[str, Any]:
    """Pull Drive input (if any) and losslessly keyframe-split long videos for parallel GPUs."""
    from studio_backdrop.ffmpeg_utils import find_ffmpeg, probe_video

    volume.reload()
    if gdrive_source:
        from studio_backdrop.gdrive import download_gdrive_file

        print("[modal] Pulling video directly from Google Drive inside cloud...", flush=True)
        dest = Path("/job/input.mp4")
        local_in, drive_info = download_gdrive_file(gdrive_source, dest)
        print(
            f"[modal] Pulled {drive_info.filename} ({local_in.stat().st_size / 1e6:.1f} MB) from Google Drive.",
            flush=True,
        )
        video = str(local_in)
        volume.commit()

    info = probe_video(video)
    result: dict[str, Any] = {
        "source_video": video,
        "duration": round(info.duration, 2),
        "fps_str": info.fps_str,
        "width": info.width,
        "height": info.height,
        "chunks": [],
    }

    if allow_chunking and max_workers > 1 and info.duration >= 120.0:
        n_chunks = min(max_workers, max(2, int(round(info.duration / 150.0))))
        seg_time = max(45, int(info.duration / n_chunks) + 1)
        chunks_dir = Path("/job/chunks")
        chunks_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = find_ffmpeg()
        seg_cmd = [
            ffmpeg_bin,
            "-y",
            "-v", "error",
            "-i", video,
            "-map", "0:v:0",
            "-c:v", "copy",
            "-an",
            "-f", "segment",
            "-segment_time", str(seg_time),
            "-reset_timestamps", "1",
            str(chunks_dir / "seg_%03d.mp4"),
        ]
        res = subprocess.run(seg_cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            segs = sorted(p for p in chunks_dir.glob("seg_*.mp4") if p.stat().st_size > 1024)
            if len(segs) > 1:
                volume.commit()
                result["chunks"] = [str(p) for p in segs]
                print(
                    f"[modal] Split {info.duration:.0f}s video losslessly into {len(segs)} "
                    f"keyframe-aligned chunks for parallel GPU rendering!",
                    flush=True,
                )
    return result


def stitch_chunks(
    source_video: str,
    rendered_chunks: list[str],
    volume: modal.Volume,
) -> None:
    """Losslessly concatenate GPU-rendered video chunks and mux untouched original audio."""
    from studio_backdrop.ffmpeg_utils import choose_audio_args, find_ffmpeg, probe_video

    volume.reload()
    ffmpeg_bin = find_ffmpeg()
    info = probe_video(source_video)
    audio_args, audio_mode = choose_audio_args(info)

    concat_list = Path("/job/chunks/concat.txt")
    lines = [f"file '{Path(p).resolve()}'" for p in rendered_chunks]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-v", "error",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_list),
        "-i", source_video,
        "-map", "0:v:0",
        *audio_args,
        "-c:v", "copy",
        "-movflags", "+faststart",
        "/job/output.mp4",
    ]
    print(
        f"[modal] Stitching {len(rendered_chunks)} chunks losslessly (audio={audio_mode})...",
        flush=True,
    )
    subprocess.run(cmd, check=True)
    volume.commit()


def render(
    video: str,
    background: str,
    volume: modal.Volume,
    speed: str = "balanced",
    bg_blur: Optional[float] = None,
    bg_brightness: Optional[float] = None,
    bg_zoom: Optional[float] = None,
    edge_tightness: float = 0.0,
    matte_max_side: int = 1920,
    crf: int = 19,
    gdrive_source: Optional[str] = None,
    output_in_job: str = "/job/output.mp4",
    force_fps: Optional[str] = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    volume.reload()

    gpu_name = "GPU"
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if q.returncode == 0 and q.stdout.strip():
            gpu_name = q.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    print(f"[modal] Allocated GPU worker: {gpu_name}", flush=True)

    if gdrive_source:
        from studio_backdrop.gdrive import download_gdrive_file

        print("[modal] Pulling video directly from Google Drive inside GPU container...", flush=True)
        local_in, drive_info = download_gdrive_file(gdrive_source, Path("/tmp/gdrive_input.mp4"))
        print(
            f"[modal] Pulled {drive_info.filename} ({local_in.stat().st_size / 1e6:.1f} MB) from Google Drive.",
            flush=True,
        )
        local_video = local_in
    else:
        # Stage input onto fast local NVMe SSD preserving basename (e.g. seg_000.mp4)
        # so NVDEC decode never stalls on Volume FUSE I/O and per-chunk progress stays distinct.
        src_p = Path(video)
        local_video = Path("/tmp") / src_p.name
        shutil.copy2(src_p, local_video)

    local_out = Path("/tmp/render_out.mp4")
    if local_out.exists():
        local_out.unlink()

    cmd = [
        sys.executable,
        "-m",
        "studio_backdrop.cli",
        "render",
        str(local_video),
        "--bg",
        background,
        "--output",
        str(local_out),
        "--speed",
        speed,
        "--matte-max-side",
        str(matte_max_side),
        "--edge-tightness",
        str(edge_tightness),
        "--crf",
        str(crf),
        "--overwrite",
    ]
    if force_fps:
        cmd += ["--force-fps", str(force_fps)]
    if bg_blur is not None:
        cmd += ["--bg-blur", str(bg_blur)]
    if bg_brightness is not None:
        cmd += ["--bg-brightness", str(bg_brightness)]
    if bg_zoom is not None:
        cmd += ["--bg-zoom", str(bg_zoom)]
    subprocess.run(cmd, check=True)

    dst_out = Path(output_in_job)
    dst_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_out, dst_out)
    volume.commit()
    return {
        "gpu_seconds": round(time.monotonic() - t0, 2),
        "gpu_name": gpu_name,
        "output": output_in_job,
    }


def main(argv: Optional[list[str]] = None) -> int:
    # Fast utility mode: query Modal workspace month-to-date spend & credits as JSON
    if argv is None:
        argv = sys.argv[1:]
    if "--billing-summary" in argv:
        print(json.dumps(fetch_modal_billing_summary()), flush=True)
        return 0

    plugin = Path(__file__).resolve().parent / "studio-backdrop"
    engine_dir = plugin / "engine"
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))

    assets = plugin / "assets/backgrounds"
    catalog = json.loads((assets / "presets.json").read_text(encoding="utf-8"))
    presets = [item["id"] for item in catalog["presets"]]
    aliases = {k.lower(): v for k, v in (catalog.get("aliases") or {}).items()}

    parser = argparse.ArgumentParser(
        description="Replace a video background on a Modal L4 GPU (local file or Google Drive link)."
    )
    parser.add_argument(
        "video",
        type=str,
        help="Local video file path OR a link-shared Google Drive URL.",
    )
    parser.add_argument(
        "background",
        nargs="?",
        default=catalog["default"],
        help="Custom image/video file or one of: " + ", ".join(presets),
    )
    parser.add_argument(
        "--speed",
        choices=["fast", "balanced", "quality"],
        default="balanced",
        help="Matting speed/quality profile (default: balanced on L4 GPU).",
    )
    parser.add_argument(
        "--bg-blur",
        type=float,
        default=None,
        help="Override DSLR optical bokeh radius (omit for preset default, 0 = sharp).",
    )
    parser.add_argument(
        "--bg-brightness",
        type=float,
        default=None,
        help="Override background brightness multiplier.",
    )
    parser.add_argument(
        "--bg-zoom",
        type=float,
        default=None,
        help="Override background center zoom (>= 1.0).",
    )
    parser.add_argument(
        "--edge-tightness",
        type=float,
        default=0.0,
        help="Cutout edge tightness (-1.0 softer hair .. +1.0 tighter).",
    )
    parser.add_argument(
        "--matte-max-side",
        type=int,
        default=1920,
        help="Max long-side resolution for ONNX matte pass (default: 1920).",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=19,
        help="H.264 quality CRF (default: 19).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output .mp4 path (defaults to beside input or ~/Downloads for Drive URLs).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max parallel GPUs for long videos >= 2 min (default: 4; pass 1 to disable chunking).",
    )
    args = parser.parse_args(argv)

    gdrive_url: Optional[str] = None
    video_path: Optional[Path] = None
    stem_for_output = "video"

    if _is_gdrive(args.video):
        from studio_backdrop.gdrive import resolve_gdrive_link, sanitize_drive_filename

        gdrive_url = args.video.strip()
        print("[modal] Verifying Google Drive share link...", flush=True)
        dinfo = resolve_gdrive_link(gdrive_url)
        clean_name = sanitize_drive_filename(dinfo.filename, dinfo.file_id)
        stem_for_output = Path(clean_name).stem
        print(
            f"[modal] Verified Google Drive file: {clean_name} "
            f"({dinfo.content_length / 1e6:.1f} MB) — will pull directly inside Modal cloud!",
            flush=True,
        )
    else:
        video_path = Path(args.video).expanduser().resolve()
        if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTS:
            parser.error("Choose an existing video or a Google Drive link.")
        stem_for_output = video_path.stem

    custom: Optional[Path] = None
    background = args.background
    norm_bg = background.strip().lower().replace("_", "-")
    if norm_bg in presets:
        background = norm_bg
        label = norm_bg
    elif norm_bg in aliases and aliases[norm_bg] in presets:
        background = aliases[norm_bg]
        label = background
    else:
        custom = Path(background).expanduser().resolve()
        if not custom.is_file() or custom.suffix.lower() not in (VIDEO_EXTS | IMAGE_EXTS):
            parser.error(
                f"Unknown preset '{background}' or unsupported file.\n"
                "Available presets: " + ", ".join(presets)
            )
        label = custom.stem
        if custom.suffix.lower() in {".heic", ".heif"}:
            from studio_backdrop.presets import ensure_readable_image_path

            custom = ensure_readable_image_path(custom)
        background = "/job/background" + custom.suffix.lower()

    if args.output is not None:
        output = args.output.expanduser().resolve()
    elif video_path is not None:
        output = video_path.with_name(f"{stem_for_output}_{label}.mp4")
    else:
        output = (Path.home() / "Downloads" / f"{stem_for_output}_{label}.mp4").resolve()

    if output.exists() and not args.overwrite:
        parser.exit(1, f"Output already exists: {output} (pass --overwrite to replace)\n")
    output.parent.mkdir(parents=True, exist_ok=True)

    backbone = "resnet50" if args.speed == "quality" else "mobilenetv3"
    from studio_backdrop.models import MODEL_SPECS, resolve_model_key

    # Use official FP16 Tensor Core RVM checkpoints on NVIDIA T4/L4/A10 GPUs (~2x faster, half size)
    model_key = resolve_model_key(backbone, prefer_fp16=True)
    model_spec = MODEL_SPECS[model_key]
    # Download the RVM ONNX checkpoint BEFORE adding local code/assets so code or preset
    # updates never invalidate Modal's cached CUDA + pip + ONNX model image layers.
    model_dl_cmd = (
        'python -c "'
        "import pathlib, urllib.request; "
        "d = pathlib.Path('/opt/rvm-models'); d.mkdir(parents=True, exist_ok=True); "
        f"dst = d / '{model_spec.filename}'; "
        f"req = urllib.request.Request('{model_spec.url}', headers={{'User-Agent': 'studio-backdrop/1.3'}}); "
        "data = urllib.request.urlopen(req, timeout=180).read(); "
        f"assert len(data) >= {model_spec.min_bytes}, 'Downloaded model looks truncated'; "
        "dst.write_bytes(data)"
        '"'
    )
    # Match the container Python minor version to the local caller so Modal's
    # `serialized=True` function registration never hits a Python 3.11 vs 3.12 mismatch.
    container_python = f"{sys.version_info.major}.{sys.version_info.minor}"

    # Prebuilt NVENC/NVDEC-enabled FFmpeg static binary (tries n7.1, then master, falls back to apt)
    install_nvenc_ffmpeg_cmd = (
        "bash -c '"
        "set -o pipefail; "
        "INSTALLED=0; "
        "for URL in "
        "\"https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n7.1-latest-linux64-gpl.tar.xz\" "
        "\"https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz\"; do "
        "  if curl -fsSL --retry 2 --connect-timeout 15 \"$URL\" -o /tmp/ffmpeg.tar.xz; then "
        "    rm -rf /tmp/ffmpeg_extract && mkdir -p /tmp/ffmpeg_extract; "
        "    tar -xJf /tmp/ffmpeg.tar.xz -C /tmp/ffmpeg_extract --strip-components=1; "
        "    cp /tmp/ffmpeg_extract/bin/ffmpeg /usr/local/bin/ffmpeg; "
        "    cp /tmp/ffmpeg_extract/bin/ffprobe /usr/local/bin/ffprobe; "
        "    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe; "
        "    rm -rf /tmp/ffmpeg.tar.xz /tmp/ffmpeg_extract; "
        "    echo \"Installed NVENC-enabled FFmpeg from $URL\"; "
        "    INSTALLED=1; break; "
        "  fi; "
        "done; "
        "if [ \"$INSTALLED\" -eq 0 ]; then echo \"Using system apt ffmpeg fallback\"; fi'"
    )

    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python=container_python
        )
        .apt_install("ffmpeg", "curl", "xz-utils", "ca-certificates")
        .run_commands(install_nvenc_ffmpeg_cmd)
        .pip_install(
            "onnxruntime-gpu==1.20.2",
            "numpy==1.26.4",
            "pillow==11.3.0",
            "imageio-ffmpeg==0.6.0",
        )
        # PyTorch CUDA 12.4 powers zero-copy ONNX IO-Binding + 4K GPU compositing (~1.5ms/frame)
        # ONLY inside Modal's Linux cloud container (local Intel Mac stays 100% PyTorch-free!).
        .pip_install(
            "torch==2.5.1+cu124",
            extra_index_url="https://download.pytorch.org/whl/cu124",
        )
        .env(
            {
                # `video` capability mounts libnvidia-encode.so & libnvcuvid.so for NVENC/NVDEC!
                "NVIDIA_DRIVER_CAPABILITIES": "all",
                "PYTHONPATH": "/opt/plugin/engine",
                "STUDIO_BACKDROP_CUDA": "1",
                "STUDIO_BACKDROP_FP16": "1",
                "STUDIO_BACKDROP_CACHE_DIR": "/opt/rvm-models",
            }
        )
        .run_commands(model_dl_cmd)
        .add_local_dir(
            plugin / "engine/studio_backdrop",
            "/opt/plugin/engine/studio_backdrop",
            copy=True,
            ignore=["**/__pycache__/**", "*.pyc"],
        )
        .add_local_dir(assets, "/opt/plugin/assets/backgrounds", copy=True)
    )

    # Tiny ~1s cold-start CPU image for lossless keyframe splitting & stitching on long videos
    cpu_helper_image = (
        modal.Image.debian_slim(python_version=container_python)
        .apt_install("ffmpeg")
        .pip_install("numpy==1.26.4", "pillow==11.3.0")
        .env({"PYTHONPATH": "/opt/plugin/engine"})
        .add_local_dir(
            plugin / "engine/studio_backdrop",
            "/opt/plugin/engine/studio_backdrop",
            copy=True,
            ignore=["**/__pycache__/**", "*.pyc"],
        )
    )

    is_video_bg = custom is not None and custom.suffix.lower() in VIDEO_EXTS
    # NOTE: Do NOT import numpy-dependent ffmpeg_utils locally (backdrop.py's PEP 723 venv stays minimal).
    # Any local file >= 40 MB (or any Google Drive link) runs the 2s cloud splitter, which probes exact
    # duration and fans out across up to 4 parallel GPUs whenever duration >= 120s.
    local_size_bytes = video_path.stat().st_size if video_path is not None else 0
    use_coordinator = (
        max(1, int(args.max_workers)) > 1
        and not is_video_bg
        and (gdrive_url is not None or local_size_bytes >= 40_000_000)
    )

    app = modal.App("studio-backdrop")
    with modal.enable_output(), modal.Volume.ephemeral(version=2) as volume:
        worker = app.function(
            image=image,
            # Automatic GPU fallback: try L4 first, immediately fall back to T4 (cheaper & abundant)
            # or A10 if L4 capacity is temporarily exhausted instead of waiting in queue.
            gpu=MODAL_GPU_FALLBACK_ORDER,
            cpu=WORKER_CPU_CORES,
            memory=WORKER_MEM_GIB * 1024,
            timeout=10800,
            volumes={"/job": volume},
            serialized=True,
        )(render)

        splitter = app.function(
            image=cpu_helper_image,
            cpu=2,
            memory=2048,
            timeout=1800,
            volumes={"/job": volume},
            serialized=True,
        )(prepare_chunks)

        stitcher = app.function(
            image=cpu_helper_image,
            cpu=2,
            memory=2048,
            timeout=1800,
            volumes={"/job": volume},
            serialized=True,
        )(stitch_chunks)

        source_in_vol = ""
        if video_path is not None:
            source_in_vol = "/input" + video_path.suffix.lower()
            print(
                f"[modal] Uploading {video_path.name} ({video_path.stat().st_size / 1e6:.1f} MB)...",
                flush=True,
            )
            with volume.batch_upload() as batch:
                batch.put_file(video_path, source_in_vol)
                if custom:
                    batch.put_file(custom, "/" + Path(background).name)
        elif custom is not None:
            print(f"[modal] Uploading custom background {custom.name}...", flush=True)
            with volume.batch_upload() as batch:
                batch.put_file(custom, "/" + Path(background).name)

        print(
            f"[modal] Rendering on Modal GPU (CUDA compositing + NVENC, L4 -> T4 -> A10 auto-fallback, "
            f"preset={label}, speed={args.speed})...",
            flush=True,
        )
        t_remote = time.monotonic()
        worker_stats_list: list[dict[str, Any]] = []
        with app.run():
            if use_coordinator:
                plan = splitter.remote(
                    "/job" + source_in_vol if source_in_vol else "",
                    volume,
                    max_workers=max(1, int(args.max_workers)),
                    allow_chunking=not is_video_bg,
                    gdrive_source=gdrive_url,
                )
                chunks = plan.get("chunks") or []
                if len(chunks) > 1:
                    print(f"[modal] PARALLEL_CHUNKS {len(chunks)}", flush=True)
                    fps_lock = plan.get("fps_str")
                    chunk_calls = [
                        (
                            seg_path,
                            background,
                            volume,
                            args.speed,
                            args.bg_blur,
                            args.bg_brightness,
                            args.bg_zoom,
                            args.edge_tightness,
                            args.matte_max_side,
                            args.crf,
                            None,
                            f"/job/chunks/out_{i:03d}.mp4",
                            fps_lock,
                        )
                        for i, seg_path in enumerate(chunks)
                    ]
                    worker_stats_list = list(worker.starmap(chunk_calls))
                    out_chunks = [f"/job/chunks/out_{i:03d}.mp4" for i in range(len(chunks))]
                    stitcher.remote(plan["source_video"], out_chunks, volume)
                else:
                    worker_stats_list = [
                        worker.remote(
                            plan["source_video"],
                            background,
                            volume,
                            speed=args.speed,
                            bg_blur=args.bg_blur,
                            bg_brightness=args.bg_brightness,
                            bg_zoom=args.bg_zoom,
                            edge_tightness=args.edge_tightness,
                            matte_max_side=args.matte_max_side,
                            crf=args.crf,
                            gdrive_source=None,
                        )
                    ]
            else:
                worker_stats_list = [
                    worker.remote(
                        "/job" + source_in_vol if source_in_vol else "",
                        background,
                        volume,
                        speed=args.speed,
                        bg_blur=args.bg_blur,
                        bg_brightness=args.bg_brightness,
                        bg_zoom=args.bg_zoom,
                        edge_tightness=args.edge_tightness,
                        matte_max_side=args.matte_max_side,
                        crf=args.crf,
                        gdrive_source=gdrive_url,
                    )
                ]

        total_gpu_secs = 0.0
        total_est_usd = 0.0
        gpu_names_seen: list[str] = []
        for st in worker_stats_list:
            if not isinstance(st, dict):
                continue
            g_sec = float(st.get("gpu_seconds") or 0.0)
            g_name = str(st.get("gpu_name") or "L4")
            c = estimate_modal_cost(g_sec, g_name)
            total_gpu_secs += c["gpu_seconds"]
            total_est_usd += c["estimated_usd"]
            if c["gpu"] not in gpu_names_seen:
                gpu_names_seen.append(c["gpu"])

        if total_gpu_secs <= 0.0:
            fallback_c = estimate_modal_cost(time.monotonic() - t_remote, "L4")
            total_gpu_secs = fallback_c["gpu_seconds"]
            total_est_usd = fallback_c["estimated_usd"]
            gpu_names_seen = [fallback_c["gpu"]]

        gpu_summary_label = "/".join(gpu_names_seen) if gpu_names_seen else "GPU"
        if len(worker_stats_list) > 1:
            gpu_summary_label = f"{len(worker_stats_list)}x {gpu_summary_label}"
        cost_info = {
            "gpu": gpu_summary_label,
            "workers": len(worker_stats_list),
            "gpu_seconds": round(total_gpu_secs, 2),
            "wall_seconds": round(time.monotonic() - t_remote, 2),
            "rate_per_sec": round(total_est_usd / max(total_gpu_secs, 1e-6), 8),
            "estimated_usd": round(total_est_usd, 5),
        }
        print(f"[modal] COST_JSON {json.dumps(cost_info)}", flush=True)
        print(
            f"[modal] {cost_info['gpu']} compute: {cost_info['gpu_seconds']:.1f}s GPU-sec "
            f"in {cost_info['wall_seconds']:.1f}s wall (~${cost_info['estimated_usd']:.4f})",
            flush=True,
        )

        print(f"[modal] Downloading rendered MP4 -> {output.name}...", flush=True)
        with tempfile.NamedTemporaryFile(
            dir=output.parent, suffix=".part", delete=False
        ) as tmp:
            partial = Path(tmp.name)
        try:
            with partial.open("wb") as stream:
                for chunk in volume.read_file("output.mp4"):
                    stream.write(chunk)
            if not args.overwrite and output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)

    print(f"[modal] Saved {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
