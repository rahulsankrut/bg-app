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
WORKER_CPU_CORES = 4
WORKER_MEM_GIB = 8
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
) -> dict[str, Any]:
    t0 = time.monotonic()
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

        print("[modal] Pulling video directly from Google Drive inside L4 container...", flush=True)
        local_in, drive_info = download_gdrive_file(gdrive_source, Path("/tmp/gdrive_input.mp4"))
        print(
            f"[modal] Pulled {drive_info.filename} ({local_in.stat().st_size / 1e6:.1f} MB) from Google Drive.",
            flush=True,
        )
        video = str(local_in)

    cmd = [
        sys.executable,
        "-m",
        "studio_backdrop.cli",
        "render",
        video,
        "--bg",
        background,
        "--output",
        "/job/output.mp4",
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
    if bg_blur is not None:
        cmd += ["--bg-blur", str(bg_blur)]
    if bg_brightness is not None:
        cmd += ["--bg-brightness", str(bg_brightness)]
    if bg_zoom is not None:
        cmd += ["--bg-zoom", str(bg_zoom)]
    subprocess.run(cmd, check=True)
    volume.commit()
    return {"gpu_seconds": round(time.monotonic() - t0, 2), "gpu_name": gpu_name}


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
    from studio_backdrop.models import MODEL_SPECS

    model_spec = MODEL_SPECS[backbone]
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
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python=container_python
        )
        .apt_install("ffmpeg")
        .pip_install(
            "onnxruntime-gpu==1.20.2",
            "numpy==1.26.4",
            "pillow==11.3.0",
            "imageio-ffmpeg==0.6.0",
        )
        .env(
            {
                "PYTHONPATH": "/opt/plugin/engine",
                "STUDIO_BACKDROP_CUDA": "1",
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

    app = modal.App("studio-backdrop")
    with modal.enable_output(), modal.Volume.ephemeral() as volume:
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
            f"[modal] Rendering on Modal GPU (L4 -> T4 -> A10 auto-fallback, preset={label}, speed={args.speed})...",
            flush=True,
        )
        t_remote = time.monotonic()
        with app.run():
            remote_stats = worker.remote(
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
        gpu_secs = (
            float(remote_stats.get("gpu_seconds"))
            if isinstance(remote_stats, dict) and remote_stats.get("gpu_seconds") is not None
            else (time.monotonic() - t_remote)
        )
        allocated_gpu = (
            str(remote_stats.get("gpu_name"))
            if isinstance(remote_stats, dict) and remote_stats.get("gpu_name")
            else "L4"
        )
        cost_info = estimate_modal_cost(gpu_secs, allocated_gpu)
        print(f"[modal] COST_JSON {json.dumps(cost_info)}", flush=True)
        print(
            f"[modal] {cost_info['gpu']} GPU compute: {cost_info['gpu_seconds']:.1f}s "
            f"(~${cost_info['estimated_usd']:.4f} at ${cost_info['rate_per_sec'] * 60:.3f}/min)",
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
