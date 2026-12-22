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
from pathlib import Path
from typing import Optional

import modal

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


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
) -> None:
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


def main(argv: Optional[list[str]] = None) -> int:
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
            gpu="L4",
            cpu=4,
            memory=8192,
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
            f"[modal] Rendering on L4 GPU (preset={label}, speed={args.speed})...",
            flush=True,
        )
        with app.run():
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
