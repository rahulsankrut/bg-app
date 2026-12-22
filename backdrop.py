# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["modal==1.7.1"]
# ///
"""Run Studio Backdrop on a Modal L4 GPU:

    uv run backdrop.py VIDEO [PRESET_OR_FILE] [--speed balanced] [--bg-blur 3.5]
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
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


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
) -> None:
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
    assets = plugin / "assets/backgrounds"
    catalog = json.loads((assets / "presets.json").read_text(encoding="utf-8"))
    presets = [item["id"] for item in catalog["presets"]]
    aliases = {k.lower(): v for k, v in (catalog.get("aliases") or {}).items()}

    parser = argparse.ArgumentParser(
        description="Replace a video background on a Modal L4 GPU."
    )
    parser.add_argument("video", type=Path, help="Input video file.")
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
        help="Optional explicit output .mp4 path (defaults to beside input video).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    args = parser.parse_args(argv)

    video = args.video.expanduser().resolve()
    if not video.is_file() or video.suffix.lower() not in VIDEO_EXTS:
        parser.error("Choose an existing video: " + ", ".join(sorted(VIDEO_EXTS)))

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
        background = "/job/background" + custom.suffix.lower()

    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else video.with_name(f"{video.stem}_{label}.mp4")
    )
    if output.exists() and not args.overwrite:
        parser.exit(1, f"Output already exists: {output} (pass --overwrite to replace)\n")
    output.parent.mkdir(parents=True, exist_ok=True)

    backbone = "resnet50" if args.speed == "quality" else "mobilenetv3"
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11"
        )
        .apt_install("ffmpeg")
        .pip_install(
            "onnxruntime-gpu==1.20.1",
            "numpy==1.26.4",
            "pillow==11.3.0",
            "imageio-ffmpeg==0.6.0",
        )
        .env({"PYTHONPATH": "/opt/plugin/engine", "STUDIO_BACKDROP_CUDA": "1"})
        .add_local_dir(
            plugin / "engine/studio_backdrop",
            "/opt/plugin/engine/studio_backdrop",
            copy=True,
            ignore=["**/__pycache__/**", "*.pyc"],
        )
        .add_local_dir(assets, "/opt/plugin/assets/backgrounds", copy=True)
        .run_commands(
            f"python -c \"from studio_backdrop.models import ensure_model; ensure_model('{backbone}')\""
        )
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

        source = "/input" + video.suffix.lower()
        print(f"[modal] Uploading {video.name} ({video.stat().st_size / 1e6:.1f} MB)...", flush=True)
        with volume.batch_upload() as batch:
            batch.put_file(video, source)
            if custom:
                batch.put_file(custom, Path(background).name)

        print(f"[modal] Rendering on L4 GPU (preset={label}, speed={args.speed})...", flush=True)
        with app.run():
            worker.remote(
                "/job" + source,
                background,
                volume,
                speed=args.speed,
                bg_blur=args.bg_blur,
                bg_brightness=args.bg_brightness,
                bg_zoom=args.bg_zoom,
                edge_tightness=args.edge_tightness,
                matte_max_side=args.matte_max_side,
                crf=args.crf,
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
            if args.overwrite:
                partial.replace(output)
            else:
                os.link(partial, output)
        finally:
            partial.unlink(missing_ok=True)

    print(f"[modal] Saved {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
