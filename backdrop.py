# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["modal==1.7.1"]
# ///
"""Run with uv run backdrop.py VIDEO [PRESET_OR_FILE]."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal


def render(video, background, volume):
    subprocess.run(
        [sys.executable, "-m", "studio_backdrop.cli", "render", video,
         "--bg", background, "--output", "/job/output.mp4", "--speed", "fast"],
        check=True,
    )
    volume.commit()


def main():
    plugin = Path(__file__).resolve().parent / "studio-backdrop"
    assets = plugin / "assets/backgrounds"
    catalog = json.loads((assets / "presets.json").read_text())
    presets = [item["id"] for item in catalog["presets"]]
    parser = argparse.ArgumentParser(description="Replace a video background on Modal.")
    parser.add_argument("video", type=Path)
    parser.add_argument("background", nargs="?", default=catalog["default"],
                        help="Image, looping video, or one of " + ", ".join(presets))
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    videos = {".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi"}
    if not video.is_file() or video.suffix.lower() not in videos:
        parser.error("Choose an existing video: " + ", ".join(sorted(videos)))
    custom = None
    background = args.background
    label = background
    if background not in presets:
        custom = Path(background).expanduser().resolve()
        if not custom.is_file() or custom.suffix.lower() not in videos | {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"
        }:
            parser.error("Unknown preset or unsupported background file. See --help.")
        label = custom.stem
        background = "/job/background" + custom.suffix.lower()

    output = video.with_name(f"{video.stem}_{label}.mp4")
    if output.exists():
        parser.exit(1, f"Output already exists: {output}\n")
    image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
        .apt_install("ffmpeg")
        .pip_install("onnxruntime-gpu==1.20.1", "numpy==1.26.4", "pillow==11.3.0",
                     "imageio-ffmpeg==0.6.0")
        .env({"PYTHONPATH": "/opt/plugin/engine", "STUDIO_BACKDROP_CUDA": "1"})
        .add_local_dir(plugin / "engine/studio_backdrop", "/opt/plugin/engine/studio_backdrop",
                       copy=True, ignore=["**/__pycache__/**", "*.pyc"])
        .add_local_dir(assets, "/opt/plugin/assets/backgrounds", copy=True)
        .run_commands("python -c \"from studio_backdrop.models import ensure_model; ensure_model('mobilenetv3')\"")
    )
    app = modal.App("studio-backdrop")
    with modal.enable_output(), modal.Volume.ephemeral() as volume:
        worker = app.function(image=image, gpu="L4", cpu=4, memory=8192, timeout=10800,
                              volumes={"/job": volume}, serialized=True)(render)
        source = "/input" + video.suffix.lower()
        print(f"Uploading {video.name}", flush=True)
        with volume.batch_upload() as batch:
            batch.put_file(video, source)
            if custom:
                batch.put_file(custom, Path(background).name)
        with app.run():
            worker.remote("/job" + source, background, volume)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with partial.open("wb") as stream:
                for chunk in volume.read_file("output.mp4"):
                    stream.write(chunk)
            os.link(partial, output)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
