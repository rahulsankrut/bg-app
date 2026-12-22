"""Download and cache Robust Video Matting (RVM) ONNX models."""

from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import BUNDLED_MODELS_DIR


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    url: str
    min_bytes: int
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "mobilenetv3": ModelSpec(
        name="mobilenetv3",
        filename="rvm_mobilenetv3_fp32.onnx",
        url=(
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
            "v1.0.0/rvm_mobilenetv3_fp32.onnx"
        ),
        min_bytes=12_000_000,  # ~14.28 MB
        description="Fast, crisp temporal human matting (recommended for Intel Mac CPU).",
    ),
    "mobilenetv3_fp16": ModelSpec(
        name="mobilenetv3_fp16",
        filename="rvm_mobilenetv3_fp16.onnx",
        url=(
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
            "v1.0.0/rvm_mobilenetv3_fp16.onnx"
        ),
        min_bytes=6_000_000,  # ~7.5 MB
        description="FP16 Tensor Core temporal matting (2x faster on NVIDIA T4/L4/A10 GPUs).",
    ),
    "resnet50": ModelSpec(
        name="resnet50",
        filename="rvm_resnet50_fp32.onnx",
        url=(
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
            "v1.0.0/rvm_resnet50_fp32.onnx"
        ),
        min_bytes=95_000_000,  # ~102.50 MB
        description="Higher-detail temporal matting backbone (slower on CPU).",
    ),
    "resnet50_fp16": ModelSpec(
        name="resnet50_fp16",
        filename="rvm_resnet50_fp16.onnx",
        url=(
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/"
            "v1.0.0/rvm_resnet50_fp16.onnx"
        ),
        min_bytes=45_000_000,  # ~51.8 MB
        description="FP16 Tensor Core ResNet50 matting (2x faster on NVIDIA T4/L4/A10 GPUs).",
    ),
}


def resolve_model_key(backbone: str, prefer_fp16: bool = False) -> str:
    if prefer_fp16 and f"{backbone}_fp16" in MODEL_SPECS:
        return f"{backbone}_fp16"
    return backbone


def get_cache_dir() -> Path:
    override = os.environ.get("STUDIO_BACKDROP_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "studio-backdrop" / "models"


def find_existing_model(backbone: str) -> Path | None:
    if backbone not in MODEL_SPECS:
        raise ValueError(f"Unknown backbone '{backbone}'. Choose from: {list(MODEL_SPECS)}")
    spec = MODEL_SPECS[backbone]

    # 1. Check bundled plugin models directory (supports offline transfer!)
    bundled = BUNDLED_MODELS_DIR / spec.filename
    if bundled.is_file() and bundled.stat().st_size >= spec.min_bytes:
        return bundled

    # 2. Check user cache directory
    cached = get_cache_dir() / spec.filename
    if cached.is_file() and cached.stat().st_size >= spec.min_bytes:
        return cached

    return None


def ensure_model(backbone: str = "mobilenetv3", quiet: bool = False) -> Path:
    """Return local path to RVM ONNX checkpoint, downloading automatically if needed."""
    existing = find_existing_model(backbone)
    if existing is not None:
        return existing

    spec = MODEL_SPECS[backbone]
    cache_dir = get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / spec.filename
    tmp = cache_dir / f".{spec.filename}.download"

    if not quiet:
        print(
            f"[studio-backdrop] Downloading {spec.filename} ({spec.description})...",
            file=sys.stderr,
            flush=True,
        )

    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "studio-backdrop-plugin/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 256 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if not quiet and total > 0:
                    pct = min(100, int(downloaded * 100 / total))
                    print(
                        f"\r[studio-backdrop] Downloading {spec.filename}: {pct}% "
                        f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)",
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )
        if not quiet:
            print("", file=sys.stderr, flush=True)

        if tmp.stat().st_size < spec.min_bytes:
            raise RuntimeError(
                f"Downloaded model {spec.filename} looks truncated "
                f"({tmp.stat().st_size} bytes < {spec.min_bytes})."
            )
        tmp.replace(dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
