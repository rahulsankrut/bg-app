"""Bundled minimalist studio preset catalog and background frame preparation."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from . import BACKGROUNDS_DIR
from .ffmpeg_utils import VIDEO_EXTENSIONS, find_ffmpeg

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    description: str
    lighting: str
    filename: str

    @property
    def path(self) -> Path:
        return BACKGROUNDS_DIR / self.filename


@dataclass(frozen=True)
class ResolvedBackground:
    label: str
    path: Path
    is_video: bool
    preset: Optional[Preset] = None


def load_presets() -> list[Preset]:
    catalog_path = BACKGROUNDS_DIR / "presets.json"
    if not catalog_path.is_file():
        return []
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    presets: list[Preset] = []
    for item in raw.get("presets", []):
        p = Preset(
            id=item["id"],
            title=item["title"],
            description=item["description"],
            lighting=item.get("lighting", "balanced daylight"),
            filename=item["filename"],
        )
        if p.path.is_file():
            presets.append(p)
    return presets


def resolve_background(spec: str) -> ResolvedBackground:
    """Resolve either a bundled preset ID or a custom image/video file path."""
    presets = {p.id: p for p in load_presets()}
    if spec in presets:
        p = presets[spec]
        return ResolvedBackground(label=p.id, path=p.path, is_video=False, preset=p)

    # Case-insensitive or underscore-tolerant preset match
    norm = spec.strip().lower().replace("_", "-")
    if norm in presets:
        p = presets[norm]
        return ResolvedBackground(label=p.id, path=p.path, is_video=False, preset=p)

    candidate = Path(spec).expanduser()
    if candidate.is_file():
        ext = candidate.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            return ResolvedBackground(label=candidate.stem, path=candidate, is_video=False)
        if ext in VIDEO_EXTENSIONS:
            return ResolvedBackground(label=candidate.stem, path=candidate, is_video=True)
        raise ValueError(
            f"Unsupported background file extension '{ext}'. "
            f"Use an image ({sorted(IMAGE_EXTENSIONS)}) or video ({sorted(VIDEO_EXTENSIONS)})."
        )

    available = ", ".join(sorted(presets.keys()))
    raise ValueError(
        f"Background '{spec}' is neither a bundled preset nor an existing file.\n"
        f"Available presets: {available}"
    )


def _cover_crop_resize(img: Image.Image, target_w: int, target_h: int, zoom: float = 1.0) -> Image.Image:
    """Aspect-preserving center cover-crop + Lanczos resize (zero stretching)."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    zoom = max(1.0, float(zoom))

    target_aspect = target_w / target_h
    src_aspect = src_w / src_h

    if src_aspect > target_aspect:
        # Source is wider -> match height, crop width
        crop_h = src_h / zoom
        crop_w = crop_h * target_aspect
    else:
        # Source is taller -> match width, crop height
        crop_w = src_w / zoom
        crop_h = crop_w / target_aspect

    left = (src_w - crop_w) / 2.0
    top = (src_h - crop_h) / 2.0
    box = (left, top, left + crop_w, top + crop_h)
    return img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS, box=box)


def style_background_pil_image(
    img: Image.Image,
    target_w: int,
    target_h: int,
    blur: float = 0.0,
    brightness: float = 1.0,
    zoom: float = 1.0,
) -> Image.Image:
    """Return styled RGB PIL Image of exact size (target_w, target_h)."""
    fitted = _cover_crop_resize(img, target_w, target_h, zoom=zoom)
    if blur and blur > 0.0:
        fitted = fitted.filter(ImageFilter.GaussianBlur(radius=float(blur)))
    if brightness and abs(brightness - 1.0) > 1e-3:
        fitted = ImageEnhance.Brightness(fitted).enhance(float(brightness))
    return fitted


def style_background_pil(
    img: Image.Image,
    target_w: int,
    target_h: int,
    blur: float = 0.0,
    brightness: float = 1.0,
    zoom: float = 1.0,
) -> np.ndarray:
    """Return float32 RGB [0, 1] array of shape (target_h, target_w, 3)."""
    fitted = style_background_pil_image(
        img, target_w, target_h, blur=blur, brightness=brightness, zoom=zoom
    )
    return np.asarray(fitted, dtype=np.float32) * (1.0 / 255.0)


def prepare_static_background_pil(
    path: Path,
    target_w: int,
    target_h: int,
    blur: float = 0.0,
    brightness: float = 1.0,
    zoom: float = 1.0,
) -> Image.Image:
    with Image.open(path) as img:
        return style_background_pil_image(
            img,
            target_w=target_w,
            target_h=target_h,
            blur=blur,
            brightness=brightness,
            zoom=zoom,
        )


def prepare_static_background(
    path: Path,
    target_w: int,
    target_h: int,
    blur: float = 0.0,
    brightness: float = 1.0,
    zoom: float = 1.0,
) -> np.ndarray:
    return np.asarray(
        prepare_static_background_pil(
            path,
            target_w=target_w,
            target_h=target_h,
            blur=blur,
            brightness=brightness,
            zoom=zoom,
        ),
        dtype=np.float32,
    ) * (1.0 / 255.0)


class BackgroundProvider:
    """Provides RGB PIL Image background frames (static image cached once, or looping video)."""

    def __init__(
        self,
        resolved: ResolvedBackground,
        target_w: int,
        target_h: int,
        fps: float,
        blur: float = 0.0,
        brightness: float = 1.0,
        zoom: float = 1.0,
    ) -> None:
        self.resolved = resolved
        self.target_w = target_w
        self.target_h = target_h
        self.fps = fps
        self.blur = blur
        self.brightness = brightness
        self.zoom = zoom
        self._static_frame: Optional[Image.Image] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._frame_bytes = target_w * target_h * 3

    def __enter__(self) -> "BackgroundProvider":
        if not self.resolved.is_video:
            self._static_frame = prepare_static_background_pil(
                self.resolved.path,
                self.target_w,
                self.target_h,
                blur=self.blur,
                brightness=self.brightness,
                zoom=self.zoom,
            )
        else:
            ffmpeg_bin = find_ffmpeg()
            # Use FFmpeg to scale/crop/loop the background video cleanly
            vf_parts = [
                f"scale={self.target_w}:{self.target_h}:force_original_aspect_ratio=increase",
                f"crop={self.target_w}:{self.target_h}",
            ]
            if self.blur and self.blur > 0:
                sigma = max(0.5, float(self.blur))
                vf_parts.append(f"gblur=sigma={sigma:.2f}")
            cmd = [
                ffmpeg_bin,
                "-v", "error",
                "-stream_loop", "-1",
                "-i", str(self.resolved.path),
                "-r", f"{self.fps:.6g}",
                "-vf", ",".join(vf_parts),
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "pipe:1",
            ]
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return self

    def next_frame(self) -> Image.Image:
        if self._static_frame is not None:
            return self._static_frame
        assert self._proc is not None and self._proc.stdout is not None
        buf = self._proc.stdout.read(self._frame_bytes)
        if len(buf) != self._frame_bytes:
            raise RuntimeError(f"Background video stream ended early: {self.resolved.path}")
        img = Image.frombytes("RGB", (self.target_w, self.target_h), buf)
        if self.brightness and abs(self.brightness - 1.0) > 1e-3:
            img = ImageEnhance.Brightness(img).enhance(float(self.brightness))
        return img

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
            self._proc = None
