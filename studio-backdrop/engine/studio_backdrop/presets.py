"""Bundled real-DSLR studio/office preset catalog and background frame preparation."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from . import BACKGROUNDS_DIR
from .ffmpeg_utils import VIDEO_EXTENSIONS, find_ffmpeg

HEIC_EXTENSIONS = frozenset({".heic", ".heif"})
IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
)


def ensure_readable_image_path(path: Path) -> Path:
    """Ensure a background image is readable by Pillow, converting macOS .heic/.heif via sips."""
    path = Path(path).expanduser()
    if path.suffix.lower() not in HEIC_EXTENSIONS:
        return path

    # If pillow-heif or native support already handles it, use directly
    try:
        with Image.open(path) as im:
            im.verify()
        return path
    except Exception:
        pass

    sips_bin = shutil.which("sips") or ("/usr/bin/sips" if Path("/usr/bin/sips").is_file() else None)
    if not sips_bin:
        raise ValueError(
            f"Cannot open HEIC image '{path.name}' on this system. Convert it to JPG or PNG first."
        )

    st = path.stat()
    key = hashlib.sha256(f"{path.resolve()}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:12]
    out_dir = Path.home() / ".cache" / "studio-backdrop" / "converted"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jpg = out_dir / f"{path.stem}_{key}.jpg"
    if out_jpg.is_file() and out_jpg.stat().st_size > 100:
        return out_jpg

    res = subprocess.run(
        [sips_bin, "-s", "format", "jpeg", str(path), "--out", str(out_jpg)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not out_jpg.is_file():
        raise ValueError(
            f"Could not convert HEIC image '{path.name}' to JPEG: {res.stderr.strip()}"
        )
    return out_jpg


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    description: str
    lighting: str
    filename: str
    default_blur: float = 3.5
    default_brightness: float = 1.0
    default_zoom: float = 1.0
    source: str = ""

    @property
    def path(self) -> Path:
        return BACKGROUNDS_DIR / self.filename


@dataclass(frozen=True)
class ResolvedBackground:
    label: str
    path: Path
    is_video: bool
    preset: Optional[Preset] = None


def _load_catalog_raw() -> dict:
    catalog_path = BACKGROUNDS_DIR / "presets.json"
    if not catalog_path.is_file():
        return {}
    return json.loads(catalog_path.read_text(encoding="utf-8"))


def get_default_preset_id() -> str:
    raw = _load_catalog_raw()
    return str(raw.get("default") or "executive-walnut-office")


def load_presets() -> list[Preset]:
    raw = _load_catalog_raw()
    presets: list[Preset] = []
    for item in raw.get("presets", []):
        p = Preset(
            id=item["id"],
            title=item["title"],
            description=item["description"],
            lighting=item.get("lighting", "balanced daylight"),
            filename=item["filename"],
            default_blur=float(item.get("default_blur", 3.5)),
            default_brightness=float(item.get("default_brightness", 1.0)),
            default_zoom=float(item.get("default_zoom", 1.0)),
            source=str(item.get("source", "")),
        )
        if p.path.is_file():
            presets.append(p)
    return presets


def resolve_background(spec: str) -> ResolvedBackground:
    """Resolve either a bundled preset ID (or legacy alias) or a custom image/video file path."""
    raw = _load_catalog_raw()
    aliases: dict[str, str] = {
        k.lower(): v for k, v in (raw.get("aliases") or {}).items()
    }
    presets = {p.id: p for p in load_presets()}

    norm = spec.strip().lower().replace("_", "-")
    if norm in presets:
        p = presets[norm]
        return ResolvedBackground(label=p.id, path=p.path, is_video=False, preset=p)

    if norm in aliases and aliases[norm] in presets:
        p = presets[aliases[norm]]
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


def effective_style(
    resolved: ResolvedBackground,
    blur: Optional[float] = None,
    brightness: Optional[float] = None,
    zoom: Optional[float] = None,
) -> tuple[float, float, float]:
    """Resolve user overrides vs per-preset calibrated DSLR optical defaults."""
    if resolved.preset is not None:
        eff_blur = resolved.preset.default_blur if blur is None else float(blur)
        eff_bright = resolved.preset.default_brightness if brightness is None else float(brightness)
        eff_zoom = resolved.preset.default_zoom if zoom is None else float(zoom)
    else:
        eff_blur = 0.0 if blur is None else float(blur)
        eff_bright = 1.0 if brightness is None else float(brightness)
        eff_zoom = 1.0 if zoom is None else float(zoom)
    return max(0.0, eff_blur), max(0.2, eff_bright), max(1.0, eff_zoom)


def _cover_crop_resize(img: Image.Image, target_w: int, target_h: int, zoom: float = 1.0) -> Image.Image:
    """Aspect-preserving center cover-crop + Lanczos resize (zero stretching)."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    zoom = max(1.0, float(zoom))

    target_aspect = target_w / target_h
    src_aspect = src_w / src_h

    if src_aspect > target_aspect:
        crop_h = src_h / zoom
        crop_w = crop_h * target_aspect
    else:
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
    """Return styled RGB PIL Image of exact size (target_w, target_h).

    Blur radius is defined in 1080p-equivalent pixels and automatically scaled by
    `target_h / 1080` so 720p, 1080p, and 4K videos receive identical optical bokeh.
    """
    fitted = _cover_crop_resize(img, target_w, target_h, zoom=zoom)
    if blur and blur > 0.0:
        scaled_radius = float(blur) * (target_h / 1080.0)
        fitted = fitted.filter(ImageFilter.GaussianBlur(radius=scaled_radius))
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
    readable = ensure_readable_image_path(path)
    with Image.open(readable) as img:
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
        blur: Optional[float] = None,
        brightness: Optional[float] = None,
        zoom: Optional[float] = None,
    ) -> None:
        self.resolved = resolved
        self.target_w = target_w
        self.target_h = target_h
        self.fps = fps
        self.blur, self.brightness, self.zoom = effective_style(
            resolved, blur=blur, brightness=brightness, zoom=zoom
        )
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
            vf_parts = [
                f"scale={self.target_w}:{self.target_h}:force_original_aspect_ratio=increase",
                f"crop={self.target_w}:{self.target_h}",
            ]
            if self.blur and self.blur > 0:
                sigma = max(0.5, float(self.blur) * (self.target_h / 1080.0))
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
