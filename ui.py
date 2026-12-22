#!/usr/bin/env python3
"""Studio Backdrop — Standalone Local Web UI (No Antigravity Required).

Launch via:
    ./start-ui.sh
    (or double-click "Launch Studio Backdrop.command" on macOS)

Runs a zero-dependency stdlib HTTP server on 127.0.0.1 that drives BOTH:
  - Modal L4 Cloud GPU rendering (via backdrop.py)
  - Local Mac / CPU rendering (via studio_backdrop engine)
"""

from __future__ import annotations

import argparse
import io
import json
import mimetypes
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent
PLUGIN_DIR = REPO_ROOT / "studio-backdrop"
ENGINE_DIR = PLUGIN_DIR / "engine"
UI_DIR = REPO_ROOT / "ui"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from PIL import Image  # noqa: E402
from studio_backdrop import __version__  # noqa: E402
from studio_backdrop.ffmpeg_utils import (  # noqa: E402
    VIDEO_EXTENSIONS,
    choose_video_encoder,
    extract_sample_frames,
    find_ffmpeg,
    probe_video,
)
from studio_backdrop.matte import MatteConfig, RVMMattingEngine, composite_frame  # noqa: E402
from studio_backdrop.pipeline import discover_videos  # noqa: E402
from studio_backdrop.presets import (  # noqa: E402
    IMAGE_EXTENSIONS,
    effective_style,
    get_default_preset_id,
    load_presets,
    prepare_static_background_pil,
    resolve_background,
    style_background_pil_image,
)

CACHE_ROOT = Path.home() / ".cache" / "studio-backdrop" / "ui"
UPLOADS_DIR = CACHE_ROOT / "uploads"
PREVIEWS_DIR = CACHE_ROOT / "previews"

PROGRESS_RE = re.compile(
    r":\s*(\d+(?:\.\d+)?)%\s*\((\d+)/(\d+)\s+frames,\s*(\d+(?:\.\d+)?)\s*fps(?:,\s*ETA\s*(\d+)s)?\)"
)
MODAL_URL_RE = re.compile(r"https://(?:www\.)?modal\.com/\S+")


def _find_uvx() -> Optional[str]:
    for cand in (
        shutil.which("uvx"),
        str(Path.home() / ".local/bin/uvx"),
        str(Path.home() / ".cargo/bin/uvx"),
        "/usr/local/bin/uvx",
        "/opt/homebrew/bin/uvx",
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _write_modal_toml_default(token_id: str, token_secret: str) -> None:
    """Safely upsert [default] token_id/token_secret in ~/.modal.toml with mode 0600."""
    toml_path = Path.home() / ".modal.toml"
    existing = toml_path.read_text(encoding="utf-8") if toml_path.is_file() else ""

    lines = existing.splitlines()
    out_lines: list[str] = []
    in_default = False
    found_default = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_default:
                in_default = False
            if stripped == "[default]":
                in_default = True
                found_default = True
                out_lines.append("[default]")
                out_lines.append(f'token_id = "{token_id}"')
                out_lines.append(f'token_secret = "{token_secret}"')
                out_lines.append("active = true")
                continue
        if in_default:
            # Skip old token_id / token_secret / active keys in [default], keep any custom keys
            key = stripped.split("=", 1)[0].strip() if "=" in stripped else ""
            if key in ("token_id", "token_secret", "active"):
                continue
        out_lines.append(line)

    if not found_default:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.extend(
            [
                "[default]",
                f'token_id = "{token_id}"',
                f'token_secret = "{token_secret}"',
                "active = true",
            ]
        )

    tmp = toml_path.with_name(".modal.toml.tmp")
    tmp.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(toml_path)
    os.chmod(toml_path, 0o600)


def _find_uv() -> Optional[str]:
    for cand in (
        shutil.which("uv"),
        str(Path.home() / ".local/bin/uv"),
        str(Path.home() / ".cargo/bin/uv"),
        "/usr/local/bin/uv",
        "/opt/homebrew/bin/uv",
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _is_modal_configured() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    modal_toml = Path.home() / ".modal.toml"
    if modal_toml.is_file():
        try:
            text = modal_toml.read_text(encoding="utf-8", errors="ignore")
            return "token_id" in text and "token_secret" in text
        except Exception:
            return False
    return False


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or f"file_{uuid.uuid4().hex[:8]}"


def _video_meta_dict(path: Path) -> dict[str, Any]:
    info = probe_video(path)
    return {
        "path": str(path),
        "name": path.name,
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 2),
        "duration": round(info.duration, 2),
        "frame_count_est": info.frame_count_est,
        "has_audio": info.has_audio,
        "audio_codec": info.audio_codec,
        "video_codec": info.video_codec,
        "size_mb": round(path.stat().st_size / 1e6, 1),
    }


def _run_osascript_picker(script: str) -> list[Path]:
    if platform.system() != "Darwin":
        raise RuntimeError("Native Finder picker is only available on macOS; use drag & drop instead.")
    res = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        # User cancelled dialog (-128) -> return empty list cleanly
        if "-128" in res.stderr or "User canceled" in res.stderr:
            return []
        raise RuntimeError(res.stderr.strip() or "Finder dialog failed.")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return [Path(ln) for ln in lines if Path(ln).exists()]


@dataclass
class JobItemState:
    input_path: str
    input_name: str
    output_path: str = ""
    status: str = "queued"  # queued | running | done | error | cancelled
    phase: str = "Queued"
    percent: float = 0.0
    render_fps: float = 0.0
    eta_sec: Optional[int] = None
    error: Optional[str] = None


@dataclass
class RenderJob:
    id: str
    backend: str  # "modal" | "local"
    background: str
    speed: str
    bg_blur: Optional[float]
    bg_brightness: Optional[float]
    bg_zoom: Optional[float]
    edge_tightness: float
    overwrite: bool
    output_dir: Optional[str]
    items: list[JobItemState] = field(default_factory=list)
    status: str = "queued"  # queued | running | completed | cancelled | error
    phase: str = "Starting..."
    overall_percent: float = 0.0
    current_index: int = 0
    started_at: float = field(default_factory=time.monotonic)
    elapsed_sec: float = 0.0
    logs: list[str] = field(default_factory=list)
    cancelled: bool = False
    _proc: Optional[subprocess.Popen[str]] = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_log(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        with self._lock:
            self.logs.append(line)
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (
                round(time.monotonic() - self.started_at, 1)
                if self.status in ("queued", "running")
                else self.elapsed_sec
            )
            return {
                "id": self.id,
                "backend": self.backend,
                "background": self.background,
                "speed": self.speed,
                "status": self.status,
                "phase": self.phase,
                "overall_percent": round(self.overall_percent, 1),
                "current_index": self.current_index,
                "total_videos": len(self.items),
                "elapsed_sec": elapsed,
                "items": [
                    {
                        "input_path": it.input_path,
                        "input_name": it.input_name,
                        "output_path": it.output_path,
                        "status": it.status,
                        "phase": it.phase,
                        "percent": round(it.percent, 1),
                        "render_fps": it.render_fps,
                        "eta_sec": it.eta_sec,
                        "error": it.error,
                    }
                    for it in self.items
                ],
                "logs": list(self.logs[-80:]),
            }


class AppState:
    """Shared thread-safe runtime state for the local Web UI."""

    def __init__(self) -> None:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.allowed_paths: set[Path] = set()
        self.jobs: dict[str, RenderJob] = {}
        self.preset_thumbs: dict[str, bytes] = {}
        # LRU matte cache: (video_path, ts_key, speed) -> (frame_u8, fgr, pha, w, h, ts_sec)
        self.matte_cache: OrderedDict[tuple[str, int, str], tuple] = OrderedDict()
        self.preview_engines: dict[str, RVMMattingEngine] = {}
        self.preview_lock = threading.Lock()
        self.modal_setup_lock = threading.Lock()
        self.modal_setup_state: dict[str, Any] = {
            "status": "idle",  # idle | running | connected | error | cancelled
            "message": "",
            "auth_url": None,
        }
        self._modal_proc: Optional[subprocess.Popen[str]] = None

        # Pre-allow all bundled background images
        for p in load_presets():
            self.allow_path(p.path)

    def get_modal_setup_state(self) -> dict[str, Any]:
        with self.modal_setup_lock:
            snap = dict(self.modal_setup_state)
        snap["modal_configured"] = _is_modal_configured() and _find_uv() is not None
        snap["uv_available"] = _find_uv() is not None
        return snap

    def cancel_modal_setup(self) -> bool:
        with self.modal_setup_lock:
            proc = self._modal_proc
            self.modal_setup_state["status"] = "cancelled"
            self.modal_setup_state["message"] = "Modal sign-in cancelled."
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            return True
        return False

    def start_modal_browser_auth(self) -> dict[str, Any]:
        uv_bin = _find_uv()
        uvx_bin = _find_uvx()
        if not uv_bin and not uvx_bin:
            raise RuntimeError(
                "uv is not installed on this Mac yet. Install it once with: "
                "curl -LsSf https://astral.sh/uv/install.sh | sh"
            )

        with self.modal_setup_lock:
            if self._modal_proc is not None and self._modal_proc.poll() is None:
                return self.get_modal_setup_state()
            self.modal_setup_state = {
                "status": "running",
                "message": "Opening Modal sign-in in your browser... Click Approve on modal.com.",
                "auth_url": None,
            }

        cmd = (
            [uvx_bin, "--from", "modal==1.7.1", "modal", "token", "new"]
            if uvx_bin
            else [uv_bin, "tool", "run", "--from", "modal==1.7.1", "modal", "token", "new"]
        )

        def _worker() -> None:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                )
                with self.modal_setup_lock:
                    self._modal_proc = proc

                assert proc.stdout is not None
                last_line = ""
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    last_line = line
                    m = MODAL_URL_RE.search(line)
                    with self.modal_setup_lock:
                        if m:
                            self.modal_setup_state["auth_url"] = m.group(0).rstrip(".,)")
                            self.modal_setup_state["message"] = (
                                "Waiting for you to approve sign-in on modal.com..."
                            )
                        elif "Token verified" in line or "Token written" in line:
                            self.modal_setup_state["message"] = "Token verified! Saving credentials..."

                rc = proc.wait()
                with self.modal_setup_lock:
                    self._modal_proc = None
                    if self.modal_setup_state["status"] == "cancelled":
                        return
                    if rc == 0 and _is_modal_configured():
                        self.modal_setup_state["status"] = "connected"
                        self.modal_setup_state["message"] = "Modal account linked! Ready for L4 GPU renders."
                    else:
                        self.modal_setup_state["status"] = "error"
                        self.modal_setup_state["message"] = (
                            last_line or f"Modal setup exited with code {rc}."
                        )
            except Exception as exc:
                with self.modal_setup_lock:
                    self._modal_proc = None
                    self.modal_setup_state["status"] = "error"
                    self.modal_setup_state["message"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_modal_setup_state()

    def save_modal_token(self, token_id: str, token_secret: str) -> dict[str, Any]:
        token_id = token_id.strip()
        token_secret = token_secret.strip()
        if not token_id.startswith("ak-") or len(token_id) < 8:
            raise ValueError("Modal Token ID should start with 'ak-'.")
        if not token_secret.startswith("as-") or len(token_secret) < 8:
            raise ValueError("Modal Token Secret should start with 'as-'.")

        # Cancel any running OAuth flow first
        self.cancel_modal_setup()

        # Write ~/.modal.toml cleanly (0600) — instant, zero network wait, matches `modal token set`
        _write_modal_toml_default(token_id, token_secret)
        with self.modal_setup_lock:
            self.modal_setup_state = {
                "status": "connected",
                "message": "Modal API token saved to ~/.modal.toml! Ready for L4 GPU renders.",
                "auth_url": None,
            }
        return self.get_modal_setup_state()

    def allow_path(self, path: Path) -> None:
        with self.lock:
            self.allowed_paths.add(path.expanduser().resolve())

    def is_allowed(self, path: Path) -> bool:
        rp = path.expanduser().resolve()
        with self.lock:
            if rp in self.allowed_paths:
                return True
        for root in (UPLOADS_DIR.resolve(), PREVIEWS_DIR.resolve()):
            try:
                rp.relative_to(root)
                return True
            except ValueError:
                pass
        return False

    def get_preset_thumb(self, preset_id: str) -> Optional[bytes]:
        with self.lock:
            if preset_id in self.preset_thumbs:
                return self.preset_thumbs[preset_id]
        presets = {p.id: p for p in load_presets()}
        p = presets.get(preset_id)
        if not p or not p.path.is_file():
            return None
        with Image.open(p.path) as im:
            thumb = im.convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=84, optimize=True)
            data = buf.getvalue()
        with self.lock:
            self.preset_thumbs[preset_id] = data
        return data

    def generate_split_preview(
        self,
        video_path: Path,
        background: str,
        timestamp_pct: float = 20.0,
        speed: str = "balanced",
        bg_blur: Optional[float] = None,
        bg_brightness: Optional[float] = None,
        bg_zoom: Optional[float] = None,
        edge_tightness: float = 0.0,
    ) -> dict[str, Any]:
        self.allow_path(video_path)
        resolved_bg = resolve_background(background)
        self.allow_path(resolved_bg.path)

        info = probe_video(video_path)
        pct = max(0.0, min(98.0, float(timestamp_pct)))
        ts_sec = (
            min(max(info.duration * (pct / 100.0), 0.1), max(info.duration - 0.2, 0.0))
            if info.duration > 0
            else 0.0
        )
        # Bucket timestamp to nearest 0.25s for cache hits when dragging sliders
        ts_bucket = int(round(ts_sec * 4))
        matte_speed = "balanced" if speed == "quality" else speed
        cache_key = (str(video_path.resolve()), ts_bucket, matte_speed)

        with self.preview_lock:
            cached = self.matte_cache.get(cache_key)
            if cached is not None:
                self.matte_cache.move_to_end(cache_key)
                target_frame, fgr, pha, w, h, cached_ts = cached
            else:
                frames = extract_sample_frames(video_path, info, timestamp_sec=ts_sec, count=4)
                engine = self.preview_engines.get(matte_speed)
                if engine is None:
                    engine = RVMMattingEngine(
                        MatteConfig(speed=matte_speed, matte_max_side=1280, warmup_passes=2),
                        quiet=True,
                    )
                    self.preview_engines[matte_speed] = engine
                engine.reset()
                mw, mh = engine.config.matte_dimensions_for(info.width, info.height)
                dsr = engine.config.downsample_ratio_for(mw, mh)
                fgr = pha = None
                for i, fr in enumerate(frames):
                    m_in = engine.prepare_matte_input(fr, mw, mh)
                    if i == 0:
                        engine.warmup_on_frame(m_in, dsr)
                    fgr, pha = engine.step(m_in, dsr)
                assert fgr is not None and pha is not None
                target_frame = frames[-1]
                w, h, cached_ts = info.width, info.height, ts_sec
                self.matte_cache[cache_key] = (target_frame, fgr, pha, w, h, cached_ts)
                while len(self.matte_cache) > 5:
                    self.matte_cache.popitem(last=False)

        eff_blur, eff_bright, eff_zoom = effective_style(
            resolved_bg, blur=bg_blur, brightness=bg_brightness, zoom=bg_zoom
        )
        if resolved_bg.is_video:
            bg_info = probe_video(resolved_bg.path)
            bg_frames = extract_sample_frames(resolved_bg.path, bg_info, timestamp_sec=0.0, count=1)
            bg_img = style_background_pil_image(
                Image.fromarray(bg_frames[0]),
                w,
                h,
                blur=eff_blur,
                brightness=eff_bright,
                zoom=eff_zoom,
            )
        else:
            bg_img = prepare_static_background_pil(
                resolved_bg.path,
                w,
                h,
                blur=eff_blur,
                brightness=eff_bright,
                zoom=eff_zoom,
            )

        comp_pil = composite_frame(
            target_frame,
            fgr,
            pha,
            bg_img,
            white_despill=True,
            edge_tightness=edge_tightness,
            return_pil=True,
        )
        assert isinstance(comp_pil, Image.Image)

        # Save clean <=1280px before/after JPEGs for snappy browser split-slider
        out_w = min(1280, w)
        out_h = max(2, int(round(out_w * (h / float(w)))))
        token = uuid.uuid4().hex[:10]
        before_path = PREVIEWS_DIR / f"before_{token}.jpg"
        after_path = PREVIEWS_DIR / f"after_{token}.jpg"

        Image.fromarray(target_frame, mode="RGB").resize(
            (out_w, out_h), Image.Resampling.LANCZOS
        ).save(before_path, format="JPEG", quality=88)
        comp_pil.resize((out_w, out_h), Image.Resampling.LANCZOS).save(
            after_path, format="JPEG", quality=88
        )

        # Keep preview dir tidy (delete oldest previews beyond 30)
        old_files = sorted(PREVIEWS_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        for stale in old_files[:-30]:
            stale.unlink(missing_ok=True)

        return {
            "before_url": f"/api/media?path={urllib.parse.quote(str(before_path))}",
            "after_url": f"/api/media?path={urllib.parse.quote(str(after_path))}",
            "width": w,
            "height": h,
            "timestamp_sec": round(cached_ts, 2),
            "duration": round(info.duration, 2),
            "background": resolved_bg.label,
            "effective_blur": round(eff_blur, 2),
            "effective_brightness": round(eff_bright, 2),
            "effective_zoom": round(eff_zoom, 2),
        }

    def start_job(self, payload: dict[str, Any]) -> RenderJob:
        raw_videos = payload.get("videos") or []
        if not raw_videos:
            raise ValueError("Add at least one video first.")

        backend = str(payload.get("backend") or "modal").lower()
        if backend not in ("modal", "local"):
            raise ValueError("Backend must be 'modal' or 'local'.")

        background = str(payload.get("background") or get_default_preset_id())
        resolved_bg = resolve_background(background)
        self.allow_path(resolved_bg.path)

        speed = str(payload.get("speed") or "balanced")
        bg_blur = None if payload.get("bg_blur") in (None, "", "auto") else float(payload["bg_blur"])
        bg_brightness = (
            None
            if payload.get("bg_brightness") in (None, "", "auto")
            else float(payload["bg_brightness"])
        )
        bg_zoom = None if payload.get("bg_zoom") in (None, "", "auto") else float(payload["bg_zoom"])
        edge_tightness = float(payload.get("edge_tightness") or 0.0)
        overwrite = bool(payload.get("overwrite", True))
        output_dir = str(payload.get("output_dir") or "").strip() or None

        items: list[JobItemState] = []
        for vp_str in raw_videos:
            vp = Path(vp_str).expanduser().resolve()
            if not vp.is_file():
                raise FileNotFoundError(f"Video not found: {vp}")
            self.allow_path(vp)
            if output_dir:
                out_p = Path(output_dir).expanduser().resolve() / f"{vp.stem}_{resolved_bg.label}.mp4"
            else:
                out_p = vp.with_name(f"{vp.stem}_{resolved_bg.label}.mp4")
            self.allow_path(out_p)
            items.append(
                JobItemState(
                    input_path=str(vp),
                    input_name=vp.name,
                    output_path=str(out_p),
                )
            )

        job = RenderJob(
            id=uuid.uuid4().hex[:10],
            backend=backend,
            background=background,
            speed=speed,
            bg_blur=bg_blur,
            bg_brightness=bg_brightness,
            bg_zoom=bg_zoom,
            edge_tightness=edge_tightness,
            overwrite=overwrite,
            output_dir=output_dir,
            items=items,
            status="running",
            phase="Starting render...",
        )
        with self.lock:
            self.jobs[job.id] = job

        t = threading.Thread(target=self._run_job_thread, args=(job,), daemon=True)
        t.start()
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
        if not job:
            return False
        with job._lock:
            job.cancelled = True
            proc = job._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return True

    def _run_job_thread(self, job: RenderJob) -> None:
        uv_bin = _find_uv()
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{ENGINE_DIR}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        env["PYTHONUNBUFFERED"] = "1"

        total = len(job.items)
        errors = 0

        for idx, item in enumerate(job.items):
            if job.cancelled:
                item.status = "cancelled"
                item.phase = "Cancelled"
                continue

            with job._lock:
                job.current_index = idx + 1
                item.status = "running"
                item.phase = (
                    "Launching Modal L4 GPU worker..."
                    if job.backend == "modal"
                    else "Starting local render..."
                )
                job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"

            if job.backend == "modal":
                if not uv_bin:
                    item.status = "error"
                    item.error = "uv is required for Modal GPU runs. Install uv or switch to Local Mac."
                    item.phase = "Error"
                    errors += 1
                    continue
                cmd = [
                    uv_bin,
                    "run",
                    str(REPO_ROOT / "backdrop.py"),
                    item.input_path,
                    job.background,
                    "--speed",
                    job.speed,
                    "--edge-tightness",
                    str(job.edge_tightness),
                    "--output",
                    item.output_path,
                ]
                if job.overwrite:
                    cmd.append("--overwrite")
                if job.bg_blur is not None:
                    cmd += ["--bg-blur", str(job.bg_blur)]
                if job.bg_brightness is not None:
                    cmd += ["--bg-brightness", str(job.bg_brightness)]
                if job.bg_zoom is not None:
                    cmd += ["--bg-zoom", str(job.bg_zoom)]
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "studio_backdrop.cli",
                    "render",
                    item.input_path,
                    "--bg",
                    job.background,
                    "--speed",
                    job.speed,
                    "--edge-tightness",
                    str(job.edge_tightness),
                    "--output",
                    item.output_path,
                ]
                if job.overwrite:
                    cmd.append("--overwrite")
                if job.bg_blur is not None:
                    cmd += ["--bg-blur", str(job.bg_blur)]
                if job.bg_brightness is not None:
                    cmd += ["--bg-brightness", str(job.bg_brightness)]
                if job.bg_zoom is not None:
                    cmd += ["--bg-zoom", str(job.bg_zoom)]

            job.add_log(f"==> [{idx + 1}/{total}] {item.input_name} ({job.backend})")

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    start_new_session=True,
                )
                with job._lock:
                    job._proc = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    job.add_log(line)

                    # Parse live progress phases
                    m = PROGRESS_RE.search(line)
                    with job._lock:
                        if m:
                            pct = float(m.group(1))
                            fps_val = float(m.group(4))
                            eta_val = int(m.group(5)) if m.group(5) else None
                            item.percent = pct
                            item.render_fps = fps_val
                            item.eta_sec = eta_val
                            eta_txt = f" • ETA {eta_val}s" if eta_val is not None else ""
                            item.phase = f"Rendering {pct:.1f}% ({fps_val:.1f} fps{eta_txt})"
                        elif "[modal] Uploading" in line:
                            item.percent = max(item.percent, 5.0)
                            item.phase = "Uploading video to Modal..."
                        elif "[modal] Rendering on L4 GPU" in line:
                            item.percent = max(item.percent, 12.0)
                            item.phase = "Spinning up Modal L4 GPU..."
                        elif "[modal] Downloading" in line:
                            item.percent = max(item.percent, 94.0)
                            item.phase = "Downloading finished MP4..."
                        elif "Building image" in line or "Creating image" in line:
                            item.phase = "Building cloud GPU image (first run only)..."
                        job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"
                        job.overall_percent = (
                            sum(it.percent for it in job.items) / max(total, 1)
                        )

                rc = proc.wait()
                with job._lock:
                    job._proc = None
                    if job.cancelled:
                        item.status = "cancelled"
                        item.phase = "Cancelled"
                    elif rc == 0 and Path(item.output_path).is_file():
                        self.allow_path(Path(item.output_path))
                        item.status = "done"
                        item.percent = 100.0
                        item.eta_sec = 0
                        item.phase = "Complete"
                    else:
                        errors += 1
                        item.status = "error"
                        item.phase = "Failed"
                        last_err = job.logs[-1] if job.logs else f"Exited with code {rc}"
                        item.error = last_err
                    job.overall_percent = (
                        sum(it.percent for it in job.items) / max(total, 1)
                    )
            except Exception as exc:
                errors += 1
                with job._lock:
                    job._proc = None
                    item.status = "error"
                    item.phase = "Error"
                    item.error = str(exc)
                job.add_log(f"ERROR: {exc}")

        with job._lock:
            job.elapsed_sec = round(time.monotonic() - job.started_at, 1)
            if job.cancelled:
                job.status = "cancelled"
                job.phase = "Cancelled"
            elif errors > 0 and errors == total:
                job.status = "error"
                job.phase = "Render failed — check logs below"
            elif errors > 0:
                job.status = "completed"
                job.phase = f"Finished with {errors} error(s)"
                job.overall_percent = 100.0
            else:
                job.status = "completed"
                job.overall_percent = 100.0
                job.phase = (
                    "Complete!"
                    if total == 1
                    else f"All {total} videos complete!"
                )


def make_handler(state: AppState, shutdown_fn=None):
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal quiet unless STUDIO_BACKDROP_UI_DEBUG=1
            if os.environ.get("STUDIO_BACKDROP_UI_DEBUG") == "1":
                super().log_message(format, *args)

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            cache_control: str = "no-cache",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html_path = UI_DIR / "index.html"
                self._send_bytes(
                    html_path.read_bytes(),
                    "text/html; charset=utf-8",
                    cache_control="no-cache",
                )
                return

            if path == "/favicon.svg":
                logo = PLUGIN_DIR / "assets/logo.svg"
                if logo.is_file():
                    self._send_bytes(logo.read_bytes(), "image/svg+xml", cache_control="public, max-age=3600")
                    return

            if path == "/api/status":
                ffmpeg_bin = None
                encoder = None
                try:
                    ffmpeg_bin = find_ffmpeg()
                    enc = choose_video_encoder(ffmpeg_bin, prefer_hw=True)
                    encoder = enc[1] if len(enc) >= 2 else None
                except Exception:
                    pass

                uv_bin = _find_uv()
                modal_ok = _is_modal_configured() and uv_bin is not None
                presets = load_presets()
                self._send_json(
                    {
                        "version": __version__,
                        "platform": platform.system(),
                        "machine": platform.machine(),
                        "is_macos": platform.system() == "Darwin",
                        "ffmpeg_ok": ffmpeg_bin is not None,
                        "encoder": encoder,
                        "uv_available": uv_bin is not None,
                        "modal_configured": modal_ok,
                        "default_backend": "modal" if modal_ok else "local",
                        "default_preset": get_default_preset_id(),
                        "presets": [
                            {
                                "id": p.id,
                                "title": p.title,
                                "description": p.description,
                                "lighting": p.lighting,
                                "default_blur": p.default_blur,
                                "default_brightness": p.default_brightness,
                                "default_zoom": p.default_zoom,
                                "thumb_url": f"/presets/{p.id}.jpg",
                            }
                            for p in presets
                        ],
                    }
                )
                return

            if path.startswith("/presets/") and path.endswith(".jpg"):
                preset_id = path[len("/presets/") : -len(".jpg")]
                data = state.get_preset_thumb(preset_id)
                if data is None:
                    self._send_json({"error": "Preset not found"}, status=404)
                    return
                self._send_bytes(data, "image/jpeg", cache_control="public, max-age=86400")
                return

            if path == "/api/modal/setup":
                self._send_json(state.get_modal_setup_state())
                return

            if path.startswith("/api/jobs/"):
                job_id = path[len("/api/jobs/") :].strip("/")
                with state.lock:
                    job = state.jobs.get(job_id)
                if not job:
                    self._send_json({"error": "Job not found"}, status=404)
                    return
                self._send_json(job.to_dict())
                return

            if path == "/api/media":
                raw_p = (qs.get("path") or [""])[0]
                download = (qs.get("download") or ["0"])[0] == "1"
                if not raw_p:
                    self._send_json({"error": "Missing path"}, status=400)
                    return
                target = Path(raw_p).expanduser().resolve()
                if not target.is_file() or not state.is_allowed(target):
                    self._send_json({"error": "File not accessible"}, status=403)
                    return
                self._serve_file_with_range(target, download=download)
                return

            self._send_json({"error": "Not found"}, status=404)

        def _serve_file_with_range(self, target: Path, download: bool = False) -> None:
            size = target.stat().st_size
            ctype, _ = mimetypes.guess_type(str(target))
            ctype = ctype or "application/octet-stream"
            range_hdr = self.headers.get("Range")

            start = 0
            end = size - 1
            status = HTTPStatus.OK

            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                parts = spec.split("-")
                try:
                    if parts[0]:
                        start = int(parts[0])
                        end = int(parts[1]) if parts[1] else size - 1
                    else:
                        suffix = int(parts[1])
                        start = max(0, size - suffix)
                        end = size - 1
                    start = max(0, min(start, size - 1))
                    end = max(start, min(end, size - 1))
                    status = HTTPStatus.PARTIAL_CONTENT
                except Exception:
                    start, end, status = 0, size - 1, HTTPStatus.OK

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            try:
                with target.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(256 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                if path == "/api/pick-videos":
                    script = (
                        'set chosen to choose file with prompt "Select talking-head video(s)" '
                        'of type {"public.movie"} with multiple selections allowed\n'
                        'set out to ""\n'
                        'repeat with f in chosen\n'
                        '  set out to out & (POSIX path of f) & linefeed\n'
                        'end repeat\n'
                        'return out'
                    )
                    chosen = _run_osascript_picker(script)
                    videos = []
                    for p in chosen:
                        if p.suffix.lower() in VIDEO_EXTENSIONS:
                            state.allow_path(p)
                            videos.append(_video_meta_dict(p))
                    self._send_json({"videos": videos})
                    return

                if path == "/api/pick-folder":
                    script = (
                        'set folderPath to choose folder with prompt "Select a folder of videos"\n'
                        'return POSIX path of folderPath'
                    )
                    chosen = _run_osascript_picker(script)
                    videos = []
                    if chosen:
                        for p in discover_videos([chosen[0]], recursive=False):
                            state.allow_path(p)
                            videos.append(_video_meta_dict(p))
                    self._send_json({"videos": videos})
                    return

                if path == "/api/pick-background":
                    script = (
                        'set f to choose file with prompt "Choose a custom background image or video" '
                        'of type {"public.image", "public.movie"}\n'
                        'return POSIX path of f'
                    )
                    chosen = _run_osascript_picker(script)
                    if not chosen:
                        self._send_json({"background": None})
                        return
                    p = chosen[0]
                    state.allow_path(p)
                    self._send_json(
                        {
                            "background": {
                                "path": str(p),
                                "name": p.name,
                                "is_video": p.suffix.lower() in VIDEO_EXTENSIONS,
                                "preview_url": f"/api/media?path={urllib.parse.quote(str(p))}",
                            }
                        }
                    )
                    return

                if path in ("/api/upload-video", "/api/upload-background"):
                    # Raw binary streaming upload with X-Filename header (handles multi-GB 4K files cleanly)
                    raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "upload.mp4")
                    fname = _sanitize_filename(raw_name)
                    dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:6]}_{fname}"
                    remaining = int(self.headers.get("Content-Length") or 0)
                    if remaining <= 0:
                        self._send_json({"error": "Empty upload body"}, status=400)
                        return
                    with dest.open("wb") as out:
                        while remaining > 0:
                            chunk = self.rfile.read(min(512 * 1024, remaining))
                            if not chunk:
                                break
                            out.write(chunk)
                            remaining -= len(chunk)
                    state.allow_path(dest)
                    saved = [dest]

                    if path == "/api/upload-video":
                        videos = []
                        for p in saved:
                            if p.suffix.lower() in VIDEO_EXTENSIONS:
                                videos.append(_video_meta_dict(p))
                        self._send_json({"videos": videos})
                    else:
                        if not saved:
                            self._send_json({"error": "No file received"}, status=400)
                            return
                        p = saved[0]
                        if p.suffix.lower() not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
                            self._send_json({"error": f"Unsupported file type: {p.suffix}"}, status=400)
                            return
                        self._send_json(
                            {
                                "background": {
                                    "path": str(p),
                                    "name": p.name,
                                    "is_video": p.suffix.lower() in VIDEO_EXTENSIONS,
                                    "preview_url": f"/api/media?path={urllib.parse.quote(str(p))}",
                                }
                            }
                        )
                    return

                if path == "/api/probe":
                    body = self._read_json()
                    raw_paths = body.get("paths") or []
                    videos = []
                    for s in raw_paths:
                        p = Path(s).expanduser().resolve()
                        if p.is_dir():
                            for child in discover_videos([p], recursive=False):
                                state.allow_path(child)
                                videos.append(_video_meta_dict(child))
                        elif p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                            state.allow_path(p)
                            videos.append(_video_meta_dict(p))
                    self._send_json({"videos": videos})
                    return

                if path == "/api/preview":
                    body = self._read_json()
                    vp = Path(body["video_path"]).expanduser().resolve()
                    if not vp.is_file():
                        self._send_json({"error": f"Video not found: {vp}"}, status=404)
                        return
                    res = state.generate_split_preview(
                        video_path=vp,
                        background=str(body.get("background") or get_default_preset_id()),
                        timestamp_pct=float(body.get("timestamp_pct", 20.0)),
                        speed=str(body.get("speed") or "balanced"),
                        bg_blur=(
                            None
                            if body.get("bg_blur") in (None, "", "auto")
                            else float(body["bg_blur"])
                        ),
                        bg_brightness=(
                            None
                            if body.get("bg_brightness") in (None, "", "auto")
                            else float(body["bg_brightness"])
                        ),
                        bg_zoom=(
                            None
                            if body.get("bg_zoom") in (None, "", "auto")
                            else float(body["bg_zoom"])
                        ),
                        edge_tightness=float(body.get("edge_tightness") or 0.0),
                    )
                    self._send_json(res)
                    return

                if path == "/api/modal/connect":
                    res = state.start_modal_browser_auth()
                    self._send_json(res)
                    return

                if path == "/api/modal/cancel":
                    state.cancel_modal_setup()
                    self._send_json(state.get_modal_setup_state())
                    return

                if path == "/api/modal/token":
                    body = self._read_json()
                    res = state.save_modal_token(
                        str(body.get("token_id") or ""),
                        str(body.get("token_secret") or ""),
                    )
                    self._send_json(res)
                    return

                if path == "/api/jobs":
                    body = self._read_json()
                    job = state.start_job(body)
                    self._send_json(job.to_dict(), status=201)
                    return

                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
                    ok = state.cancel_job(job_id)
                    self._send_json({"cancelled": ok})
                    return

                if path == "/api/reveal":
                    body = self._read_json()
                    target = Path(body.get("path") or "").expanduser().resolve()
                    if not target.exists() or not state.is_allowed(target):
                        self._send_json({"error": "Path not accessible"}, status=403)
                        return
                    if platform.system() == "Darwin":
                        subprocess.Popen(["open", "-R", str(target)])
                    elif platform.system() == "Linux":
                        subprocess.Popen(["xdg-open", str(target.parent)])
                    self._send_json({"ok": True})
                    return

                if path == "/api/shutdown":
                    body = self._read_json()
                    force = bool(body.get("force", False))
                    with state.lock:
                        busy = any(j.status in ("queued", "running") for j in state.jobs.values())
                    if busy and not force:
                        self._send_json(
                            {"error": "A render is currently running. Cancel it first or confirm quit."},
                            status=409,
                        )
                        return
                    self._send_json({"ok": True, "message": "Shutting down Studio Backdrop..."})
                    if shutdown_fn is not None:
                        threading.Timer(0.25, shutdown_fn).start()
                    return

                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return StudioHandler


def _find_open_port(host: str, preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the Studio Backdrop local Web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    args = parser.parse_args(argv)

    port = _find_open_port(args.host, args.port)
    state = AppState()
    server_holder: list[ThreadingHTTPServer] = []

    def _trigger_shutdown() -> None:
        if server_holder:
            server_holder[0].shutdown()

    server = ThreadingHTTPServer((args.host, port), make_handler(state, shutdown_fn=_trigger_shutdown))
    server_holder.append(server)
    server.daemon_threads = True
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    print(f"Studio Backdrop UI v{__version__} running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Studio Backdrop UI.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
