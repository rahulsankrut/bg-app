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
from datetime import datetime, timezone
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
from studio_backdrop.gdrive import (  # noqa: E402
    DriveFileInfo,
    download_gdrive_file,
    extract_gdrive_file_id,
    is_gdrive_url,
    resolve_gdrive_link,
    sanitize_drive_filename,
)
from studio_backdrop.matte import MatteConfig, RVMMattingEngine, composite_frame  # noqa: E402
from studio_backdrop.pipeline import discover_videos  # noqa: E402
from studio_backdrop.presets import (  # noqa: E402
    HEIC_EXTENSIONS,
    IMAGE_EXTENSIONS,
    effective_style,
    ensure_readable_image_path,
    get_default_preset_id,
    load_presets,
    prepare_static_background_pil,
    resolve_background,
    style_background_pil_image,
)

CACHE_ROOT = Path.home() / ".cache" / "studio-backdrop" / "ui"
UPLOADS_DIR = CACHE_ROOT / "uploads"
PREVIEWS_DIR = CACHE_ROOT / "previews"
GDRIVE_CACHE_DIR = CACHE_ROOT / "gdrive"
PID_FILE = CACHE_ROOT / "server.pid"
SERVER_INFO_FILE = CACHE_ROOT / "server.json"
BILLING_STATE_FILE = CACHE_ROOT / "billing_state.json"

DEFAULT_MODAL_MONTHLY_CREDITS_USD = 30.0
MODAL_L4_RATE_PER_SEC_USD = 0.000206 + 2 * 0.0000131 + 6 * 0.00000222
MODAL_L4_RATE_PER_MIN_USD = round(MODAL_L4_RATE_PER_SEC_USD * 60.0, 4)


class ActiveJobConflictError(RuntimeError):
    def __init__(self, message: str, active_job_id: str) -> None:
        super().__init__(message)
        self.active_job_id = active_job_id

PROGRESS_RE = re.compile(
    r"(?:\[studio-backdrop\]\s+([^:\s]+))?:\s*(\d+(?:\.\d+)?)%\s*\((\d+)/(\d+)\s+frames,\s*(\d+(?:\.\d+)?)\s*fps(?:,\s*ETA\s*(\d+)s)?\)"
)
PARALLEL_CHUNKS_RE = re.compile(r"\[modal\]\s+PARALLEL_CHUNKS\s+(\d+)")
GDRIVE_DL_RE = re.compile(r"\[gdrive\]\s+Downloading\s+.*?:\s*(\d+)%")
MODAL_COST_JSON_RE = re.compile(r"\[modal\]\s+COST_JSON\s+(\{.*\})")
MODAL_URL_RE = re.compile(r"https://(?:www\.)?modal\.com/\S+")
ANY_URL_RE = re.compile(r"https?://\S+")


def _find_rclone() -> Optional[str]:
    for cand in (
        shutil.which("rclone"),
        "/opt/homebrew/bin/rclone",
        "/usr/local/bin/rclone",
        str(Path.home() / ".local/bin/rclone"),
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _detect_gdrive_desktop_dir() -> Optional[Path]:
    """Detect macOS Google Drive for Desktop 'My Drive' mount if installed."""
    cloud = Path.home() / "Library" / "CloudStorage"
    if cloud.is_dir():
        for entry in sorted(cloud.iterdir()):
            if entry.is_dir() and entry.name.startswith("GoogleDrive-"):
                my_drive = entry / "My Drive"
                if my_drive.is_dir():
                    return my_drive / "Studio Backdrop"
    legacy = Path.home() / "Google Drive" / "My Drive"
    if legacy.is_dir():
        return legacy / "Studio Backdrop"
    return None


def _detect_rclone_gdrive_remote() -> Optional[str]:
    """Return the first rclone Google Drive remote name (e.g. 'studio-backdrop-gdrive:')."""
    rclone_bin = _find_rclone()
    if not rclone_bin:
        return None
    try:
        res = subprocess.run(
            [rclone_bin, "listremotes", "--long"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return None
        preferred = None
        first_drive = None
        for line in res.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].lower() == "drive":
                remote = parts[0]
                if "studio-backdrop" in remote.lower() or remote.lower() == "gdrive:":
                    preferred = remote
                if first_drive is None:
                    first_drive = remote
        return preferred or first_drive
    except Exception:
        return None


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
    source_type: str = "local"  # "local" | "gdrive" | "upload"
    gdrive_output_url: Optional[str] = None
    gdrive_uploaded: bool = False
    status: str = "queued"  # queued | running | done | error | cancelled
    phase: str = "Queued"
    percent: float = 0.0
    render_fps: float = 0.0
    eta_sec: Optional[int] = None
    gpu_name: Optional[str] = None
    gpu_seconds: float = 0.0
    cost_usd: Optional[float] = None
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
    upload_to_gdrive: bool = False
    gdrive_folder: str = "Studio Backdrop"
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
            total_gpu_seconds = round(sum(it.gpu_seconds for it in self.items), 2)
            cost_values = [it.cost_usd for it in self.items if it.cost_usd is not None]
            total_cost_usd = (
                round(sum(cost_values), 5)
                if cost_values
                else (0.0 if self.backend == "local" else None)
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
                "total_gpu_seconds": total_gpu_seconds,
                "total_cost_usd": total_cost_usd,
                "items": [
                    {
                        "input_path": it.input_path,
                        "input_name": it.input_name,
                        "output_path": it.output_path,
                        "source_type": it.source_type,
                        "gdrive_output_url": it.gdrive_output_url,
                        "gdrive_uploaded": it.gdrive_uploaded,
                        "status": it.status,
                        "phase": it.phase,
                        "percent": round(it.percent, 1),
                        "render_fps": it.render_fps,
                        "eta_sec": it.eta_sec,
                        "gpu_name": it.gpu_name,
                        "gpu_seconds": round(it.gpu_seconds, 2),
                        "cost_usd": round(it.cost_usd, 5) if it.cost_usd is not None else None,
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
        GDRIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.allowed_paths: set[Path] = set()
        self.jobs: dict[str, RenderJob] = {}
        self.job_order: list[str] = []
        self.preset_thumbs: dict[str, bytes] = {}
        # Cached local encoder probe (avoid spawning ffmpeg on every /api/status poll)
        self._encoder_probed = False
        self._ffmpeg_ok = False
        self._encoder_name: Optional[str] = None
        # Cache resolved Google Drive links: share_url -> DriveFileInfo
        self.gdrive_info_cache: dict[str, DriveFileInfo] = {}
        # LRU matte cache: (video_key, ts_key, speed) -> (frame_u8, fgr, pha, w, h, ts_sec)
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
        self.billing_lock = threading.Lock()
        self._billing_cache: Optional[dict[str, Any]] = None
        self._billing_cache_ts: float = 0.0
        self.gdrive_setup_lock = threading.Lock()
        self.gdrive_setup_state: dict[str, Any] = {
            "status": "idle",
            "message": "",
            "auth_url": None,
        }
        self._gdrive_proc: Optional[subprocess.Popen[str]] = None

        # Pre-allow all bundled background images
        for p in load_presets():
            self.allow_path(p.path)

        # Prune stale cached drag-and-drop uploads & previews older than 48 hours
        self._prune_old_cache(max_age_sec=48 * 3600)

    def _prune_old_cache(self, max_age_sec: int = 48 * 3600) -> None:
        cutoff = time.time() - max_age_sec
        for folder in (UPLOADS_DIR, PREVIEWS_DIR):
            try:
                for entry in folder.iterdir():
                    if entry.is_file() and entry.stat().st_mtime < cutoff:
                        entry.unlink(missing_ok=True)
            except Exception:
                pass

    def get_local_encoder_info(self) -> tuple[bool, Optional[str]]:
        if not self._encoder_probed:
            with self.lock:
                if not self._encoder_probed:
                    try:
                        ffmpeg_bin = find_ffmpeg()
                        enc = choose_video_encoder(ffmpeg_bin, prefer_hw=True)
                        self._ffmpeg_ok = ffmpeg_bin is not None
                        self._encoder_name = enc[1] if len(enc) >= 2 else None
                    except Exception:
                        self._ffmpeg_ok = False
                        self._encoder_name = None
                    self._encoder_probed = True
        return self._ffmpeg_ok, self._encoder_name

    def get_active_job(self) -> Optional[RenderJob]:
        with self.lock:
            for jid in reversed(self.job_order):
                job = self.jobs.get(jid)
                if job and job.status in ("queued", "running"):
                    return job
        return None

    def list_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self.lock:
            recent_ids = list(reversed(self.job_order))[:limit]
            jobs = [self.jobs[jid] for jid in recent_ids if jid in self.jobs]
        return [j.to_dict() for j in jobs]

    def get_gdrive_setup_state(self) -> dict[str, Any]:
        with self.gdrive_setup_lock:
            snap = dict(self.gdrive_setup_state)
        desktop_dir = _detect_gdrive_desktop_dir()
        rclone_remote = _detect_rclone_gdrive_remote()
        snap["rclone_available"] = _find_rclone() is not None
        snap["rclone_remote"] = rclone_remote
        snap["gdrive_desktop_dir"] = str(desktop_dir) if desktop_dir else None
        snap["gdrive_upload_ready"] = (desktop_dir is not None) or (rclone_remote is not None)
        return snap

    def cancel_gdrive_setup(self) -> bool:
        with self.gdrive_setup_lock:
            proc = self._gdrive_proc
            self.gdrive_setup_state["status"] = "cancelled"
            self.gdrive_setup_state["message"] = "Google Drive sign-in cancelled."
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

    def start_rclone_gdrive_auth(self) -> dict[str, Any]:
        rclone_bin = _find_rclone()
        if not rclone_bin:
            raise RuntimeError(
                "rclone is not installed yet. Install Google Drive for Desktop, OR run "
                "`brew install rclone` once in Terminal to enable direct cloud upload."
            )
        with self.gdrive_setup_lock:
            if self._gdrive_proc is not None and self._gdrive_proc.poll() is None:
                return self.get_gdrive_setup_state()
            self.gdrive_setup_state = {
                "status": "running",
                "message": "Opening Google Drive sign-in in your browser...",
                "auth_url": None,
            }

        cmd = [rclone_bin, "config", "create", "studio-backdrop-gdrive", "drive"]

        def _worker() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
                with self.gdrive_setup_lock:
                    self._gdrive_proc = proc
                assert proc.stdout is not None
                last_line = ""
                try:
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        last_line = line
                        m = ANY_URL_RE.search(line)
                        with self.gdrive_setup_lock:
                            if m and ("127.0.0.1" in m.group(0) or "accounts.google.com" in m.group(0)):
                                self.gdrive_setup_state["auth_url"] = m.group(0).rstrip(".,)")
                                self.gdrive_setup_state["message"] = (
                                    "Approve Google Drive access in your browser..."
                                )
                finally:
                    proc.stdout.close()
                rc = proc.wait()
                with self.gdrive_setup_lock:
                    self._gdrive_proc = None
                    if self.gdrive_setup_state["status"] == "cancelled":
                        return
                    if rc == 0 and _detect_rclone_gdrive_remote():
                        self.gdrive_setup_state["status"] = "connected"
                        self.gdrive_setup_state["message"] = "Google Drive upload connected!"
                    else:
                        self.gdrive_setup_state["status"] = "error"
                        self.gdrive_setup_state["message"] = last_line or f"rclone exited with code {rc}."
            except Exception as exc:
                with self.gdrive_setup_lock:
                    self._gdrive_proc = None
                    self.gdrive_setup_state["status"] = "error"
                    self.gdrive_setup_state["message"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_gdrive_setup_state()

    def import_gdrive_video(self, raw_url: str) -> dict[str, Any]:
        """Resolve a link-shared Google Drive video and probe metadata over HTTPS Range."""
        dinfo = resolve_gdrive_link(raw_url)
        clean_name = sanitize_drive_filename(dinfo.filename, dinfo.file_id)
        with self.lock:
            self.gdrive_info_cache[dinfo.share_url] = dinfo

        # Check if already downloaded into local gdrive cache
        cached_local = GDRIVE_CACHE_DIR / f"{dinfo.file_id[:12]}_{clean_name}"
        if cached_local.is_file() and cached_local.stat().st_size > 1024:
            self.allow_path(cached_local)
            meta = _video_meta_dict(cached_local)
            meta["path"] = dinfo.share_url
            meta["local_cache_path"] = str(cached_local)
            meta["source_type"] = "gdrive"
            meta["name"] = clean_name
            return meta

        # Fast remote probe via HTTP Range (~1s, downloads only ~50KB-2MB!)
        try:
            vinfo = probe_video(dinfo.download_url)
            return {
                "path": dinfo.share_url,
                "name": clean_name,
                "source_type": "gdrive",
                "width": vinfo.width,
                "height": vinfo.height,
                "fps": round(vinfo.fps, 2),
                "duration": round(vinfo.duration, 2),
                "frame_count_est": vinfo.frame_count_est,
                "has_audio": vinfo.has_audio,
                "audio_codec": vinfo.audio_codec,
                "video_codec": vinfo.video_codec,
                "size_mb": round(dinfo.content_length / 1e6, 1) if dinfo.content_length else 0.0,
            }
        except Exception:
            # Fallback for non-faststart containers: download once to cache and probe locally
            downloaded, _ = download_gdrive_file(dinfo.share_url, cached_local, quiet=True)
            self.allow_path(downloaded)
            meta = _video_meta_dict(downloaded)
            meta["path"] = dinfo.share_url
            meta["local_cache_path"] = str(downloaded)
            meta["source_type"] = "gdrive"
            meta["name"] = clean_name
            return meta

    def _get_gdrive_stream_or_local(self, share_url: str) -> tuple[str | Path, DriveFileInfo]:
        with self.lock:
            dinfo = self.gdrive_info_cache.get(share_url)
        if dinfo is None:
            dinfo = resolve_gdrive_link(share_url)
            with self.lock:
                self.gdrive_info_cache[share_url] = dinfo
        clean_name = sanitize_drive_filename(dinfo.filename, dinfo.file_id)
        cached_local = GDRIVE_CACHE_DIR / f"{dinfo.file_id[:12]}_{clean_name}"
        if cached_local.is_file() and cached_local.stat().st_size > 1024:
            return cached_local, dinfo
        return dinfo.download_url, dinfo

    def get_modal_setup_state(self) -> dict[str, Any]:
        with self.modal_setup_lock:
            snap = dict(self.modal_setup_state)
        snap["modal_configured"] = _is_modal_configured() and _find_uv() is not None
        snap["uv_available"] = _find_uv() is not None
        return snap

    def _current_month_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def _load_billing_ledger(self) -> dict[str, Any]:
        month = self._current_month_key()
        default = {
            "monthly_credit_limit_usd": DEFAULT_MODAL_MONTHLY_CREDITS_USD,
            "month": month,
            "local_tracked_spend_usd": 0.0,
            "local_tracked_gpu_seconds": 0.0,
            "local_tracked_renders": 0,
        }
        if not BILLING_STATE_FILE.is_file():
            return default
        try:
            data = json.loads(BILLING_STATE_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return default
            limit = float(data.get("monthly_credit_limit_usd", DEFAULT_MODAL_MONTHLY_CREDITS_USD))
            if data.get("month") != month:
                return {
                    "monthly_credit_limit_usd": max(0.0, limit),
                    "month": month,
                    "local_tracked_spend_usd": 0.0,
                    "local_tracked_gpu_seconds": 0.0,
                    "local_tracked_renders": 0,
                }
            return {
                "monthly_credit_limit_usd": max(0.0, limit),
                "month": month,
                "local_tracked_spend_usd": max(0.0, float(data.get("local_tracked_spend_usd", 0.0))),
                "local_tracked_gpu_seconds": max(0.0, float(data.get("local_tracked_gpu_seconds", 0.0))),
                "local_tracked_renders": max(0, int(data.get("local_tracked_renders", 0))),
            }
        except Exception:
            return default

    def _save_billing_ledger(self, ledger: dict[str, Any]) -> None:
        try:
            BILLING_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = BILLING_STATE_FILE.with_name("billing_state.json.tmp")
            tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            tmp.replace(BILLING_STATE_FILE)
        except Exception:
            pass

    def record_modal_spend(self, cost_usd: float, gpu_seconds: float) -> None:
        with self.billing_lock:
            ledger = self._load_billing_ledger()
            ledger["local_tracked_spend_usd"] = round(
                ledger["local_tracked_spend_usd"] + max(0.0, float(cost_usd)), 5
            )
            ledger["local_tracked_gpu_seconds"] = round(
                ledger["local_tracked_gpu_seconds"] + max(0.0, float(gpu_seconds)), 2
            )
            ledger["local_tracked_renders"] = int(ledger["local_tracked_renders"]) + 1
            self._save_billing_ledger(ledger)
            self._billing_cache = None
            self._billing_cache_ts = 0.0

    def set_monthly_credit_limit(self, limit_usd: float) -> dict[str, Any]:
        val = float(limit_usd)
        if val < 0 or val > 1_000_000:
            raise ValueError("Monthly credit allowance must be between $0 and $1,000,000.")
        with self.billing_lock:
            ledger = self._load_billing_ledger()
            ledger["monthly_credit_limit_usd"] = round(val, 2)
            self._save_billing_ledger(ledger)
            self._billing_cache = None
            self._billing_cache_ts = 0.0
        return self.get_modal_billing(force_refresh=False)

    def get_modal_billing(self, force_refresh: bool = False) -> dict[str, Any]:
        uv_bin = _find_uv()
        configured = _is_modal_configured() and uv_bin is not None
        with self.billing_lock:
            ledger = self._load_billing_ledger()
            if (
                not force_refresh
                and self._billing_cache is not None
                and (time.monotonic() - self._billing_cache_ts) < 60.0
            ):
                return dict(self._billing_cache)

        raw: dict[str, Any] = {
            "available": False,
            "cycle": ledger["month"],
            "workspace": None,
            "metered_cost_usd": None,
            "billed_cost_usd": None,
            "credits_applied_usd": None,
            "adjustments": [],
            "billing_url": "https://modal.com/settings",
            "error": None if configured else "Modal is not connected yet.",
        }

        if configured and uv_bin:
            try:
                res = subprocess.run(
                    [
                        uv_bin,
                        "run",
                        "--python",
                        "3.12",
                        str(REPO_ROOT / "backdrop.py"),
                        "--billing-summary",
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=25,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    # Parse last JSON line in case uv printed any status line before it
                    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
                    if lines:
                        parsed = json.loads(lines[-1])
                        if isinstance(parsed, dict):
                            raw.update(parsed)
                elif res.stderr.strip():
                    raw["error"] = res.stderr.strip().splitlines()[-1]
            except Exception as exc:
                raw["error"] = str(exc)

        limit_usd = float(ledger["monthly_credit_limit_usd"])
        local_spend = float(ledger["local_tracked_spend_usd"])
        metered = raw.get("metered_cost_usd")
        if metered is not None:
            effective_spend = float(metered)
            spend_source = "modal_api"
        elif configured:
            effective_spend = local_spend
            spend_source = "local_estimate"
        else:
            effective_spend = 0.0
            spend_source = "none"

        credits_remaining = round(max(0.0, limit_usd - effective_spend), 4)
        result = {
            "configured": configured,
            "available": bool(raw.get("available")),
            "spend_source": spend_source,
            "cycle": ledger["month"],
            "workspace": raw.get("workspace"),
            "metered_cost_usd": round(float(metered), 4) if metered is not None else None,
            "billed_cost_usd": (
                round(float(raw["billed_cost_usd"]), 4)
                if raw.get("billed_cost_usd") is not None
                else None
            ),
            "credits_applied_usd": (
                round(float(raw["credits_applied_usd"]), 4)
                if raw.get("credits_applied_usd") is not None
                else None
            ),
            "adjustments": raw.get("adjustments") or [],
            "local_tracked_spend_usd": round(local_spend, 4),
            "local_tracked_renders": ledger["local_tracked_renders"],
            "effective_month_spend_usd": round(effective_spend, 4),
            "monthly_credit_limit_usd": round(limit_usd, 2),
            "credits_remaining_usd": credits_remaining,
            "rate_per_sec_usd": round(MODAL_L4_RATE_PER_SEC_USD, 8),
            "rate_per_min_usd": MODAL_L4_RATE_PER_MIN_USD,
            "billing_url": raw.get("billing_url") or "https://modal.com/settings",
            "error": raw.get("error"),
        }
        with self.billing_lock:
            self._billing_cache = dict(result)
            self._billing_cache_ts = time.monotonic()
        return result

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
            [uvx_bin, "--python", "3.12", "--from", "modal==1.7.1", "--with", "cbor2<6", "modal", "token", "new"]
            if uvx_bin
            else [uv_bin, "tool", "run", "--python", "3.12", "--from", "modal==1.7.1", "--with", "cbor2<6", "modal", "token", "new"]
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
                try:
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
                finally:
                    proc.stdout.close()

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
        for root in (UPLOADS_DIR.resolve(), PREVIEWS_DIR.resolve(), GDRIVE_CACHE_DIR.resolve()):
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
        video_spec: str | Path,
        background: str,
        timestamp_pct: float = 20.0,
        speed: str = "balanced",
        bg_blur: Optional[float] = None,
        bg_brightness: Optional[float] = None,
        bg_zoom: Optional[float] = None,
        edge_tightness: float = 0.0,
    ) -> dict[str, Any]:
        resolved_bg = resolve_background(background)
        self.allow_path(resolved_bg.path)

        video_str = str(video_spec)
        is_drive = is_gdrive_url(video_str)
        if is_drive:
            fid = extract_gdrive_file_id(video_str)
            cache_id = f"gdrive:{fid}"
        else:
            video_path = Path(video_str).expanduser().resolve()
            self.allow_path(video_path)
            cache_id = str(video_path)

        pct = max(0.0, min(98.0, float(timestamp_pct)))
        pct_bucket = int(round(pct))
        matte_speed = "balanced" if speed == "quality" else speed
        cache_key = (cache_id, pct_bucket, matte_speed)

        # Check in-memory matte cache FIRST (before calling probe_video or touching Drive/FFmpeg!)
        # so switching between any of the 9 backgrounds or dragging sliders takes ~150ms.
        with self.preview_lock:
            cached = self.matte_cache.get(cache_key)
            if cached is not None:
                self.matte_cache.move_to_end(cache_key)
                target_frame, fgr, pha, w, h, cached_ts, cached_dur, cached_before_path = cached
            else:
                if is_drive:
                    stream_source, dinfo = self._get_gdrive_stream_or_local(video_str)
                    try:
                        info = probe_video(stream_source)
                    except Exception:
                        dinfo = resolve_gdrive_link(video_str)
                        with self.lock:
                            self.gdrive_info_cache[video_str] = dinfo
                        stream_source = dinfo.download_url
                        info = probe_video(stream_source)
                else:
                    stream_source = Path(video_str).expanduser().resolve()
                    info = probe_video(stream_source)

                ts_sec = (
                    min(max(info.duration * (pct / 100.0), 0.1), max(info.duration - 0.2, 0.0))
                    if info.duration > 0
                    else 0.0
                )
                try:
                    frames = extract_sample_frames(stream_source, info, timestamp_sec=ts_sec, count=4)
                except Exception:
                    if is_drive:
                        clean_name = sanitize_drive_filename(dinfo.filename, dinfo.file_id)
                        cached_local = GDRIVE_CACHE_DIR / f"{dinfo.file_id[:12]}_{clean_name}"
                        downloaded, _ = download_gdrive_file(video_str, cached_local, quiet=True)
                        self.allow_path(downloaded)
                        info = probe_video(downloaded)
                        frames = extract_sample_frames(downloaded, info, timestamp_sec=ts_sec, count=4)
                    else:
                        raise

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
                w, h, cached_ts, cached_dur = info.width, info.height, ts_sec, info.duration

                # Save BEFORE frame once per cached matte so switching presets doesn't re-encode it
                out_w = min(1280, w)
                out_h = max(2, int(round(out_w * (h / float(w)))))
                before_token = uuid.uuid4().hex[:10]
                cached_before_path = PREVIEWS_DIR / f"before_{before_token}.jpg"
                Image.fromarray(target_frame, mode="RGB").resize(
                    (out_w, out_h), Image.Resampling.LANCZOS
                ).save(cached_before_path, format="JPEG", quality=88)

                self.matte_cache[cache_key] = (
                    target_frame,
                    fgr,
                    pha,
                    w,
                    h,
                    cached_ts,
                    cached_dur,
                    cached_before_path,
                )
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

        out_w = min(1280, w)
        out_h = max(2, int(round(out_w * (h / float(w)))))
        # Re-create before image if cache cleanup ever evicted it
        before_path = cached_before_path
        if not before_path.is_file():
            Image.fromarray(target_frame, mode="RGB").resize(
                (out_w, out_h), Image.Resampling.LANCZOS
            ).save(before_path, format="JPEG", quality=88)

        token = uuid.uuid4().hex[:10]
        after_path = PREVIEWS_DIR / f"after_{token}.jpg"
        comp_pil.resize((out_w, out_h), Image.Resampling.LANCZOS).save(
            after_path, format="JPEG", quality=88
        )

        # Keep preview dir tidy (never delete active cached before_path)
        old_files = sorted(PREVIEWS_DIR.glob("after_*.jpg"), key=lambda p: p.stat().st_mtime)
        for stale in old_files[:-25]:
            stale.unlink(missing_ok=True)
        old_befores = sorted(PREVIEWS_DIR.glob("before_*.jpg"), key=lambda p: p.stat().st_mtime)
        for stale in old_befores[:-10]:
            if stale != before_path:
                stale.unlink(missing_ok=True)

        return {
            "before_url": f"/api/media?path={urllib.parse.quote(str(before_path))}",
            "after_url": f"/api/media?path={urllib.parse.quote(str(after_path))}",
            "width": w,
            "height": h,
            "timestamp_sec": round(cached_ts, 2),
            "duration": round(cached_dur, 2),
            "background": resolved_bg.label,
            "effective_blur": round(eff_blur, 2),
            "effective_brightness": round(eff_bright, 2),
            "effective_zoom": round(eff_zoom, 2),
        }

    def start_job(self, payload: dict[str, Any]) -> RenderJob:
        active = self.get_active_job()
        if active is not None:
            raise ActiveJobConflictError(
                "A render job is already running. Wait for it to finish or cancel it first.",
                active_job_id=active.id,
            )

        raw_videos = payload.get("videos") or []
        if not raw_videos:
            raise ValueError("Add at least one video first.")

        backend = str(payload.get("backend") or "modal").lower()
        if backend not in ("modal", "local"):
            raise ValueError("Backend must be 'modal' or 'local'.")

        background = str(payload.get("background") or get_default_preset_id())
        resolved_bg = resolve_background(background)
        if not resolved_bg.is_video and resolved_bg.path.suffix.lower() in HEIC_EXTENSIONS:
            converted = ensure_readable_image_path(resolved_bg.path)
            self.allow_path(converted)
            background = str(converted)
        else:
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
        output_mode = str(payload.get("output_mode") or "default").lower()
        output_dir = str(payload.get("output_dir") or "").strip() or None
        upload_to_gdrive = bool(payload.get("upload_to_gdrive", False))
        gdrive_folder = str(payload.get("gdrive_folder") or "Studio Backdrop").strip() or "Studio Backdrop"

        if output_mode == "gdrive_desktop":
            desktop_dir = _detect_gdrive_desktop_dir()
            if desktop_dir is None:
                raise RuntimeError(
                    "Google Drive for Desktop folder was not found on this Mac. "
                    "Choose 'Google Drive Cloud (rclone)' or a custom folder."
                )
            output_dir = str(desktop_dir)
        elif output_mode == "gdrive_rclone":
            if not _detect_rclone_gdrive_remote():
                raise RuntimeError("Connect Google Drive Upload first (click 'Upload to Drive').")
            upload_to_gdrive = True

        def _unique_output_path(dest_dir: Path, stem: str, label: str, used: set[Path]) -> Path:
            candidate = (dest_dir / f"{stem}_{label}.mp4").resolve()
            n = 2
            while candidate in used:
                candidate = (dest_dir / f"{stem}_{label}_{n}.mp4").resolve()
                n += 1
            used.add(candidate)
            return candidate

        used_outputs: set[Path] = set()
        items: list[JobItemState] = []
        for entry in raw_videos:
            vp_str = str(entry).strip()
            if is_gdrive_url(vp_str):
                with self.lock:
                    dinfo = self.gdrive_info_cache.get(vp_str)
                if dinfo is None:
                    dinfo = resolve_gdrive_link(vp_str)
                    with self.lock:
                        self.gdrive_info_cache[vp_str] = dinfo
                clean_name = sanitize_drive_filename(dinfo.filename, dinfo.file_id)
                stem = Path(clean_name).stem
                dest_dir = (
                    Path(output_dir).expanduser().resolve()
                    if output_dir
                    else (Path.home() / "Downloads").resolve()
                )
                out_p = _unique_output_path(dest_dir, stem, resolved_bg.label, used_outputs)
                self.allow_path(out_p)
                items.append(
                    JobItemState(
                        input_path=dinfo.share_url,
                        input_name=clean_name,
                        output_path=str(out_p),
                        source_type="gdrive",
                    )
                )
            else:
                vp = Path(vp_str).expanduser().resolve()
                if not vp.is_file():
                    raise FileNotFoundError(f"Video not found: {vp}")
                self.allow_path(vp)
                is_uploaded_tmp = False
                try:
                    vp.relative_to(UPLOADS_DIR.resolve())
                    is_uploaded_tmp = True
                except ValueError:
                    pass
                display_name = (
                    re.sub(r"^[0-9a-f]{6}_", "", vp.name) if is_uploaded_tmp else vp.name
                )
                clean_stem = Path(display_name).stem or vp.stem
                if output_dir:
                    dest_dir = Path(output_dir).expanduser().resolve()
                elif is_uploaded_tmp:
                    # Drag-and-drop browser uploads live inside ~/.cache/.../uploads;
                    # save their finished MP4 into ~/Downloads where the user can find it!
                    dest_dir = (Path.home() / "Downloads").resolve()
                else:
                    dest_dir = vp.parent.resolve()
                out_p = _unique_output_path(dest_dir, clean_stem, resolved_bg.label, used_outputs)
                self.allow_path(out_p)
                items.append(
                    JobItemState(
                        input_path=str(vp),
                        input_name=display_name,
                        output_path=str(out_p),
                        source_type="upload" if is_uploaded_tmp else "local",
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
            upload_to_gdrive=upload_to_gdrive,
            gdrive_folder=gdrive_folder,
            items=items,
            status="running",
            phase="Starting render...",
        )
        with self.lock:
            self.jobs[job.id] = job
            self.job_order.append(job.id)
            if len(self.job_order) > 25:
                stale_id = self.job_order.pop(0)
                if stale_id in self.jobs and self.jobs[stale_id].status not in ("queued", "running"):
                    del self.jobs[stale_id]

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
                    "--python",
                    "3.12",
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
                local_input = item.input_path
                if item.source_type == "gdrive":
                    fid = extract_gdrive_file_id(item.input_path)
                    cached_local = GDRIVE_CACHE_DIR / f"{fid[:12]}_{item.input_name}"
                    if not (cached_local.is_file() and cached_local.stat().st_size > 1024):
                        with job._lock:
                            item.phase = "Downloading video from Google Drive..."
                            job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"
                        job.add_log(f"[gdrive] Downloading {item.input_name} for local render...")

                        def _dl_cb(done_b: int, tot_b: int) -> None:
                            if tot_b > 0:
                                dl_pct = min(15.0, (done_b / tot_b) * 15.0)
                                with job._lock:
                                    item.percent = dl_pct
                                    item.phase = (
                                        f"Downloading from Drive {int(done_b * 100 / tot_b)}% "
                                        f"({done_b / 1e6:.0f}/{tot_b / 1e6:.0f} MB)"
                                    )
                                    job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"

                        try:
                            downloaded, _ = download_gdrive_file(
                                item.input_path, cached_local, progress_cb=_dl_cb, quiet=True
                            )
                            self.allow_path(downloaded)
                            local_input = str(downloaded)
                        except Exception as exc:
                            errors += 1
                            with job._lock:
                                item.status = "error"
                                item.phase = "Drive download failed"
                                item.error = str(exc)
                            job.add_log(f"ERROR: {exc}")
                            continue
                    else:
                        local_input = str(cached_local)
                        job.add_log(f"[gdrive] Using cached local copy: {cached_local.name}")

                cmd = [
                    sys.executable,
                    "-m",
                    "studio_backdrop.cli",
                    "render",
                    local_input,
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
                chunk_count = 1
                chunk_pcts: dict[str, float] = {}
                chunk_fps: dict[str, float] = {}
                chunk_etas: dict[str, int] = {}
                try:
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if not line:
                            continue
                        job.add_log(line)

                        # Parse live progress phases & Modal GPU cost telemetry
                        cm = MODAL_COST_JSON_RE.search(line)
                        if cm:
                            try:
                                cdata = json.loads(cm.group(1))
                                gpu_s = float(cdata.get("gpu_seconds") or 0.0)
                                est_usd = float(cdata.get("estimated_usd") or 0.0)
                                gpu_label = str(cdata.get("gpu") or "GPU")
                                with job._lock:
                                    item.gpu_name = gpu_label
                                    item.gpu_seconds = round(gpu_s, 2)
                                    item.cost_usd = round(est_usd, 5)
                                self.record_modal_spend(est_usd, gpu_s)
                            except Exception:
                                pass
                            continue

                        pm = PARALLEL_CHUNKS_RE.search(line)
                        if pm:
                            chunk_count = max(1, int(pm.group(1)))
                            with job._lock:
                                item.percent = max(item.percent, 15.0)
                                item.phase = f"Spinning up {chunk_count} parallel Modal GPUs..."
                                job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"
                            continue

                        m = PROGRESS_RE.search(line)
                        with job._lock:
                            if m:
                                seg_key = m.group(1) or "main"
                                pct = float(m.group(2))
                                fps_val = float(m.group(5))
                                eta_val = int(m.group(6)) if m.group(6) else None
                                if chunk_count > 1:
                                    chunk_pcts[seg_key] = pct
                                    chunk_fps[seg_key] = fps_val
                                    if eta_val is not None:
                                        chunk_etas[seg_key] = eta_val
                                    agg_pct = min(92.0, sum(chunk_pcts.values()) / max(chunk_count, len(chunk_pcts)))
                                    agg_fps = sum(chunk_fps.values())
                                    agg_eta = max(chunk_etas.values()) if chunk_etas else None
                                    item.percent = max(item.percent, agg_pct)
                                    item.render_fps = round(agg_fps, 1)
                                    item.eta_sec = agg_eta
                                    eta_txt = f" • ETA {agg_eta}s" if agg_eta is not None else ""
                                    item.phase = (
                                        f"Rendering {agg_pct:.1f}% ({agg_fps:.1f} fps across "
                                        f"{len(chunk_pcts)}/{chunk_count} GPUs{eta_txt})"
                                    )
                                else:
                                    item.percent = pct
                                    item.render_fps = fps_val
                                    item.eta_sec = eta_val
                                    eta_txt = f" • ETA {eta_val}s" if eta_val is not None else ""
                                    item.phase = f"Rendering {pct:.1f}% ({fps_val:.1f} fps{eta_txt})"
                            elif "[modal] Stitching" in line:
                                item.percent = max(item.percent, 92.0)
                                item.phase = "Stitching parallel GPU chunks + copying original audio..."
                            elif "[modal] Split " in line:
                                item.percent = max(item.percent, 12.0)
                                item.phase = "Splitting video for parallel GPUs..."
                            elif "[modal] Allocated GPU worker:" in line:
                                allocated = line.split(":", 1)[1].strip()
                                item.gpu_name = allocated
                                item.percent = max(item.percent, 15.0)
                                item.phase = (
                                    f"Running on {chunk_count} parallel GPUs ({allocated})..."
                                    if chunk_count > 1
                                    else f"Running on {allocated}..."
                                )
                            elif "waiting to be scheduled" in line.lower():
                                item.phase = "Waiting for Modal GPU capacity (trying fallback GPUs)..."
                            elif "[modal] Pulling video directly from Google Drive" in line:
                                item.percent = max(item.percent, 8.0)
                                item.phase = "Modal cloud pulling video from Google Drive..."
                            elif GDRIVE_DL_RE.search(line):
                                gm = GDRIVE_DL_RE.search(line)
                                if gm:
                                    item.percent = max(item.percent, 8.0 + int(gm.group(1)) * 0.1)
                                    item.phase = f"Cloud pulling from Google Drive ({gm.group(1)}%)..."
                            elif "[modal] Uploading" in line:
                                item.percent = max(item.percent, 5.0)
                                item.phase = "Uploading video to Modal..."
                            elif "[modal] Rendering on" in line:
                                item.percent = max(item.percent, 12.0)
                                item.phase = "Acquiring Modal GPU (L4 / T4 / A10)..."
                            elif "[modal] Downloading" in line:
                                item.percent = max(item.percent, 94.0)
                                item.phase = "Downloading finished MP4..."
                            elif "Building image" in line or "Creating image" in line:
                                item.phase = "Building turbo CUDA + NVENC GPU image (first run only)..."
                            job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"
                            job.overall_percent = (
                                sum(it.percent for it in job.items) / max(total, 1)
                            )
                finally:
                    proc.stdout.close()

                rc = proc.wait()
                with job._lock:
                    job._proc = None
                    if job.cancelled:
                        item.status = "cancelled"
                        item.phase = "Cancelled"
                    elif rc == 0 and Path(item.output_path).is_file():
                        self.allow_path(Path(item.output_path))
                        if job.backend == "local" and item.cost_usd is None:
                            item.cost_usd = 0.0
                        item.percent = 96.0 if job.upload_to_gdrive else 100.0
                        item.eta_sec = 0
                        if job.upload_to_gdrive:
                            item.phase = "Uploading finished MP4 to Google Drive..."
                            job.phase = f"[{idx + 1}/{total}] {item.input_name}: {item.phase}"
                        else:
                            item.status = "done"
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

                # Optional post-render direct upload to Google Drive via rclone (cancellable)
                if rc == 0 and not job.cancelled and job.upload_to_gdrive and Path(item.output_path).is_file():
                    rclone_bin = _find_rclone()
                    remote = _detect_rclone_gdrive_remote()
                    if rclone_bin and remote:
                        out_file = Path(item.output_path)
                        remote_target = f"{remote}{job.gdrive_folder.strip('/')}/{out_file.name}"
                        job.add_log(f"[gdrive] Uploading {out_file.name} -> {remote_target} ...")
                        up_proc = subprocess.Popen(
                            [rclone_bin, "copyto", str(out_file), remote_target],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            start_new_session=True,
                        )
                        with job._lock:
                            job._proc = up_proc
                        up_out, _ = up_proc.communicate()
                        with job._lock:
                            job._proc = None
                        if job.cancelled:
                            with job._lock:
                                item.status = "cancelled"
                                item.phase = "Cancelled during Drive upload"
                        elif up_proc.returncode == 0:
                            lnk = subprocess.run(
                                [rclone_bin, "link", remote_target],
                                capture_output=True,
                                text=True,
                                check=False,
                            )
                            drive_link = lnk.stdout.strip() if lnk.returncode == 0 else None
                            with job._lock:
                                item.gdrive_uploaded = True
                                item.gdrive_output_url = drive_link
                                item.status = "done"
                                item.percent = 100.0
                                item.phase = "Uploaded to Google Drive"
                                job.overall_percent = (
                                    sum(it.percent for it in job.items) / max(total, 1)
                                )
                            job.add_log(f"[gdrive] Uploaded -> {drive_link or remote_target}")
                        else:
                            err_msg = (up_out or "rclone upload failed").strip()
                            job.add_log(f"[gdrive] Upload warning: {err_msg}")
                            with job._lock:
                                item.status = "done"
                                item.percent = 100.0
                                item.phase = "Rendered locally (Drive upload failed)"
                                item.error = f"Drive upload failed: {err_msg}"
                                job.overall_percent = (
                                    sum(it.percent for it in job.items) / max(total, 1)
                                )
                    else:
                        with job._lock:
                            item.status = "done"
                            item.percent = 100.0
                            item.phase = "Complete (Drive remote not configured)"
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
            self.close_connection = True
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            cache_control: str = "no-cache",
        ) -> None:
            self.close_connection = True
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache_control)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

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
                ffmpeg_ok, encoder = state.get_local_encoder_info()
                uv_bin = _find_uv()
                modal_ok = _is_modal_configured() and uv_bin is not None
                desktop_drive = _detect_gdrive_desktop_dir()
                rclone_remote = _detect_rclone_gdrive_remote()
                presets = load_presets()
                active_job = state.get_active_job()
                self._send_json(
                    {
                        "version": __version__,
                        "platform": platform.system(),
                        "machine": platform.machine(),
                        "is_macos": platform.system() == "Darwin",
                        "ffmpeg_ok": ffmpeg_ok,
                        "encoder": encoder,
                        "uv_available": uv_bin is not None,
                        "modal_configured": modal_ok,
                        "default_backend": "modal" if modal_ok else "local",
                        "default_preset": get_default_preset_id(),
                        "active_job_id": active_job.id if active_job else None,
                        "gdrive_desktop_dir": str(desktop_drive) if desktop_drive else None,
                        "rclone_available": _find_rclone() is not None,
                        "rclone_remote": rclone_remote,
                        "gdrive_upload_ready": (desktop_drive is not None) or (rclone_remote is not None),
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

            if path == "/api/modal/billing":
                refresh = (qs.get("refresh") or ["0"])[0] == "1"
                self._send_json(state.get_modal_billing(force_refresh=refresh))
                return

            if path == "/api/gdrive/setup":
                self._send_json(state.get_gdrive_setup_state())
                return

            if path == "/api/jobs":
                active_job = state.get_active_job()
                self._send_json(
                    {
                        "active_job_id": active_job.id if active_job else None,
                        "jobs": state.list_jobs(limit=10),
                    }
                )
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
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Connection", "close")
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
                    warnings = []
                    for p in chosen:
                        if p.suffix.lower() not in VIDEO_EXTENSIONS:
                            warnings.append(f"Skipped unsupported file: {p.name}")
                            continue
                        try:
                            state.allow_path(p)
                            videos.append(_video_meta_dict(p))
                        except Exception as exc:
                            warnings.append(f"Could not read {p.name}: {exc}")
                    self._send_json({"videos": videos, "warnings": warnings})
                    return

                if path == "/api/pick-folder":
                    script = (
                        'set folderPath to choose folder with prompt "Select a folder of videos"\n'
                        'return POSIX path of folderPath'
                    )
                    chosen = _run_osascript_picker(script)
                    videos = []
                    warnings = []
                    selected_folder = str(chosen[0]) if chosen else None
                    if chosen:
                        for p in discover_videos([chosen[0]], recursive=False):
                            try:
                                state.allow_path(p)
                                videos.append(_video_meta_dict(p))
                            except Exception as exc:
                                warnings.append(f"Could not read {p.name}: {exc}")
                    self._send_json(
                        {
                            "videos": videos,
                            "selected_folder": selected_folder,
                            "warnings": warnings,
                        }
                    )
                    return

                if path == "/api/pick-output-folder":
                    script = (
                        'set folderPath to choose folder with prompt "Choose folder to save rendered videos"\n'
                        'return POSIX path of folderPath'
                    )
                    chosen = _run_osascript_picker(script)
                    self._send_json({"folder": str(chosen[0]) if chosen else None})
                    return

                if path == "/api/import-gdrive":
                    body = self._read_json()
                    url = str(body.get("url") or "").strip()
                    if not url:
                        self._send_json({"error": "Paste a Google Drive video link first."}, status=400)
                        return
                    meta = state.import_gdrive_video(url)
                    self._send_json({"video": meta})
                    return

                if path == "/api/gdrive/connect":
                    res = state.start_rclone_gdrive_auth()
                    self._send_json(res)
                    return

                if path == "/api/gdrive/cancel":
                    state.cancel_gdrive_setup()
                    self._send_json(state.get_gdrive_setup_state())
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
                    display_name = p.name
                    ext = p.suffix.lower()
                    if ext not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
                        self._send_json({"error": f"Unsupported background file type: {ext}"}, status=400)
                        return
                    if ext in HEIC_EXTENSIONS:
                        p = ensure_readable_image_path(p)
                    state.allow_path(p)
                    self._send_json(
                        {
                            "background": {
                                "path": str(p),
                                "name": display_name,
                                "is_video": ext in VIDEO_EXTENSIONS,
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
                    expected = int(self.headers.get("Content-Length") or 0)
                    if expected <= 0:
                        self._send_json({"error": "Empty upload body"}, status=400)
                        return
                    remaining = expected
                    try:
                        with dest.open("wb") as out:
                            while remaining > 0:
                                chunk = self.rfile.read(min(512 * 1024, remaining))
                                if not chunk:
                                    break
                                out.write(chunk)
                                remaining -= len(chunk)
                    except Exception:
                        dest.unlink(missing_ok=True)
                        raise
                    if remaining > 0:
                        dest.unlink(missing_ok=True)
                        self._send_json({"error": "Upload interrupted before finishing."}, status=400)
                        return

                    if path == "/api/upload-video":
                        ext = dest.suffix.lower()
                        if ext not in VIDEO_EXTENSIONS:
                            dest.unlink(missing_ok=True)
                            exts_list = ", ".join(sorted(VIDEO_EXTENSIONS))
                            self._send_json(
                                {
                                    "error": f"Unsupported video format '{ext or '(none)'}'. Supported: {exts_list}."
                                },
                                status=400,
                            )
                            return
                        try:
                            meta = _video_meta_dict(dest)
                        except Exception as exc:
                            dest.unlink(missing_ok=True)
                            self._send_json(
                                {"error": f"Could not read '{raw_name}' as a video: {exc}"},
                                status=400,
                            )
                            return
                        state.allow_path(dest)
                        meta["name"] = Path(raw_name).name
                        meta["source_type"] = "upload"
                        self._send_json({"videos": [meta]})
                    else:
                        ext = dest.suffix.lower()
                        if ext not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
                            dest.unlink(missing_ok=True)
                            self._send_json({"error": f"Unsupported background file type: {ext}"}, status=400)
                            return
                        served_path = dest
                        if ext in HEIC_EXTENSIONS:
                            try:
                                served_path = ensure_readable_image_path(dest)
                            except Exception as exc:
                                dest.unlink(missing_ok=True)
                                self._send_json({"error": str(exc)}, status=400)
                                return
                        state.allow_path(served_path)
                        self._send_json(
                            {
                                "background": {
                                    "path": str(served_path),
                                    "name": Path(raw_name).name,
                                    "is_video": ext in VIDEO_EXTENSIONS,
                                    "preview_url": f"/api/media?path={urllib.parse.quote(str(served_path))}",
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
                    raw_v = str(body.get("video_path") or "").strip()
                    if not raw_v:
                        self._send_json({"error": "Missing video_path"}, status=400)
                        return
                    if not is_gdrive_url(raw_v):
                        vp = Path(raw_v).expanduser().resolve()
                        if not vp.is_file():
                            self._send_json({"error": f"Video not found: {vp}"}, status=404)
                            return
                        video_spec: str | Path = vp
                    else:
                        video_spec = raw_v
                    res = state.generate_split_preview(
                        video_spec=video_spec,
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

                if path == "/api/modal/billing/config":
                    body = self._read_json()
                    limit = body.get("monthly_credit_limit_usd")
                    if limit is None:
                        self._send_json({"error": "Missing monthly_credit_limit_usd"}, status=400)
                        return
                    res = state.set_monthly_credit_limit(float(limit))
                    self._send_json(res)
                    return

                if path == "/api/jobs":
                    body = self._read_json()
                    try:
                        job = state.start_job(body)
                    except ActiveJobConflictError as conflict:
                        self._send_json(
                            {"error": str(conflict), "active_job_id": conflict.active_job_id},
                            status=409,
                        )
                        return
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

                if path == "/api/open-folder":
                    body = self._read_json()
                    target = Path(body.get("path") or "").expanduser().resolve()
                    folder = target if target.is_dir() else target.parent
                    if not folder.is_dir() or not (state.is_allowed(target) or state.is_allowed(folder)):
                        self._send_json({"error": "Folder not accessible"}, status=403)
                        return
                    if platform.system() == "Darwin":
                        subprocess.Popen(["open", str(folder)])
                    elif platform.system() == "Linux":
                        subprocess.Popen(["xdg-open", str(folder)])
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
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    def _trigger_shutdown() -> None:
        # Cancel any active render/auth child process groups cleanly, then exit immediately
        with state.lock:
            job_ids = list(state.jobs.keys())
        for jid in job_ids:
            state.cancel_job(jid)
        state.cancel_modal_setup()
        state.cancel_gdrive_setup()
        PID_FILE.unlink(missing_ok=True)
        SERVER_INFO_FILE.unlink(missing_ok=True)
        os._exit(0)

    server = ThreadingHTTPServer((args.host, port), make_handler(state, shutdown_fn=_trigger_shutdown))
    server.daemon_threads = True
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    info_tmp = SERVER_INFO_FILE.with_name("server.json.tmp")
    info_tmp.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "host": args.host,
                "port": actual_port,
                "url": url,
                "version": __version__,
            }
        ),
        encoding="utf-8",
    )
    info_tmp.replace(SERVER_INFO_FILE)

    print(f"Studio Backdrop UI v{__version__} running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Studio Backdrop UI.", flush=True)
    finally:
        PID_FILE.unlink(missing_ok=True)
        SERVER_INFO_FILE.unlink(missing_ok=True)
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
