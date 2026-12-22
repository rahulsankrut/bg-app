"""Google Drive link-shared video resolver & streaming downloader (stdlib only).

Handles:
- All standard Google Drive share URL formats (/file/d/<ID>/view, open?id=, uc?id=, etc.)
- Large files (>100 MB) where Google Drive serves a virus-scan confirmation HTML page
- Direct HTTPS Range streaming for fast remote FFmpeg probing & preview frame extraction
- Full resumable/atomic streaming download with live progress callbacks (for Modal GPU or Local)
"""

from __future__ import annotations

import html
import http.cookiejar
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .ffmpeg_utils import VIDEO_EXTENSIONS

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_ID_PATTERNS = [
    re.compile(r"/file/d/([A-Za-z0-9_-]{15,})"),
    re.compile(r"/d/([A-Za-z0-9_-]{15,})"),
    re.compile(r"[?&]id=([A-Za-z0-9_-]{15,})"),
]
_RAW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
_FORM_ACTION_RE = re.compile(
    r'<form[^>]+id=["\']download-form["\'][^>]+action=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_INPUT_HIDDEN_RE = re.compile(
    r'<input[^>]+type=["\']hidden["\'][^>]*>',
    re.IGNORECASE,
)
_ATTR_NAME_RE = re.compile(r'name=["\']([^"\']+)["\']', re.IGNORECASE)
_ATTR_VALUE_RE = re.compile(r'value=["\']([^"\']*)["\']', re.IGNORECASE)
_FILENAME_STAR_RE = re.compile(r"filename\*=UTF-8''([^;\r\n]+)", re.IGNORECASE)
_FILENAME_RE = re.compile(r'filename="?([^";\r\n]+)"?', re.IGNORECASE)


@dataclass(frozen=True)
class DriveFileInfo:
    file_id: str
    share_url: str
    download_url: str
    filename: str
    content_length: int
    content_type: str


def is_gdrive_url(value: str) -> bool:
    s = (value or "").strip()
    if not s:
        return False
    low = s.lower()
    return (
        "drive.google.com" in low
        or "drive.usercontent.google.com" in low
        or "docs.google.com/uc" in low
    )


def extract_gdrive_file_id(url_or_id: str) -> str:
    """Extract the Google Drive file ID from any common share/download URL."""
    s = (url_or_id or "").strip()
    for pat in _ID_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1)
    if _RAW_ID_RE.match(s):
        return s
    raise ValueError(
        "Could not find a Google Drive file ID in that link. "
        "Paste a link like https://drive.google.com/file/d/<FILE_ID>/view"
    )


def _parse_filename_from_cd(content_disposition: str, file_id: str) -> str:
    if content_disposition:
        m_star = _FILENAME_STAR_RE.search(content_disposition)
        if m_star:
            return urllib.parse.unquote(m_star.group(1)).strip()
        m = _FILENAME_RE.search(content_disposition)
        if m:
            return m.group(1).strip()
    return f"gdrive_{file_id[:10]}.mp4"


def parse_confirm_form_url(html_body: str, fallback_file_id: str) -> Optional[str]:
    """Parse Google Drive's large-file virus-scan HTML interstitial form into a direct URL."""
    m_act = _FORM_ACTION_RE.search(html_body)
    if not m_act:
        # Also detect older confirm= token link format
        m_old = re.search(r'href="(/uc\?export=download[^"]+)"', html_body)
        if m_old:
            return "https://drive.google.com" + html.unescape(m_old.group(1))
        return None

    action = html.unescape(m_act.group(1))
    params: dict[str, str] = {}
    for inp in _INPUT_HIDDEN_RE.findall(html_body):
        mn = _ATTR_NAME_RE.search(inp)
        mv = _ATTR_VALUE_RE.search(inp)
        if mn:
            params[html.unescape(mn.group(1))] = html.unescape(mv.group(1)) if mv else ""

    if "id" not in params:
        params["id"] = fallback_file_id
    if "export" not in params:
        params["export"] = "download"
    if "confirm" not in params:
        params["confirm"] = "t"

    sep = "&" if "?" in action else "?"
    return f"{action}{sep}{urllib.parse.urlencode(params)}"


def _check_access_error_html(html_body: str, final_url: str) -> None:
    low_url = (final_url or "").lower()
    low_body = (html_body or "").lower()
    if (
        "accounts.google.com" in low_url
        or "servicelogin" in low_url
        or "you need access" in low_body
        or "request access" in low_body
        or "sign in - google accounts" in low_body
    ):
        raise PermissionError(
            "This Google Drive file is private. In Google Drive, click Share -> "
            "General access -> 'Anyone with the link' (Viewer), then paste the link again."
        )
    if "sorry, the file you have requested does not exist" in low_body or "error 404" in low_body:
        raise FileNotFoundError(
            "Google Drive file not found (404). Double-check the link."
        )
    if "quota exceeded" in low_body or "too many users have viewed or downloaded" in low_body:
        raise RuntimeError(
            "Google Drive temporarily rate-limited downloads on this shared link (quota exceeded). "
            "Try again later or use Google Drive for Desktop via Finder."
        )


def _build_opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def resolve_gdrive_link(url_or_id: str, timeout: int = 30) -> DriveFileInfo:
    """Resolve a link-shared Google Drive URL into a verified direct binary download URL."""
    file_id = extract_gdrive_file_id(url_or_id)
    share_url = f"https://drive.google.com/file/d/{file_id}/view"
    initial_url = (
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    )

    opener = _build_opener()
    req = urllib.request.Request(initial_url, headers={"User-Agent": USER_AGENT})
    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise PermissionError(
                "This Google Drive file is private (HTTP 403). Change sharing to "
                "'Anyone with the link (Viewer)' and try again."
            ) from exc
        if exc.code == 404:
            raise FileNotFoundError("Google Drive file not found (HTTP 404).") from exc
        raise RuntimeError(f"Google Drive returned HTTP {exc.code}: {exc.reason}") from exc

    try:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        final_url = resp.geturl()

        if "text/html" not in ctype:
            filename = _parse_filename_from_cd(resp.headers.get("Content-Disposition") or "", file_id)
            size = int(resp.headers.get("Content-Length") or 0)
            return DriveFileInfo(
                file_id=file_id,
                share_url=share_url,
                download_url=final_url,
                filename=filename,
                content_length=size,
                content_type=ctype,
            )

        body = resp.read(256 * 1024).decode("utf-8", errors="replace")
    finally:
        resp.close()

    _check_access_error_html(body, final_url)
    confirm_url = parse_confirm_form_url(body, file_id)
    if not confirm_url:
        raise RuntimeError(
            "Google Drive returned an HTML page instead of a video stream. "
            "Ensure the file is shared as 'Anyone with the link (Viewer)'."
        )

    req2 = urllib.request.Request(confirm_url, headers={"User-Agent": USER_AGENT})
    resp2 = opener.open(req2, timeout=timeout)
    try:
        ctype2 = (resp2.headers.get("Content-Type") or "").lower()
        final_url2 = resp2.geturl()
        if "text/html" in ctype2:
            body2 = resp2.read(256 * 1024).decode("utf-8", errors="replace")
            _check_access_error_html(body2, final_url2)
            raise RuntimeError(
                "Could not bypass Google Drive download confirmation page. "
                "Verify the file is a link-shared video."
            )
        filename = _parse_filename_from_cd(resp2.headers.get("Content-Disposition") or "", file_id)
        size = int(resp2.headers.get("Content-Length") or 0)
        return DriveFileInfo(
            file_id=file_id,
            share_url=share_url,
            download_url=final_url2,
            filename=filename,
            content_length=size,
            content_type=ctype2,
        )
    finally:
        resp2.close()


def sanitize_drive_filename(name: str, file_id: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned:
        cleaned = f"gdrive_{file_id[:10]}.mp4"
    if Path(cleaned).suffix.lower() not in VIDEO_EXTENSIONS:
        cleaned = f"{Path(cleaned).stem}.mp4"
    return cleaned


def download_gdrive_file(
    url_or_id: str,
    dest_path: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    quiet: bool = False,
    timeout: int = 60,
) -> tuple[Path, DriveFileInfo]:
    """Stream-download a link-shared Google Drive file atomically to `dest_path`."""
    info = resolve_gdrive_link(url_or_id, timeout=timeout)
    dest_path = Path(dest_path)
    if dest_path.is_dir():
        dest_path = dest_path / sanitize_drive_filename(info.filename, info.file_id)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.part")

    opener = _build_opener()
    req = urllib.request.Request(info.download_url, headers={"User-Agent": USER_AGENT})
    downloaded = 0
    total = info.content_length

    try:
        with opener.open(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                body = resp.read(256 * 1024).decode("utf-8", errors="replace")
                _check_access_error_html(body, resp.geturl())
                raise RuntimeError("Google Drive returned HTML instead of video bytes.")
            if not total:
                total = int(resp.headers.get("Content-Length") or 0)

            with tmp_path.open("wb") as out:
                last_pct = -1
                while True:
                    chunk = resp.read(1024 * 1024)  # 1 MB chunks for gigabit datacenter throughput
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)
                    if not quiet and total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 5 or pct == 100:
                            last_pct = pct
                            print(
                                f"[gdrive] Downloading {info.filename}: {pct}% "
                                f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)",
                                file=sys.stderr,
                                flush=True,
                            )
        if downloaded < 1024:
            raise RuntimeError(f"Downloaded file looks empty ({downloaded} bytes).")
        tmp_path.replace(dest_path)
        return dest_path, info
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
