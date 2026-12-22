"""FFmpeg / FFprobe discovery, video probing, and audio-preserving muxing helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np

MP4_COPY_AUDIO_CODECS = frozenset({
    "aac",
    "mp3",
    "ac3",
    "eac3",
    "alac",
    "flac",
    "mp2",
})

VIDEO_EXTENSIONS = frozenset({
    ".mp4",
    ".mov",
    ".mkv",
    ".m4v",
    ".webm",
    ".avi",
})


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int          # Display width after auto-rotation, even-aligned for yuv420p
    height: int         # Display height after auto-rotation, even-aligned for yuv420p
    raw_width: int
    raw_height: int
    fps: float
    fps_str: str
    duration: float
    frame_count_est: int
    has_audio: bool
    audio_codec: Optional[str]
    video_codec: Optional[str]
    rotation: int


def find_ffmpeg() -> str:
    """Locate ffmpeg: env override -> system PATH -> Homebrew -> bundled imageio-ffmpeg."""
    env_bin = os.environ.get("STUDIO_BACKDROP_FFMPEG")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin

    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "Could not find ffmpeg on PATH or via imageio-ffmpeg. "
            "Install ffmpeg (e.g. `brew install ffmpeg`) or run `uv sync`."
        ) from exc


def find_ffprobe() -> Optional[str]:
    """Locate ffprobe if installed (optional; falls back to ffmpeg -i parsing)."""
    env_bin = os.environ.get("STUDIO_BACKDROP_FFPROBE")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    sys_bin = shutil.which("ffprobe")
    if sys_bin:
        return sys_bin

    # Check alongside custom ffmpeg binary
    ffmpeg_path = Path(find_ffmpeg())
    sibling = ffmpeg_path.with_name("ffprobe")
    if sibling.is_file():
        return str(sibling)
    return None


def _parse_fps(rate_str: str) -> tuple[float, str]:
    rate_str = (rate_str or "").strip()
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 30.0, "30"
    try:
        frac = Fraction(rate_str)
        fps = float(frac)
        if fps <= 0 or fps > 240:
            return 30.0, "30"
        return fps, rate_str
    except Exception:
        try:
            fps = float(rate_str)
            if fps <= 0 or fps > 240:
                return 30.0, "30"
            return fps, f"{fps:.6g}"
        except Exception:
            return 30.0, "30"


def _even(n: int) -> int:
    return max(2, (int(n) // 2) * 2)


def _extract_rotation_from_stream(vstream: dict) -> int:
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except Exception:
            pass
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except Exception:
                pass
    return 0


def _is_remote_url(value: str | Path) -> bool:
    s = str(value)
    return s.startswith("http://") or s.startswith("https://")


def probe_video(video_path: str | Path) -> VideoInfo:
    """Inspect video metadata via ffmpeg (supports local files and remote HTTPS streams)."""
    remote = _is_remote_url(video_path)
    target_str = str(video_path)
    target_path = Path(target_str) if not remote else Path("remote_video.mp4")

    if not remote and not target_path.is_file():
        raise FileNotFoundError(f"Video not found: {target_path}")

    try:
        return _probe_with_ffmpeg(find_ffmpeg(), target_str, target_path, remote=remote)
    except Exception:
        if not remote:
            ffprobe_bin = find_ffprobe()
            if ffprobe_bin:
                return _probe_with_ffprobe(ffprobe_bin, target_path)
        raise


def _probe_with_ffprobe(ffprobe_bin: str, video_path: Path) -> VideoInfo:
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not vstream:
        raise ValueError(f"No video stream found in {video_path}")

    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    raw_w = int(vstream["width"])
    raw_h = int(vstream["height"])
    rotation = _extract_rotation_from_stream(vstream)

    if rotation in (90, 270):
        disp_w, disp_h = raw_h, raw_w
    else:
        disp_w, disp_h = raw_w, raw_h

    # Prefer avg_frame_rate when sane, else r_frame_rate
    fps_candidate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30"
    if fps_candidate in {"0/0", "N/A"}:
        fps_candidate = vstream.get("r_frame_rate") or "30"
    fps, fps_str = _parse_fps(fps_candidate)

    duration = 0.0
    for src in (vstream.get("duration"), fmt.get("duration")):
        if src not in (None, "N/A"):
            try:
                duration = float(src)
                break
            except Exception:
                pass

    nb_frames = 0
    if vstream.get("nb_frames") not in (None, "N/A"):
        try:
            nb_frames = int(vstream["nb_frames"])
        except Exception:
            nb_frames = 0
    if nb_frames <= 0 and duration > 0:
        nb_frames = max(1, int(round(duration * fps)))

    return VideoInfo(
        path=video_path,
        width=_even(disp_w),
        height=_even(disp_h),
        raw_width=raw_w,
        raw_height=raw_h,
        fps=fps,
        fps_str=fps_str,
        duration=duration,
        frame_count_est=nb_frames,
        has_audio=astream is not None,
        audio_codec=astream.get("codec_name") if astream else None,
        video_codec=vstream.get("codec_name"),
        rotation=rotation,
    )


def _probe_with_ffmpeg(
    ffmpeg_bin: str,
    target_str: str,
    video_path: Path,
    remote: bool = False,
) -> VideoInfo:
    """Metadata probe via `ffmpeg -i` (works without ffprobe and on remote HTTPS streams)."""
    cmd = [ffmpeg_bin, "-hide_banner"]
    if remote:
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-rw_timeout", "15000000"]
    cmd += ["-i", target_str]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    stderr = res.stderr

    vid_match = re.search(
        r"Stream #\d+:\d+.*?Video:\s*([a-zA-Z0-9_]+).*?,\s*(\d{2,5})x(\d{2,5})",
        stderr,
    )
    if not vid_match:
        raise ValueError(f"Could not parse video stream from {video_path}")

    video_codec = vid_match.group(1)
    raw_w = int(vid_match.group(2))
    raw_h = int(vid_match.group(3))

    rot_match = re.search(r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees|rotate\s*:\s*(-?\d+)", stderr)
    rotation = 0
    if rot_match:
        rot_val = rot_match.group(1) or rot_match.group(2)
        rotation = int(round(float(rot_val))) % 360

    disp_w, disp_h = (raw_h, raw_w) if rotation in (90, 270) else (raw_w, raw_h)

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
    fps_raw = fps_match.group(1) if fps_match else "30"
    fps, fps_str = _parse_fps(fps_raw)

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    duration = 0.0
    if dur_match:
        duration = (
            int(dur_match.group(1)) * 3600
            + int(dur_match.group(2)) * 60
            + float(dur_match.group(3))
        )

    aud_match = re.search(r"Stream #\d+:\d+.*?Audio:\s*([a-zA-Z0-9_]+)", stderr)
    has_audio = aud_match is not None
    audio_codec = aud_match.group(1) if aud_match else None

    frame_count_est = max(1, int(round(duration * fps))) if duration > 0 else 0

    return VideoInfo(
        path=video_path,
        width=_even(disp_w),
        height=_even(disp_h),
        raw_width=raw_w,
        raw_height=raw_h,
        fps=fps,
        fps_str=fps_str,
        duration=duration,
        frame_count_est=frame_count_est,
        has_audio=has_audio,
        audio_codec=audio_codec,
        video_codec=video_codec,
        rotation=rotation,
    )


def can_use_cuda_decode(ffmpeg_bin: str, input_path: Path) -> bool:
    """Quick 1-frame probe to verify NVIDIA NVDEC hardware decoding works for `input_path`."""
    if os.environ.get("STUDIO_BACKDROP_CUDA") != "1":
        return False
    probe = subprocess.run(
        [
            ffmpeg_bin,
            "-v", "error",
            "-hwaccel", "cuda",
            "-i", str(input_path),
            "-map", "0:v:0",
            "-frames:v", "1",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        check=False,
        timeout=15,
    )
    return probe.returncode == 0


def choose_video_encoder(ffmpeg_bin: str, prefer_hw: bool = True, crf: int = 19) -> list[str]:
    """Choose best H.264 encoder (VideoToolbox on macOS, NVENC on CUDA Linux, else fast libx264)."""
    if prefer_hw and os.uname().sysname == "Darwin":
        # Probe at 256x256 (Intel QuickSync VideoToolbox rejects tiny 64x64 test frames!)
        probe_cmd = [
            ffmpeg_bin,
            "-v", "error",
            "-f", "lavfi",
            "-i", "color=c=black:s=256x256:d=0.05",
            "-frames:v", "1",
            "-c:v", "h264_videotoolbox",
            "-q:v", "68",
            "-allow_sw", "1",
            "-pix_fmt", "yuv420p",
            "-f", "null",
            "-",
        ]
        probe = subprocess.run(probe_cmd, capture_output=True, check=False)
        if probe.returncode == 0:
            # Map CRF (14..28) roughly onto VideoToolbox quality scale (80..52)
            vt_q = max(45, min(85, int(round(100 - crf * 1.65))))
            return [
                "-c:v", "h264_videotoolbox",
                "-q:v", str(vt_q),
                "-allow_sw", "1",
                "-pix_fmt", "yuv420p",
            ]

    if prefer_hw and os.environ.get("STUDIO_BACKDROP_CUDA") == "1":
        # Try fast high-quality NVENC VBR/CQ encoding first; fall back to simpler flags if older FFmpeg
        last_nvenc_err = ""
        for nvenc_args in (
            [
                "-c:v", "h264_nvenc",
                "-preset", "p4",
                "-rc", "vbr",
                "-cq", str(crf),
                "-b:v", "0",
                "-pix_fmt", "yuv420p",
            ],
            [
                "-c:v", "h264_nvenc",
                "-preset", "fast",
                "-cq", str(crf),
                "-pix_fmt", "yuv420p",
            ],
        ):
            nvenc_probe = subprocess.run(
                [
                    ffmpeg_bin, "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.05",
                    "-frames:v", "1",
                    *nvenc_args,
                    "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            if nvenc_probe.returncode == 0:
                return nvenc_args
            last_nvenc_err = (nvenc_probe.stderr or "").strip()
        if last_nvenc_err:
            import sys

            print(
                f"[studio-backdrop] Note: h264_nvenc unavailable ({last_nvenc_err.splitlines()[-1]}), "
                "using fast libx264",
                file=sys.stderr,
                flush=True,
            )

    # Software libx264 (`veryfast` on CUDA cloud fallback cuts 4K CPU bottleneck ~2x at same CRF)
    x264_preset = "veryfast" if os.environ.get("STUDIO_BACKDROP_CUDA") == "1" else "fast"
    x264_probe = subprocess.run(
        [
            ffmpeg_bin, "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.05",
            "-frames:v", "1",
            "-c:v", "libx264", "-preset", x264_preset, "-pix_fmt", "yuv420p",
            "-f", "null", "-",
        ],
        capture_output=True,
        check=False,
    )
    if x264_probe.returncode == 0:
        return [
            "-c:v", "libx264",
            "-preset", x264_preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
        ]

    # Last-resort fallback
    return ["-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p"]


def choose_audio_args(info: VideoInfo) -> tuple[list[str], str]:
    """Return FFmpeg audio muxing arguments and a human-readable mode description.

    Prioritizes lossless `-c:a copy` so the speaker's voice is byte-for-byte untouched.
    """
    if not info.has_audio:
        return ["-an"], "none"

    codec = (info.audio_codec or "").lower()
    if codec in MP4_COPY_AUDIO_CODECS:
        return ["-map", "1:a:0", "-c:a", "copy"], f"copy ({codec}, untouched)"

    # If source is e.g. PCM WAV inside .mov or Opus/Vorbis inside .webm,
    # encode at transparent high-bitrate AAC so .mp4 stays universally playable.
    return (
        ["-map", "1:a:0", "-c:a", "aac", "-b:a", "320k"],
        f"aac-320k (from {codec or 'unknown'} for mp4 compatibility)",
    )


def extract_sample_frames(
    video_path: str | Path,
    info: VideoInfo,
    timestamp_sec: float,
    count: int = 5,
) -> list[np.ndarray]:
    """Extract `count` consecutive RGB24 frames ending near `timestamp_sec`.

    Supports both local video files and remote HTTPS streams (via HTTP Range seeking).
    """
    ffmpeg_bin = find_ffmpeg()
    remote = _is_remote_url(video_path)
    pre_roll = max(0.0, timestamp_sec - (count / max(info.fps, 1.0)))

    def _build_cmd(seek_sec: float) -> list[str]:
        c = [ffmpeg_bin, "-v", "error"]
        if remote:
            c += ["-reconnect", "1", "-reconnect_streamed", "1", "-rw_timeout", "20000000"]
        c += [
            "-ss", f"{seek_sec:.3f}",
            "-i", str(video_path),
            "-vf", f"scale={info.width}:{info.height}:flags=lanczos",
            "-frames:v", str(count),
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1",
        ]
        return c

    res = subprocess.run(_build_cmd(pre_roll), capture_output=True, check=False, timeout=45)
    if res.returncode != 0 or not res.stdout:
        res = subprocess.run(_build_cmd(0.0), capture_output=True, check=False, timeout=45)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(
                f"Failed to extract preview frame from {video_path}: "
                f"{res.stderr.decode(errors='replace').strip()}"
            )

    frame_bytes = info.width * info.height * 3
    raw = res.stdout
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"Decoded 0 complete frames from {video_path}")

    frames: list[np.ndarray] = []
    for idx in range(n_frames):
        chunk = raw[idx * frame_bytes : (idx + 1) * frame_bytes]
        arr = np.frombuffer(chunk, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
        frames.append(arr)
    return frames
