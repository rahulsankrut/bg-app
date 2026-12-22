"""Command-line interface for Studio Backdrop."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

from . import BACKGROUNDS_DIR, PLUGIN_ROOT, __version__
from .ffmpeg_utils import choose_video_encoder, find_ffmpeg, find_ffprobe
from .models import MODEL_SPECS, ensure_model, find_existing_model
from .pipeline import RenderOptions, generate_preview, render_batch
from .presets import load_presets


def _cmd_doctor(args: argparse.Namespace) -> int:
    import onnxruntime as ort

    ffmpeg_bin = None
    ffmpeg_err = None
    try:
        ffmpeg_bin = find_ffmpeg()
    except Exception as exc:
        ffmpeg_err = str(exc)

    ffprobe_bin = find_ffprobe()
    encoder = choose_video_encoder(ffmpeg_bin, prefer_hw=True) if ffmpeg_bin else []

    if args.download_model:
        ensure_model("mobilenetv3", quiet=args.json)

    models_status = {}
    for name, spec in MODEL_SPECS.items():
        p = find_existing_model(name)
        models_status[name] = {
            "cached": p is not None,
            "path": str(p) if p else None,
            "filename": spec.filename,
        }

    presets = load_presets()
    report = {
        "version": __version__,
        "plugin_root": str(PLUGIN_ROOT),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "release": platform.release(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "onnxruntime": {
            "version": ort.__version__,
            "providers": ort.get_available_providers(),
        },
        "ffmpeg": {
            "ok": ffmpeg_bin is not None,
            "path": ffmpeg_bin,
            "ffprobe": ffprobe_bin,
            "recommended_encoder": encoder[1] if len(encoder) >= 2 else None,
            "error": ffmpeg_err,
        },
        "models": models_status,
        "presets_count": len(presets),
        "presets_dir": str(BACKGROUNDS_DIR),
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Studio Backdrop v{__version__}")
        print(f"  Platform:    {report['platform']['system']} {report['platform']['machine']} (Python {report['platform']['python']}, {report['platform']['cpu_count']} CPUs)")
        print(f"  ONNXRuntime: {report['onnxruntime']['version']} ({', '.join(report['onnxruntime']['providers'])})")
        print(f"  FFmpeg:      {ffmpeg_bin or f'MISSING ({ffmpeg_err})'}")
        print(f"  Encoder:     {report['ffmpeg']['recommended_encoder'] or 'unavailable'}")
        print(f"  Presets:     {len(presets)} bundled in {BACKGROUNDS_DIR}")
        for name, info in models_status.items():
            state = f"ready ({info['path']})" if info["cached"] else "auto-downloads on first run"
            print(f"  Model {name:11s}: {state}")

    return 0 if ffmpeg_bin is not None else 1


def _cmd_presets(args: argparse.Namespace) -> int:
    presets = load_presets()
    payload = [
        {
            "id": p.id,
            "title": p.title,
            "lighting": p.lighting,
            "default_blur": p.default_blur,
            "source": p.source,
            "description": p.description,
            "path": str(p.path),
        }
        for p in presets
    ]
    if args.json:
        print(json.dumps({"presets": payload}, indent=2))
    else:
        print("Bundled Real-DSLR Studio & Office Presets:\n")
        for p in presets:
            print(f"  - {p.id:25s}  {p.title} ({p.lighting}, auto-bokeh={p.default_blur})")
            print(f"    {p.description}")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    src = Path(args.input).expanduser()
    if args.output:
        out = Path(args.output).expanduser()
    else:
        stem = src.stem if src.is_file() else "batch_sample"
        tag = "all_presets" if args.all_presets else Path(args.bg).stem
        out_dir = (src.parent if src.is_file() else src) / "previews"
        out = out_dir / f"{stem}_preview_{tag}.jpg"

    opts = RenderOptions(
        background=args.bg,
        speed=args.speed,
        matte_max_side=args.matte_max_side,
        bg_blur=args.bg_blur,
        bg_brightness=args.bg_brightness,
        bg_zoom=args.bg_zoom,
        edge_tightness=args.edge_tightness,
        white_despill=not args.no_white_despill,
        threads=args.threads,
        quiet=args.quiet or args.json,
    )
    result = generate_preview(
        input_path=src,
        output_path=out,
        background=args.bg,
        all_presets=args.all_presets,
        timestamp_sec=args.timestamp,
        options=opts,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Saved preview -> {result['output_path']}")
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    opts = RenderOptions(
        background=args.bg,
        speed=args.speed,
        matte_max_side=args.matte_max_side,
        bg_blur=args.bg_blur,
        bg_brightness=args.bg_brightness,
        bg_zoom=args.bg_zoom,
        edge_tightness=args.edge_tightness,
        white_despill=not args.no_white_despill,
        crf=args.crf,
        prefer_hw_encode=not args.no_hw_encode,
        threads=args.threads,
        skip_existing=not args.overwrite,
        suffix=args.suffix,
        force_fps=args.force_fps,
        quiet=args.quiet,
    )
    summary = render_batch(
        inputs=[Path(p) for p in args.inputs],
        output_dir=Path(args.output) if args.output else None,
        options=opts,
        recursive=args.recursive,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"\nBatch complete: {summary['rendered']} rendered, "
            f"{summary['skipped']} skipped, {summary['errors']} errors "
            f"in {summary['total_elapsed_sec']}s -> {summary['output_dir']}"
        )
    return 0 if summary["errors"] == 0 else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="studio-backdrop",
        description=(
            "Batch-replace white-wall video backgrounds with minimalist studio presets "
            "while keeping the speaker and original audio untouched."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check platform, ONNX Runtime, FFmpeg, and models.")
    p_doc.add_argument(
        "--download-model",
        action="store_true",
        help="Pre-download the default RVM MobileNetV3 model (~14 MB).",
    )
    p_doc.add_argument("--json", action="store_true", help="Output JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    # presets
    p_pre = sub.add_parser("presets", help="List bundled minimalist studio presets.")
    p_pre.add_argument("--json", action="store_true", help="Output JSON.")
    p_pre.set_defaults(func=_cmd_presets)

    # Shared visual styling flags
    def add_style_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--bg",
            default="executive-walnut-office",
            help="Bundled real-photo preset ID or path to a custom image/video background.",
        )
        p.add_argument(
            "--speed",
            choices=["fast", "balanced", "quality"],
            default="balanced",
            help="Matting speed/quality tradeoff (default: balanced; recommended for white walls).",
        )
        p.add_argument(
            "--matte-max-side",
            type=int,
            default=1920,
            help=(
                "Max long-side resolution for the ONNX matting pass while keeping output at full "
                "native resolution (default: 1920 = 1080p matte composited onto native 4K; 0 = full native matte)."
            ),
        )
        p.add_argument(
            "--bg-blur",
            type=float,
            default=None,
            help="Override DSLR optical bokeh radius (1080p-scaled; omit for each preset's calibrated default, 0 = crisp).",
        )
        p.add_argument(
            "--bg-brightness",
            type=float,
            default=None,
            help="Override background exposure multiplier (e.g. 0.9 slightly dimmer, 1.1 brighter).",
        )
        p.add_argument(
            "--bg-zoom",
            type=float,
            default=None,
            help="Override background center zoom factor (>= 1.0).",
        )
        p.add_argument(
            "--edge-tightness",
            type=float,
            default=0.0,
            help="Fine-tune cutout edge tightness from -1.0 (softer hair) to +1.0 (tighter).",
        )
        p.add_argument(
            "--no-white-despill",
            action="store_true",
            help="Disable extra white-wall edge halo suppression.",
        )
        p.add_argument(
            "--threads",
            type=int,
            default=None,
            help="CPU thread count for ONNX Runtime (default: auto).",
        )
        p.add_argument("--quiet", action="store_true", help="Suppress stderr progress updates.")
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout.")

    # preview
    p_prev = sub.add_parser(
        "preview",
        help="Render a fast single-frame Before/After preview or 6-preset contact sheet.",
    )
    p_prev.add_argument("input", help="Path to a video file or folder of videos.")
    p_prev.add_argument("-o", "--output", help="Output preview JPEG/PNG path.")
    p_prev.add_argument(
        "--all-presets",
        action="store_true",
        help="Render a labeled 3x3 contact sheet across all 9 bundled real-photo presets.",
    )
    p_prev.add_argument(
        "--timestamp",
        type=float,
        default=None,
        help="Timestamp in seconds to sample (default: 20%% into video).",
    )
    add_style_flags(p_prev)
    p_prev.set_defaults(func=_cmd_preview)

    # render
    p_ren = sub.add_parser(
        "render",
        help="Batch-render one or more videos or entire folders with lossless audio copy.",
    )
    p_ren.add_argument(
        "inputs",
        nargs="+",
        help="One or more video files or folders of videos to process.",
    )
    p_ren.add_argument(
        "-o", "--output",
        help="Output directory (or single output .mp4 path for single-file input). Defaults to <input>/processed/.",
    )
    p_ren.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Scan input folders recursively.",
    )
    p_ren.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-render outputs that already exist (default skips existing files for resumable batches).",
    )
    p_ren.add_argument(
        "--suffix",
        default=None,
        help="Filename suffix before .mp4 (default: _<preset-id>). Pass '' for identical names in output dir.",
    )
    p_ren.add_argument(
        "--crf",
        type=int,
        default=19,
        help="Video quality CRF (lower = higher quality, default: 19).",
    )
    p_ren.add_argument(
        "--no-hw-encode",
        action="store_true",
        help="Force software libx264 instead of hardware encoding.",
    )
    p_ren.add_argument(
        "--force-fps",
        default=None,
        help="Lock output framerate string (used internally for parallel segment stitching).",
    )
    add_style_flags(p_ren)
    p_ren.set_defaults(func=_cmd_render)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
