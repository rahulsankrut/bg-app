---
name: studio-backdrop
description: Replace plain white-wall video backgrounds with bundled minimalist studio presets (single file or headless batch folder) while preserving the speaker's pixels and original audio byte-for-byte. Runs locally on Intel macOS, Apple Silicon, Linux, and Windows.
---

# Studio Backdrop — White-Wall Video Background Replacement

Use this skill whenever the user wants to replace a plain/white-wall background in one or more talking-head videos, preview bundled minimalist studio presets on their footage, or batch-process an entire folder of videos locally without affecting the speaker or their voice.

## Locating the Runner

Every command runs through the plugin's self-contained `run.sh` launcher, which manages an isolated Python 3.12 environment via `uv` (pinned to prebuilt `onnxruntime` wheels that work on Intel macOS `x86_64`, Apple Silicon, Linux, and Windows, with a bundled `imageio-ffmpeg` fallback if system `ffmpeg` is absent).

Resolve `RUN_SH` relative to this skill file (`../../run.sh`, i.e., `<plugin_root>/run.sh`). For example, when installed globally:

```bash
RUN_SH="${HOME}/.gemini/config/plugins/studio-backdrop/run.sh"
```

If this skill is loaded from a workspace folder instead of `~/.gemini/config/plugins/`, use the `run.sh` located two directories above this `SKILL.md`.

## Core Workflow

### 1. Preflight & Preset Discovery (when setting up or asked what's available)

Check environment readiness (platform, ONNX Runtime, FFmpeg, encoder, cached models):

```bash
"${RUN_SH}" doctor --json
```

List the 6 bundled minimalist studio presets:

```bash
"${RUN_SH}" presets --json
```

Bundled preset IDs:
- `warm-minimalist-office` (default) — Bright warm plaster studio wall with blurred oak shelf & soft greenery
- `nordic-wood-slats` — Scandinavian light-oak acoustic wood slats over matte felt
- `soft-architectural-loft` — Airy sunlit limewash wall with soft linen window light
- `cozy-bookshelf-bokeh` — Recessed neutral oak shelving + warm lamp glow in creamy bokeh
- `studio-warm-gradient` — Clean matte warm greige photography studio seamless backdrop
- `studio-cool-slate` — Executive matte cool slate blue-grey seamless backdrop

Users can also pass any custom image (`.jpg`, `.png`, `.webp`) or looping video (`.mp4`, `.mov`) path to `--bg`.

### 2. Fast Preset Preview (Recommended before long batches when preset isn't chosen yet)

Before rendering a large batch folder when the user hasn't picked a preset yet, generate a **2×3 labeled contact sheet across all 6 bundled presets** (~2–4 seconds — runs matting only once):

```bash
"${RUN_SH}" preview "/path/to/video_or_folder" --all-presets --json
```

Or generate a single side-by-side **Before | After** check for a chosen preset:

```bash
"${RUN_SH}" preview "/path/to/video.mp4" --bg warm-minimalist-office --json
```

Inspect the generated preview image with `read_file` to verify clean hair/shoulder edges and natural lighting balance, and show the user the preview file path so they can confirm or pick a preset.

### 3. Batch / Headless Rendering (Core Capability)

Render an entire folder of videos (or a single file, or multiple paths) automatically:

```bash
"${RUN_SH}" render "/path/to/raw_videos_folder" \
  --bg warm-minimalist-office \
  --output "/path/to/output_folder" \
  --json
```

Key flags for headless batch runs:
- **Inputs**: Accepts one or more files or folders. If `--output` is omitted, outputs are written to `<input>/processed/` alongside a `batch_report.json`.
- **Resumable by default**: Already-rendered outputs are automatically skipped so interrupted batches resume cleanly. Pass `--overwrite` to re-render existing files.
- **Recursive folders**: Pass `--recursive` to preserve subfolder hierarchy inside `--output`.
- **Custom naming**: Outputs default to `<stem>_<preset>.mp4`. Pass `--suffix ""` to keep identical filenames inside `--output`.
- **Intel Mac CPU speed tuning**:
  - `--speed balanced` (default): `rvm_mobilenetv3_fp32.onnx` at 512px internal matting — **strongly recommended for plain white walls** (virtually identical edges to `resnet50` at 4–6× higher speed).
  - `--speed fast`: `rvm_mobilenetv3_fp32.onnx` at 384px internal matting — ~1.5–1.8× faster for long multi-video batches.
  - `--speed quality`: `rvm_resnet50_fp32.onnx` (auto-downloads 102 MB) — only needed for cluttered non-white backgrounds; noticeably slower on Intel CPU.
  - `--matte-max-side 1920` (default): For 4K (`3840×2160`) footage, runs the ONNX matte at 1080p and composites onto **100% full native 4K camera pixels** (~5× faster and ~5× less RAM with virtually identical edges). Pass `--matte-max-side 0` only to force full-4K ONNX.
  - `--threads <N>`: Limit CPU threads if the user wants to keep their laptop cool/quiet during background batches (e.g., `--threads 4`).
- **Look fine-tuning** (if the user wants tweaks after previewing):
  - `--bg-blur <0..25>`: Add extra soft depth-of-field bokeh to the backdrop (presets already have natural camera bokeh, so `0` is default).
  - `--bg-brightness <0.7..1.3>`: Match backdrop brightness to the speaker's room lighting (e.g. `1.08` for very bright rooms, `0.92` for moodier rooms).
  - `--bg-zoom <1.0..1.4>`: Punch in subtly on the backdrop.
  - `--edge-tightness <-1.0..1.0>`: Positive values tighten the cutout slightly; negative values soften wispy hair edges.

## Running & Monitoring Long Batch Jobs

For large folders or 4K videos on an Intel Mac:
1. Run `"${RUN_SH}" render ... --json` with `WaitMsBeforeAsync: 5000` and `NotificationTimeoutSeconds: 300` so it executes cleanly in the background without polling in a tight loop.
2. **Exact live progress**: Even with `--json`, live `%` / FPS / ETA updates stream to `stderr` AND are written every 2 seconds to `<output_dir>/.studio_backdrop_progress.json` (`frames_done`, `frames_total_est`, `percent`, `render_fps`, `eta_sec`, `video_encoder`). Read that file whenever checking progress!
3. If `doctor` reports `recommended_encoder: libx264` on macOS (e.g. because `imageio-ffmpeg` doesn't bundle VideoToolbox), tell the user that installing Homebrew `ffmpeg` (`brew install ffmpeg`) unlocks near-0%-CPU `h264_videotoolbox` hardware encoding on Intel QuickSync and Apple Silicon.

## Guarantees to Preserve

- **Speaker pixels untouched**: Solid foreground regions (`pha >= 0.98`) composite 100% original camera pixels; only the background and 1–3px semi-transparent edge fringe use RVM's de-spilled foreground.
- **Voice untouched**: Audio is stream-copied losslessly via FFmpeg (`-c:a copy`) for all MP4-compatible codecs (`aac`, `mp3`, `alac`, `ac3`, `eac3`, `flac`), falling back to high-bitrate `aac 320k` only for container-incompatible raw codecs (e.g., uncompressed PCM inside `.mov`).
- **Atomic writes**: Every output is rendered to a hidden `.tmp.mp4` and renamed only after FFmpeg exits cleanly, preventing half-written corrupted files.
