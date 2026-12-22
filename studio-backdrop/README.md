# Studio Backdrop — Portable Antigravity Plugin

Batch-replace plain white-wall backgrounds in talking-head videos with clean, minimalist studio presets — **without touching the speaker's face, movement, or original voice**.

Built specifically to run locally and cleanly on **macOS Intel (`x86_64`)** (as well as Apple Silicon, Linux, and Windows) with zero commercial video editors, zero cloud uploads, and zero PyTorch headaches.

---

## How It Protects Your Face & Voice

1. **Untouched Voice (`ffmpeg -c:a copy`)**: Copies your original audio stream byte-for-byte directly into the output `.mp4` — zero re-encoding, identical voice and sync.
2. **Untouched Speaker Pixels**: Uses **Robust Video Matting (RVM MobileNetV3 ONNX)** — a temporal recurrent matting model that eliminates frame-to-frame edge flicker. Inside your silhouette (`alpha >= 0.98`), the output keeps **100% original camera pixels**; only the thin 1–3px semi-transparent hair/shoulder boundary uses RVM's color-de-spilled foreground + white-wall halo cleanup.
3. **9 Bundled Real-DSLR Office, Study & Home-Studio Photographs (2560×1440 QHD)** — 100% genuine real-camera photography (zero AI-generated rooms; see [CREDITS.md](assets/backgrounds/CREDITS.md)), each automatically paired with resolution-scaled f/2.0 optical bokeh so 1080p and 4K footage look genuinely shot on location:
   - `executive-walnut-office` *(default)* — High-rise executive office with walnut bookshelf & natural window light
   - `sunlit-home-shelves` — Bright lived-in home-office wall shelving with real books & daylight
   - `modern-glass-office` — Sleek architectural glass-walled office with warm lounge lamp
   - `minimalist-plant-room` — Bright matte apartment wall with real indoor ficus tree & reading lamp
   - `cozy-modern-apartment` — Contemporary sunlit apartment living room with charcoal shelving
   - `modern-living-room` — High-ceiling sunlit home interior with warm oak staircase
   - `sunlit-bookcase` — Warm wooden bookcase with real books & afternoon diagonal sunbeam
   - `classic-warm-library` — Classic floor-to-ceiling study library with warm ambient light
   - `corner-office-view` — Sunlit corner executive office with panoramic city & mountain windows
   - *(Also supports any custom `.jpg`/`.png`/`.webp` image or looping `.mp4`/`.mov` background via `--bg /path/to/file`.)*

---

## Moving This Plugin to Your Personal Laptop (Intel Mac)

1. Open Terminal on your personal Mac and clone the repo:

   ```bash
   git clone https://github.com/rahulsankrut/bg-app.git
   cd bg-app/studio-backdrop
   ./install.sh
   ```

   *(Or copy the `studio-backdrop/` folder via AirDrop/USB and run `./install.sh`.)*

   **What `./install.sh` does automatically:**
   - Installs the plugin into `~/.gemini/config/plugins/studio-backdrop/`
   - Installs `uv` if it isn't already installed
   - Provisions an isolated Python 3.12 environment with official prebuilt macOS `x86_64` wheels (`onnxruntime<1.24`, `numpy`, `pillow`, plus `imageio-ffmpeg` which bundles a standalone `ffmpeg` binary if you don't have Homebrew `ffmpeg`)
   - Downloads the 14 MB `rvm_mobilenetv3_fp32.onnx` model into `~/.cache/studio-backdrop/models/` so future batch runs work completely offline

3. Open **Antigravity** on your personal laptop — **Studio Backdrop** loads automatically!

---

## Using It in Antigravity

Just talk to Antigravity naturally:

- *"Preview all 9 real-photo presets on `~/Movies/talk_01.mp4` so I can pick one."*
- *"Batch replace the white-wall background for all videos in `~/Movies/raw_takes/` using `executive-walnut-office`."*
- *"Re-render `~/Movies/raw_takes/` with `sunlit-home-shelves` and extra soft bokeh (`--bg-blur 6`)."*

---

## Direct Headless / Batch CLI Usage (Optional)

You can also run it directly from Terminal without opening Antigravity:

```bash
# Check setup & hardware encoder
~/.gemini/config/plugins/studio-backdrop/run.sh doctor

# List bundled presets
~/.gemini/config/plugins/studio-backdrop/run.sh presets

# Generate a 3x3 contact sheet of ALL 9 real-photo presets on 1 video (~3 seconds)
~/.gemini/config/plugins/studio-backdrop/run.sh preview ~/Movies/raw_takes/ --all-presets

# Batch-render an entire folder of videos automatically (outputs to ~/Movies/raw_takes/processed/)
~/.gemini/config/plugins/studio-backdrop/run.sh render ~/Movies/raw_takes/ --bg executive-walnut-office

# Fast Intel-CPU batch mode with custom output folder & recursive scan
~/.gemini/config/plugins/studio-backdrop/run.sh render ~/Movies/raw_takes/ \
  --bg sunlit-home-shelves \
  --speed fast \
  --recursive \
  --output ~/Movies/studio_exports/
```

### Performance Tips for Intel Macs
- **4K fast path (automatic, zero quality loss)**: For 4K (`3840×2160`) footage, Studio Backdrop automatically runs the ONNX matte at 1080p (`--matte-max-side 1920`) and composites via C-accelerated edge-only compositing onto your **full native 4K camera pixels** — ~5× faster and ~5× lower RAM than full-4K ONNX, with 98.8%+ bit-identical pixels.
- **Hardware encoding**: Automatically probes macOS **VideoToolbox (`h264_videotoolbox` / Intel QuickSync)** at 256×256 so encoding uses near-zero CPU, falling back to `libx264 -preset fast`. *(Tip: if `run.sh doctor` shows `libx264` because you're using the bundled `imageio-ffmpeg`, installing `brew install ffmpeg` unlocks macOS VideoToolbox hardware encoding.)*
- **Speed profiles**:
  - `--speed balanced` *(default)*: `mobilenetv3` at 512px internal matting — **recommended for white-wall recordings** (virtually identical edges to `resnet50` at 4–6× higher speed).
  - `--speed fast`: ~1.6× faster on Intel CPU (384px internal matting) — ideal for long batches.
  - `--speed quality`: Uses `rvm_resnet50_fp32.onnx` (auto-downloads 102 MB) — mainly useful for messy non-white rooms.
- **Live progress tracking**: Every render writes live frame count, `%`, FPS, and ETA to `<output_dir>/.studio_backdrop_progress.json` every 2 seconds (even when `--json` is enabled).
- **Resumable batches**: Every video writes atomically to a hidden `.tmp.mp4` before renaming. If your laptop sleeps or you stop a batch midway, simply re-run the exact same command — finished videos are skipped automatically (`--overwrite` to force re-render).
- **Zero-internet transfer option**: Want to transfer even the 14 MB ONNX model offline with no internet needed on the target Mac? Drop `rvm_mobilenetv3_fp32.onnx` inside `studio-backdrop/models/` before copying the folder.
