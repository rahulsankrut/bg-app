# Studio Backdrop (`bg-app`)

Replace plain white-wall video backgrounds with **9 authentic real-DSLR office, study, and home-studio photographs** (with automatic DSLR lens bokeh — zero AI-generated rooms) while keeping the speaker's pixels and original voice (`ffmpeg -c:a copy`) completely untouched.

Runs via a **standalone local Web UI** (no Antigravity required), a **one-command Modal L4 Cloud GPU CLI**, or as an **Antigravity Plugin** on macOS (Intel `x86_64` & Apple Silicon), Linux, and Windows.

![Nine bundled real-DSLR backgrounds with their preset names](docs/background-presets.jpg)

---

## 1. Simple Standalone Web UI (No Antigravity Needed)

### Easiest Way on macOS (Dock & Spotlight App — Zero Terminal Window!)

Run once to install a native **`Studio Backdrop.app`** in `~/Applications`:

```bash
./install-mac-app.sh
```

After that, just press **`⌘ + Space` → type `Studio Backdrop`** (or drag `~/Applications/Studio Backdrop.app` onto your **Dock**). It starts silently in the background and opens straight in your browser; click **Quit** in the top-right corner when done.

*(Alternatively, run `./start-ui.sh` in Terminal or double-click `Launch Studio Backdrop.command` in Finder.)*

What you get in the browser (`http://127.0.0.1:8765`):
- **Instant video selection + Google Drive links**: Native macOS Finder file/folder picker (zero-copy even for multi-GB 4K videos), drag-and-drop upload, **or paste any link-shared Google Drive URL** (`drive.google.com/file/d/...`). Previews stream only ~3 MB over HTTP Range, and **Modal L4 GPU** pulls the full video directly from Google Drive inside the cloud container!
- **Save outputs back to Google Drive**: One-click output to auto-detected **Google Drive for Desktop** (`My Drive/Studio Backdrop`) or direct cloud upload via **`rclone`** (with an **Open in Google Drive** link right on the finished video card).
- **Visual 3×3 real-photo gallery** + custom photo/video background picker.
- **Interactive Before / After split preview** with live **Lens Bokeh**, **Brightness**, and **Edge Tightness** sliders (<150 ms updates on cached matte).
- **1-Click Modal GPU setup right inside the UI**: Click **Link Modal GPU** (top-right) to sign in via Modal's browser flow or paste a Token ID/Secret — zero Terminal setup needed.
- **Modal L4 GPU or Local Mac toggle** with real-time progress bar, cancel button, inline MP4 player, and **Reveal in Finder**.

---

## 2. Fast Cloud GPU Rendering on Modal

Link your Modal account once from the repository root:

```bash
uvx --python 3.12 --from 'modal==1.7.1' --with 'cbor2<6' modal setup
```

Then either toggle **Modal L4 GPU** inside the Web UI, or run one command per video in Terminal (supply a preset ID or custom image/video path as the optional second argument):

```bash
uv run backdrop.py ~/Movies/talk.mp4 executive-walnut-office
```

Useful Modal flags:
- `--speed balanced` *(default on L4 GPU; or `fast` / `quality`)*
- `--bg-blur 3.5` *(omit for preset's automatic f/2.0 bokeh; `0` = crisp)*
- `--bg-brightness 1.05` / `--edge-tightness 0.1` / `--overwrite`

The runner uploads the input, runs CUDA matting on a Modal L4 GPU, and saves `<stem>_<preset>.mp4` beside your input with original audio untouched (`-c:a copy`).

---

## 3. Optional: Antigravity Plugin

If you also want to drive Studio Backdrop inside Antigravity:

```bash
cd studio-backdrop
./install.sh
```

See [`studio-backdrop/README.md`](studio-backdrop/README.md) for Antigravity plugin details and Intel Mac local CLI flags.
