# Studio Backdrop — Antigravity Plugin (`bg-app`)

A self-contained, local **Antigravity plugin** for batch-replacing plain white-wall video backgrounds with 6 bundled minimalist studio presets — while keeping the speaker's pixels and original voice (`ffmpeg -c:a copy`) completely untouched.

Designed specifically to run cleanly on **macOS Intel (`x86_64`)**, as well as Apple Silicon, Linux, and Windows, without Premiere/DaVinci, PyTorch, or Homebrew.

## Quick Install on Your Personal Laptop

```bash
git clone https://github.com/rahulsankrut/bg-app.git
cd bg-app/studio-backdrop
./install.sh
```

Then open **Antigravity** — **Studio Backdrop** loads automatically from `~/.gemini/config/plugins/studio-backdrop`.

See [`studio-backdrop/README.md`](studio-backdrop/README.md) for full CLI flags, preset list, and Intel Mac performance tuning.

## Render on Modal

From the repository root, use uv to link your Modal account once:

```bash
uvx --from 'modal==1.7.1' modal setup
```

Run one command per video. Supply a preset name or a custom image or video path as the optional second argument.

```bash
uv run backdrop.py ~/Movies/talk.mp4 nordic-wood-slats
```

The runner uploads the input, runs matting on a Modal L4 GPU, and saves the MP4 beside the input. The example produces `talk_nordic-wood-slats.mp4`. The default preset is `warm-minimalist-office`. Keep the command running through the download. The first run builds the cloud image and GPU usage counts toward your Modal account.

![Six bundled backgrounds with their preset names](docs/background-presets.jpg)
