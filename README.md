# Studio Backdrop — Antigravity Plugin (`bg-app`)

A self-contained, local **Antigravity plugin** for batch-replacing plain white-wall video backgrounds with **9 authentic real-DSLR office, study, and home-studio photographs** (with automatic resolution-scaled DSLR lens bokeh — zero AI-generated rooms) while keeping the speaker's pixels and original voice (`ffmpeg -c:a copy`) completely untouched.

Designed specifically to run cleanly on **macOS Intel (`x86_64`)**, as well as Apple Silicon, Linux, and Windows, without Premiere/DaVinci, PyTorch, or Homebrew.

## Quick Install on Your Personal Laptop

```bash
git clone https://github.com/rahulsankrut/bg-app.git
cd bg-app/studio-backdrop
./install.sh
```

Then open **Antigravity** — **Studio Backdrop** loads automatically from `~/.gemini/config/plugins/studio-backdrop`.

See [`studio-backdrop/README.md`](studio-backdrop/README.md) for full CLI flags, preset list, and Intel Mac performance tuning.
