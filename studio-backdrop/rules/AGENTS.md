# Studio Backdrop Plugin Rules

When replacing backgrounds in talking-head videos for the user:

1. **Never alter the speaker or their voice**: Always use the deterministic local RVM matting + pixel compositing pipeline (`studio-backdrop` CLI via `run.sh`), which preserves 100% original interior foreground pixels and stream-copies the original audio (`-c:a copy`). Never route talking-head footage through generative video-to-video APIs that could distort facial identity, lip-sync, or speech audio.
2. **Use the bundled real-photo presets by default**: Present or use the 9 bundled real-DSLR presets (`executive-walnut-office`, `sunlit-home-shelves`, `modern-glass-office`, `minimalist-plant-room`, `cozy-modern-apartment`, `modern-living-room`, `sunlit-bookcase`, `classic-warm-library`, `corner-office-view`) unless the user supplies a custom background image/video path. Never swap in synthetic AI-looking backgrounds.
3. **Preview before big batches when undecided**: If the user hasn't picked a preset yet and provides a folder of videos, offer or run `studio-backdrop preview <folder> --all-presets` first so they can choose a preset in seconds before rendering the full batch.
4. **Stay Intel-Mac-safe**: Never add PyTorch (`torch`) or `onnxruntime>=1.24` dependencies to this plugin; keep the `uv` Python 3.12 + `onnxruntime<1.24` + `imageio-ffmpeg` stack intact so it runs cleanly on macOS Intel (`x86_64`) without requiring Homebrew or GPU drivers.
