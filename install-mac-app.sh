#!/usr/bin/env bash
set -euo pipefail

# Creates a native macOS application bundle at ~/Applications/Studio Backdrop.app
# so you can open Studio Backdrop from Spotlight (Cmd+Space) or drag it into your Dock
# with ZERO Terminal window sitting open.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${1:-${HOME}/Applications}/Studio Backdrop.app"
CONTENTS="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS}/MacOS"
RES_DIR="${CONTENTS}/Resources"
ICON_PNG="${REPO_ROOT}/studio-backdrop/assets/icon.png"

echo "==> Building macOS app bundle: ${APP_DIR}"
rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${RES_DIR}"

# Build native .icns icon from assets/icon.png using macOS built-in sips + iconutil
if [[ -f "${ICON_PNG}" ]] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  ICONSET="$(mktemp -d)/AppIcon.iconset"
  mkdir -p "${ICONSET}"
  for sz in 16 32 128 256 512; do
    sips -z "${sz}" "${sz}" "${ICON_PNG}" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    if [[ "${sz2}" -le 1024 ]]; then
      sips -z "${sz2}" "${sz2}" "${ICON_PNG}" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
    fi
  done
  iconutil -c icns "${ICONSET}" -o "${RES_DIR}/AppIcon.icns"
  rm -rf "$(dirname "${ICONSET}")"
fi

cat > "${CONTENTS}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Studio Backdrop</string>
  <key>CFBundleDisplayName</key>
  <string>Studio Backdrop</string>
  <key>CFBundleIdentifier</key>
  <string>com.studiobackdrop.app</string>
  <key>CFBundleVersion</key>
  <string>1.2.0</string>
  <key>CFBundleShortVersionString</key>
  <string>1.2.0</string>
  <key>CFBundleExecutable</key>
  <string>StudioBackdrop</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>11.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

# Launcher executable: single-instance silent background server + open browser!
cat > "${MACOS_DIR}/StudioBackdrop" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export PATH="\${HOME}/.local/bin:\${HOME}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:\${PATH:-}"
REPO_ROOT="${REPO_ROOT}"
PORT=8765
URL="http://127.0.0.1:\${PORT}"
LOG_FILE="\${HOME}/Library/Logs/StudioBackdrop.log"

# If already running, just focus/open the web app immediately!
if curl -sSf --max-time 1 "\${URL}/api/status" >/dev/null 2>&1; then
  open "\${URL}"
  exit 0
fi

# Start local UI server silently in background (no Terminal window needed)
mkdir -p "\$(dirname "\${LOG_FILE}")"
nohup "\${REPO_ROOT}/start-ui.sh" --port "\${PORT}" --no-browser >>"\${LOG_FILE}" 2>&1 </dev/null &

# Wait up to 20s (first launch may warm uv env) until server responds, then open browser
for _ in \$(seq 1 80); do
  if curl -sSf --max-time 1 "\${URL}/api/status" >/dev/null 2>&1; then
    open "\${URL}"
    exit 0
  fi
  sleep 0.25
done

# If startup took longer or hit an error, notify user cleanly with log location
osascript -e 'display alert "Studio Backdrop could not start" message "Check ~/Library/Logs/StudioBackdrop.log or run ./start-ui.sh in Terminal to see setup output."'
EOF

chmod +x "${MACOS_DIR}/StudioBackdrop"
# Touch app bundle so Finder / Spotlight refresh the icon immediately
touch "${APP_DIR}"

echo ""
echo "Installed: ${APP_DIR}"
echo "  - Press Cmd+Space, type 'Studio Backdrop', and hit Enter!"
echo "  - Or drag '${APP_DIR}' onto your Dock for 1-click launch."
echo "  - Click 'Quit' in the top-right corner of the Web UI whenever you're done."
