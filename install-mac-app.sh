#!/usr/bin/env bash
set -euo pipefail

# Builds a self-contained macOS application bundle at ~/Applications/Studio Backdrop.app
# so you can launch Studio Backdrop from Spotlight (Cmd+Space) or your Dock with:
#   - Zero Terminal window
#   - Zero macOS TCC "Operation not permitted" errors (even if this repo lives in Desktop/Documents/Downloads)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_PARENT="${1:-${HOME}/Applications}"
APP_DIR="${TARGET_PARENT}/Studio Backdrop.app"
CONTENTS="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS}/MacOS"
RES_DIR="${CONTENTS}/Resources"
BUNDLE_APP="${RES_DIR}/app"
ICON_PNG="${REPO_ROOT}/studio-backdrop/assets/icon.png"

mkdir -p "${TARGET_PARENT}"

# Stop any running older Studio Backdrop instance so the rebuilt app immediately serves fresh code
if [[ -x "${REPO_ROOT}/stop-ui.sh" && "${STUDIO_BACKDROP_KEEP_RUNNING:-0}" != "1" ]]; then
  "${REPO_ROOT}/stop-ui.sh" >/dev/null 2>&1 || true
fi

echo "==> Building self-contained macOS app: ${APP_DIR}"
rm -rf "${APP_DIR}"

# 1. Prefer a native Mach-O .app bundle via osacompile (best macOS TCC app identity on personal Macs),
#    falling back cleanly to a standard bundle if osacompile is unavailable.
USED_OSACOMPILE=0
TMP_BUILD="$(mktemp -d)"
APPLESCRIPT_TMP="${TMP_BUILD}/launcher.applescript"
cat > "${APPLESCRIPT_TMP}" <<'APPLESCRIPT'
set launcherPath to POSIX path of (path to resource "launcher.sh")
do shell script (quoted form of launcherPath) & " >/dev/null 2>&1 &"
APPLESCRIPT

if command -v osacompile >/dev/null 2>&1 && osacompile -o "${APP_DIR}" "${APPLESCRIPT_TMP}" >/dev/null 2>&1; then
  USED_OSACOMPILE=1
else
  rm -rf "${APP_DIR}"
  mkdir -p "${MACOS_DIR}" "${RES_DIR}"
fi
rm -rf "${TMP_BUILD}"

# 2. Bundle the app code directly inside Contents/Resources/app/ (~6 MB)
#    so launching NEVER touches ~/Desktop, ~/Documents, or ~/Downloads!
mkdir -p "${BUNDLE_APP}/studio-backdrop"
cp "${REPO_ROOT}/ui.py" "${REPO_ROOT}/backdrop.py" "${REPO_ROOT}/start-ui.sh" "${BUNDLE_APP}/"
rsync -a --exclude ".DS_Store" "${REPO_ROOT}/ui/" "${BUNDLE_APP}/ui/"
rsync -a \
  --exclude ".venv" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude ".pytest_cache" \
  --exclude ".DS_Store" \
  --exclude "models/*.onnx" \
  "${REPO_ROOT}/studio-backdrop/" "${BUNDLE_APP}/studio-backdrop/"

chmod +x "${BUNDLE_APP}/start-ui.sh" "${BUNDLE_APP}/ui.py" "${BUNDLE_APP}/studio-backdrop/run.sh"

# 3. Pre-warm isolated Python 3.12 virtualenv inside the bundle if uv is available
UV_BIN=""
for candidate in \
  "$(command -v uv 2>/dev/null || true)" \
  "${HOME}/.local/bin/uv" \
  "${HOME}/.cargo/bin/uv" \
  "/usr/local/bin/uv" \
  "/opt/homebrew/bin/uv"
do
  if [[ -n "${candidate}" && -x "${candidate}" ]]; then
    UV_BIN="${candidate}"
    break
  fi
done

if [[ -n "${UV_BIN}" && "${STUDIO_BACKDROP_SKIP_SYNC:-0}" != "1" ]]; then
  echo "==> Preparing isolated Python 3.12 environment inside app bundle..."
  if ! "${UV_BIN}" sync --quiet --project "${BUNDLE_APP}/studio-backdrop/engine" --python 3.12; then
    echo "    (uv sync skipped — will use system Python or uv at launch)"
    rm -rf "${BUNDLE_APP}/studio-backdrop/engine/.venv"
  fi
fi

# 4. Write the internal single-instance silent background launcher
cat > "${RES_DIR}/launcher.sh" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
RES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="${RES_DIR}/app"
INFO_FILE="${HOME}/.cache/studio-backdrop/ui/server.json"
DEFAULT_PORT="${STUDIO_BACKDROP_PORT:-8765}"
LOG_FILE="${HOME}/Library/Logs/StudioBackdrop.log"

is_studio_running() {
  local port="$1"
  local body
  body="$(curl -sSf --noproxy '*' --max-time 1 "http://127.0.0.1:${port}/api/status" 2>/dev/null || true)"
  [[ "${body}" == *'"presets"'* ]]
}

read_recorded_port() {
  if [[ -f "${INFO_FILE}" ]]; then
    sed -n 's/.*"port"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "${INFO_FILE}" | head -n 1 || true
  fi
}

# If already running (on recorded port or preferred port), open/focus browser immediately
RECORDED_PORT="$(read_recorded_port)"
if [[ -n "${RECORDED_PORT}" ]] && is_studio_running "${RECORDED_PORT}"; then
  open "http://127.0.0.1:${RECORDED_PORT}"
  exit 0
fi
if is_studio_running "${DEFAULT_PORT}"; then
  open "http://127.0.0.1:${DEFAULT_PORT}"
  exit 0
fi

# Start local UI server cleanly detached in background (no hung Dock icon)
mkdir -p "$(dirname "${LOG_FILE}")"
rm -f "${INFO_FILE}"
nohup "${APP_ROOT}/start-ui.sh" --port "${DEFAULT_PORT}" --no-browser >>"${LOG_FILE}" 2>&1 </dev/null &

# Wait up to 25s until server writes server.json and responds on /api/status
for _ in $(seq 1 100); do
  LIVE_PORT="$(read_recorded_port)"
  if [[ -n "${LIVE_PORT}" ]] && is_studio_running "${LIVE_PORT}"; then
    open "http://127.0.0.1:${LIVE_PORT}"
    exit 0
  fi
  if is_studio_running "${DEFAULT_PORT}"; then
    open "http://127.0.0.1:${DEFAULT_PORT}"
    exit 0
  fi
  sleep 0.25
done

osascript -e 'display alert "Studio Backdrop could not start" message "Check ~/Library/Logs/StudioBackdrop.log for details."'
exit 1
LAUNCHER
chmod +x "${RES_DIR}/launcher.sh"

# 5. Build native multi-DPI macOS icon (.icns)
ICON_NAME="AppIcon"
if [[ "${USED_OSACOMPILE}" -eq 1 ]]; then
  ICON_NAME="applet"
fi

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
  iconutil -c icns "${ICONSET}" -o "${RES_DIR}/${ICON_NAME}.icns"
  rm -rf "$(dirname "${ICONSET}")"
fi

# 6. Configure Info.plist (and fallback executable if osacompile was not used)
PLIST="${CONTENTS}/Info.plist"
if [[ "${USED_OSACOMPILE}" -eq 1 ]]; then
  /usr/libexec/PlistBuddy -c "Set :CFBundleName Studio Backdrop" "${PLIST}" 2>/dev/null || \
    /usr/libexec/PlistBuddy -c "Add :CFBundleName string Studio Backdrop" "${PLIST}"
  /usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string Studio Backdrop" "${PLIST}" 2>/dev/null || \
    /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName Studio Backdrop" "${PLIST}"
  /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string com.studiobackdrop.app" "${PLIST}" 2>/dev/null || \
    /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.studiobackdrop.app" "${PLIST}"
  /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string 1.3.0" "${PLIST}" 2>/dev/null || \
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString 1.3.0" "${PLIST}"
  /usr/libexec/PlistBuddy -c "Add :NSDesktopFolderUsageDescription string Studio Backdrop needs access to open and save your videos on the Desktop." "${PLIST}" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Add :NSDocumentsFolderUsageDescription string Studio Backdrop needs access to open and save your videos in Documents." "${PLIST}" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Add :NSDownloadsFolderUsageDescription string Studio Backdrop needs access to open and save your videos in Downloads." "${PLIST}" 2>/dev/null || true
else
  cat > "${MACOS_DIR}/StudioBackdrop" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
MACOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${MACOS_DIR}/../Resources/launcher.sh"
WRAPPER
  chmod +x "${MACOS_DIR}/StudioBackdrop"

  cat > "${PLIST}" <<'PLIST'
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
  <string>1.3.0</string>
  <key>CFBundleShortVersionString</key>
  <string>1.3.0</string>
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
  <key>NSDesktopFolderUsageDescription</key>
  <string>Studio Backdrop needs access to open and save your videos on the Desktop.</string>
  <key>NSDocumentsFolderUsageDescription</key>
  <string>Studio Backdrop needs access to open and save your videos in Documents.</string>
  <key>NSDownloadsFolderUsageDescription</key>
  <string>Studio Backdrop needs access to open and save your videos in Downloads.</string>
</dict>
</plist>
PLIST
fi

# 7. Strip any quarantine xattrs and ad-hoc sign if permitted
xattr -cr "${APP_DIR}" 2>/dev/null || true
if [[ "${USED_OSACOMPILE}" -eq 1 ]] && command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "${APP_DIR}" >/dev/null 2>&1 || true
fi
touch "${APP_DIR}"

echo ""
echo "Installed self-contained app: ${APP_DIR}"
echo "  - Press Cmd+Space, type 'Studio Backdrop', and hit Enter!"
echo "  - Or drag '${APP_DIR}' onto your Dock for 1-click launch."
echo "  - Click 'Quit' in the top-right corner of the Web UI when done."
echo "  - Re-run ./install-mac-app.sh after 'git pull' to update the bundled app."
