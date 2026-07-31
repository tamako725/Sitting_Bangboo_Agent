#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="$ROOT/runtime/firefox-gpu-profile"
mkdir -p "$PROFILE"
cp "$ROOT/config/firefox-gpu-user.js" "$PROFILE/user.js"

export MOZ_WEBRENDER=1
export MOZ_X11_EGL=1
export MOZ_ACCELERATED=1

LOCAL_FIREFOX="$ROOT/../.tools/firefox/firefox"
if [[ -x "$LOCAL_FIREFOX" ]]; then
  FIREFOX="$LOCAL_FIREFOX"
else
  FIREFOX="/snap/bin/firefox"
  echo "[firefox] Mozilla ARM64 local build not found; Snap may use software rendering on Jetson." >&2
fi

exec "$FIREFOX" \
  --no-remote \
  --profile "$PROFILE" \
  --remote-debugging-port 9222 \
  "$@"
