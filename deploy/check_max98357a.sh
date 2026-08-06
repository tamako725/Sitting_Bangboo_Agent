#!/usr/bin/env bash
set -euo pipefail

CONFIG="/boot/firmware/config.txt"
failed=0

if [[ ! -r "$CONFIG" ]]; then
  echo "ERROR: cannot read $CONFIG" >&2
  exit 1
fi

mapfile -t overlays < <(sed -nE 's/^[[:space:]]*(dtoverlay=(max98357a|hifiberry-dac|simple-audio-card)[^#]*).*$/\1/p' "$CONFIG")
printf 'Relevant overlays in %s:\n' "$CONFIG"
printf '  %s\n' "${overlays[@]:-<none>}"

if ! grep -Eq '^[[:space:]]*dtparam=audio=off([[:space:]]*(#.*)?)?$' "$CONFIG"; then
  echo "ERROR: dtparam=audio=off is not active" >&2
  failed=1
fi
if [[ "$(printf '%s\n' "${overlays[@]}" | grep -c '^dtoverlay=max98357a' || true)" -ne 1 ]]; then
  echo "ERROR: exactly one max98357a overlay is required" >&2
  failed=1
fi
if printf '%s\n' "${overlays[@]}" | grep -Eq '^dtoverlay=(hifiberry-dac|simple-audio-card)'; then
  echo "ERROR: a conflicting sound-card overlay is enabled" >&2
  failed=1
fi

printf '\nALSA cards:\n'
cat /proc/asound/cards 2>/dev/null || true
printf '\nMAX98357A platform binding:\n'
for card in /sys/class/sound/card*; do
  [[ -r "$card/id" && "$(<"$card/id")" == MAX98357A ]] || continue
  printf '  card=%s\n  device=%s\n  driver=%s\n' \
    "$card" "$(readlink -f "$card/device")" "$(readlink -f "$card/device/driver")"
done

if pgrep -af '(^|/)(aplay|gst-play-1.0|gst-launch-1.0)( |$)' >/dev/null 2>&1; then
  echo "WARNING: another command-line audio player is running" >&2
  pgrep -af '(^|/)(aplay|gst-play-1.0|gst-launch-1.0)( |$)' >&2 || true
fi

exit "$failed"
