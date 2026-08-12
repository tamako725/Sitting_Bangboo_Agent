#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo "run with sudo: sudo $0" >&2
  exit 1
fi

CONFIG=/boot/firmware/config.txt
if [[ ! -f "$CONFIG" ]]; then
  echo "missing $CONFIG" >&2
  exit 1
fi
if grep -Eq '^[[:space:]]*dtoverlay=(hifiberry-dac|simple-audio-card)' "$CONFIG"; then
  echo "refusing to modify config while a conflicting audio overlay is active" >&2
  exit 1
fi

BACKUP="$CONFIG.bangboo-backup-$(date +%Y%m%d-%H%M%S)"
TEMP_FILE="$(mktemp /boot/firmware/.bangboo-config.XXXXXX)"
trap 'rm -f "$TEMP_FILE"' EXIT
cp --archive "$CONFIG" "$BACKUP"

awk '
  /^[[:space:]]*dtparam=audio=(on|off)([[:space:]]*(#.*)?)?$/ {
    if (!audio_written) {
      print "dtparam=audio=off"
      audio_written = 1
    }
    next
  }
  /^[[:space:]]*dtoverlay=max98357a([^[:alnum:]_].*)?$/ {
    if (!max_written) {
      print "dtoverlay=max98357a,sdmode-pin=17"
      max_written = 1
    }
    next
  }
  {print}
  END {
    if (!audio_written || !max_written) {
      exit 42
    }
  }
' "$CONFIG" > "$TEMP_FILE" || {
  echo "expected active audio/max98357a lines were not found; restored original" >&2
  exit 1
}

chmod --reference="$CONFIG" "$TEMP_FILE"
chown --reference="$CONFIG" "$TEMP_FILE"
mv "$TEMP_FILE" "$CONFIG"
trap - EXIT

echo "updated $CONFIG"
echo "backup: $BACKUP"
grep -nE '^[[:space:]]*(dtparam=audio|dtoverlay=max98357a)' "$CONFIG"
echo "reboot is required"
