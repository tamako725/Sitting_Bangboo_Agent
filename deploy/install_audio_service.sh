#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo "run with sudo: sudo $0 [login-user]" >&2
  exit 1
fi

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${1:-${SUDO_USER:-}}"
if [[ -z "$RUN_USER" || "$RUN_USER" == root ]]; then
  echo "pass the desktop login user, for example: sudo $0 onana" >&2
  exit 1
fi
RUN_GROUP="$(id -gn "$RUN_USER")"
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
RUN_UID="$(id -u "$RUN_USER")"
AUDIO_BINARY="$PROJECT_ROOT/ROS/install/bangboo_body/lib/bangboo_body/raspi_audio_node"

if [[ ! -x "$AUDIO_BINARY" ]]; then
  echo "missing $AUDIO_BINARY" >&2
  echo "build first: cd '$PROJECT_ROOT/ROS' && colcon build --symlink-install --packages-select bangboo_body" >&2
  exit 1
fi
"$PROJECT_ROOT/deploy/check_max98357a.sh"

install -o root -g root -m 0755 \
  "$PROJECT_ROOT/deploy/bangboo-audio-rebind" /usr/local/libexec/bangboo-audio-rebind

SUDOERS_TMP="$(mktemp)"
SERVICE_TMP="$(mktemp)"
trap 'rm -f "$SUDOERS_TMP" "$SERVICE_TMP"' EXIT
printf '%s ALL=(root) NOPASSWD: /usr/local/libexec/bangboo-audio-rebind\n' "$RUN_USER" > "$SUDOERS_TMP"
visudo -cf "$SUDOERS_TMP"
install -o root -g root -m 0440 "$SUDOERS_TMP" /etc/sudoers.d/bangboo-audio-rebind

sed \
  -e "s|@RUN_USER@|$RUN_USER|g" \
  -e "s|@RUN_GROUP@|$RUN_GROUP|g" \
  -e "s|@PROJECT_ROOT@|$PROJECT_ROOT|g" \
  "$PROJECT_ROOT/deploy/bangboo-audio.service.in" > "$SERVICE_TMP"
install -o root -g root -m 0644 "$SERVICE_TMP" /etc/systemd/system/bangboo-audio.service

install -d -o "$RUN_USER" -g "$RUN_GROUP" -m 0755 "$RUN_HOME/.config/wireplumber/main.lua.d"
install -o "$RUN_USER" -g "$RUN_GROUP" -m 0644 \
  "$PROJECT_ROOT/deploy/51-bangboo-max98357a.lua" \
  "$RUN_HOME/.config/wireplumber/main.lua.d/51-bangboo-max98357a.lua"

if [[ -S "/run/user/$RUN_UID/bus" ]]; then
  runuser -u "$RUN_USER" -- env \
    XDG_RUNTIME_DIR="/run/user/$RUN_UID" \
    DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$RUN_UID/bus" \
    systemctl --user restart wireplumber.service
else
  echo "WARNING: could not restart WirePlumber; log out/in before testing audio" >&2
fi

systemctl daemon-reload
systemctl enable --now bangboo-audio.service
systemctl --no-pager --full status bangboo-audio.service || true
