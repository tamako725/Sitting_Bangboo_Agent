#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
set -u

if [[ " $* " != *" --no-browser "* ]]; then
  export BROWSER="$ROOT/scripts/firefox-gpu.sh"
fi

if [[ ! -f "$ROOT/dist/index.html" ]]; then
  echo "缺少 dist/index.html，请先在仿真目录执行 npm install && npm run build" >&2
  exit 1
fi

exec /usr/bin/python3 "$ROOT/src/simulation_server.py" \
  --web-root "$ROOT/dist" \
  --action-root "$ROOT/../动作集" \
  "$@"
