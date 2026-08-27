#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
set -u

if [[ ! -f "$ROOT/dist/index.html" || ! -f "$ROOT/dist/expression.html" ]]; then
  echo "缺少完整网页构建，请先在仿真目录执行 npm install && npm run build" >&2
  exit 1
fi

BUILD_INPUTS=(
  "$ROOT/index.html"
  "$ROOT/expression.html"
  "$ROOT/package.json"
  "$ROOT/vite.config.js"
)
[[ -f "$ROOT/package-lock.json" ]] && BUILD_INPUTS+=("$ROOT/package-lock.json")
while IFS= read -r -d '' source_file; do
  BUILD_INPUTS+=("$source_file")
done < <(
  find "$ROOT/src" \
    -type d -name '__pycache__' -prune -o \
    -type f ! -name '*.pyc' ! -name '*.pyo' -print0
)
for source_file in "${BUILD_INPUTS[@]}"; do
  if [[ "$source_file" -nt "$ROOT/dist/index.html" ||
        "$source_file" -nt "$ROOT/dist/expression.html" ]]; then
    echo "网页构建已陈旧：${source_file#"$ROOT/"} 比 dist 更新。" >&2
    echo "请在仿真目录执行 npm install && npm run build 后再启动。" >&2
    exit 1
  fi
done

exec /usr/bin/python3 "$ROOT/src/simulation_server.py" \
  --web-root "$ROOT/dist" \
  --action-root "$ROOT/../动作集" \
  "$@"
