#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-safe}"
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
mkdir -p "$ROOT/runtime/logs" "$ROOT/runtime/pids"
if [[ -f "$ROOT/runtime/pids/launcher.pid" ]] && kill -0 "$(cat "$ROOT/runtime/pids/launcher.pid")" 2>/dev/null; then
  echo "Bangboo 已在运行，请先执行 ./stop_all.sh" >&2; exit 1
fi
if [[ "$MODE" == "hardware" ]] && pgrep -f '/ear_servo_control_node' >/dev/null 2>&1; then
  echo "检测到耳朵舵机节点正在运行，拒绝启动重复的真机实例。" >&2
  echo "请先执行 ./stop_ears_test.sh 并确认 pgrep -af ear_servo_control_node 无输出。" >&2
  exit 1
fi
if [[ "$MODE" == "hardware" ]] && ! ip link show can0 2>/dev/null | grep -q "state UP"; then
  echo "can0 未处于 UP，拒绝启动真机输出" >&2; exit 1
fi
cleanup() {
  trap - EXIT INT TERM
  for pid_file in "$ROOT/runtime/pids"/*.pid; do
    [[ -f "$pid_file" ]] || continue
    pid="$(cat "$pid_file")"
    [[ "$pid" == "$$" ]] || kill -TERM "$pid" 2>/dev/null || true
  done
  for attempt in {1..30}; do
    alive=0
    for pid_file in "$ROOT/runtime/pids"/*.pid; do
      [[ -f "$pid_file" ]] || continue
      pid="$(cat "$pid_file")"
      [[ "$pid" == "$$" ]] || { kill -0 "$pid" 2>/dev/null && alive=1; }
    done
    [[ "$alive" == 0 ]] && break
    sleep 0.1
  done
  for pid_file in "$ROOT/runtime/pids"/*.pid; do
    [[ -f "$pid_file" ]] || continue
    pid="$(cat "$pid_file")"
    [[ "$pid" == "$$" ]] || kill -KILL "$pid" 2>/dev/null || true
  done
  wait || true
  find "$ROOT/runtime/pids" -maxdepth 1 -type f -name '*.pid' -delete
}
trap cleanup EXIT INT TERM
echo $$ > "$ROOT/runtime/pids/launcher.pid"
if [[ "$MODE" == "hardware" ]]; then
  ros2 launch bangboo_body sitting_bangboo_hardware.launch.py >"$ROOT/runtime/logs/ros.log" 2>&1 &
else
  ros2 launch bangboo_body camera.launch.py >"$ROOT/runtime/logs/ros.log" 2>&1 &
fi
echo $! > "$ROOT/runtime/pids/ros.pid"
AGENT_ARGS=(--physical-simulation)
if [[ "$MODE" == "hardware" ]]; then AGENT_ARGS+=(--enable-hardware); fi
"$ROOT/Agent/start.sh" "${AGENT_ARGS[@]}" >"$ROOT/runtime/logs/agent.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/agent.pid"
"$ROOT/仿真/start.sh" --host 0.0.0.0 --no-browser >"$ROOT/runtime/logs/simulation.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/simulation.pid"
IP_ADDR="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "Bangboo 已启动（模式: $MODE）"
echo "本机页面: http://127.0.0.1:8890"
[[ -n "$IP_ADDR" ]] && echo "远程页面: http://$IP_ADDR:8890"
echo "日志目录: $ROOT/runtime/logs"
wait
