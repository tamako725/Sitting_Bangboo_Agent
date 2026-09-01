#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-safe}"
if [[ "$MODE" != "safe" && "$MODE" != "hardware" ]]; then
  echo "用法: $0 [safe|hardware]" >&2
  exit 2
fi

# Load the shared remote-audio token automatically for the Agent API. An
# already-exported value wins, which keeps temporary/operator overrides
# possible without editing the persisted environment file.
AUDIO_ENV_FILE="${BANGBOO_AUDIO_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/bangboo/audio.env}"
if [[ -z "${BANGBOO_AUDIO_TOKEN:-}" && -f "$AUDIO_ENV_FILE" ]]; then
  set -a
  source "$AUDIO_ENV_FILE"
  set +a
fi
if [[ -z "${BANGBOO_AUDIO_TOKEN:-}" ]]; then
  echo "警告: 未设置 BANGBOO_AUDIO_TOKEN，远程语音 POST 接口将不可用。" >&2
  echo "期望的环境文件: $AUDIO_ENV_FILE" >&2
fi

# Do not inherit another ROS workspace overlay (for example ~/Desktop/ros2_workspace).
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
EXPECTED_BODY_PREFIX="$ROOT/ROS/install/bangboo_body"
RESOLVED_BODY_PREFIX="$(ros2 pkg prefix bangboo_body 2>/dev/null || true)"
BODY_EXEC="$RESOLVED_BODY_PREFIX/lib/bangboo_body/body_control_node"
EAR_EXEC="$RESOLVED_BODY_PREFIX/lib/bangboo_body/ear_servo_control_node"
MOTOR_EXEC="$RESOLVED_BODY_PREFIX/lib/bangboo_body/dm_motors_node"
AUDIO_EXEC="$RESOLVED_BODY_PREFIX/lib/bangboo_body/raspi_audio_node"
if [[ "$RESOLVED_BODY_PREFIX" != "$EXPECTED_BODY_PREFIX" ]]; then
  echo "bangboo_body resolved to wrong workspace: $RESOLVED_BODY_PREFIX" >&2
  echo "expected: $EXPECTED_BODY_PREFIX" >&2
  exit 1
fi
if [[ ! -x "$BODY_EXEC" ]] || ! strings "$BODY_EXEC" | grep -F "startup alignment has priority" >/dev/null; then
  echo "body_control_node does not contain the startup alignment state machine; refusing hardware start." >&2
  exit 1
fi
if [[ ! -x "$EAR_EXEC" || ! -x "$MOTOR_EXEC" || ! -x "$AUDIO_EXEC" ]]; then
  echo "ROS hardware executables are missing; rebuild the ROS workspace." >&2
  exit 1
fi
for source_binary in \
  "$ROOT/ROS/src/bangboo_body/src/body_control_node.cpp:$BODY_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/ear_servo_control_node.cpp:$EAR_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/dm_motors_node.cpp:$MOTOR_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/raspi_audio_node.cpp:$AUDIO_EXEC"; do
  source_file="${source_binary%%:*}"
  binary_file="${source_binary#*:}"
  if [[ "$source_file" -nt "$binary_file" ]]; then
    echo "ROS executable is stale: $binary_file" >&2
    echo "newer source: $source_file" >&2
    echo "run: cd '$ROOT/ROS' && colcon build --symlink-install --packages-select bangboo_body" >&2
    exit 1
  fi
done
set -u
mkdir -p "$ROOT/runtime/logs" "$ROOT/runtime/pids"

EXPRESSION_URL="http://127.0.0.1:8890/expression.html"

load_graphical_environment() {
  local name value

  if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then
    return
  fi
  while IFS='=' read -r name value; do
    case "$name" in
      DISPLAY|WAYLAND_DISPLAY|XAUTHORITY|DBUS_SESSION_BUS_ADDRESS|XDG_RUNTIME_DIR)
        export "$name=$value"
        ;;
    esac
  done < <(systemctl --user show-environment 2>/dev/null || true)
}

start_expression_browser() {
  local firefox_bin profile browser_pid

  if [[ "${BANGBOO_NO_BROWSER:-0}" == "1" ]]; then
    echo "已通过 BANGBOO_NO_BROWSER=1 禁用表情页自动启动。"
    return
  fi
  load_graphical_environment
  if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "未检测到图形会话，无法自动启动 Firefox；请手动打开 $EXPRESSION_URL" >&2
    return
  fi

  firefox_bin="${BANGBOO_FIREFOX_BIN:-$(command -v firefox || true)}"
  if [[ -z "$firefox_bin" ]]; then
    echo "未找到 Firefox，无法自动打开表情页；请手动打开 $EXPRESSION_URL" >&2
    return
  fi

  for attempt in {1..50}; do
    if curl --fail --silent --max-time 1 --output /dev/null "$EXPRESSION_URL"; then
      break
    fi
    if ! kill -0 "$(cat "$ROOT/runtime/pids/simulation.pid")" 2>/dev/null; then
      echo "网页仿真进程已退出，未启动 Firefox；请检查 runtime/logs/simulation.log" >&2
      return
    fi
    if [[ "$attempt" == 50 ]]; then
      echo "等待表情页就绪超时，未启动 Firefox；请检查 runtime/logs/simulation.log" >&2
      return
    fi
    sleep 0.1
  done

  profile="$ROOT/runtime/firefox-expression-profile"
  mkdir -p "$profile"
  if [[ ! -f "$profile/user.js" ]]; then
    printf '%s\n' \
      'user_pref("browser.aboutwelcome.enabled", false);' \
      'user_pref("browser.shell.checkDefaultBrowser", false);' \
      'user_pref("browser.startup.firstrunSkipsHomepage", true);' \
      'user_pref("browser.startup.homepage_override.mstone", "ignore");' \
      >"$profile/user.js"
  fi

  "$firefox_bin" --kiosk --new-instance --profile "$profile" "$EXPRESSION_URL" \
    >"$ROOT/runtime/logs/firefox.log" 2>&1 &
  browser_pid=$!
  echo "$browser_pid" > "$ROOT/runtime/pids/expression_browser.pid"
  sleep 0.2
  if kill -0 "$browser_pid" 2>/dev/null; then
    echo "Firefox 表情页已全屏启动: $EXPRESSION_URL"
  else
    wait "$browser_pid" || true
    find "$ROOT/runtime/pids" -maxdepth 1 -type f -name 'expression_browser.pid' -delete
    echo "Firefox 启动失败；请检查 runtime/logs/firefox.log" >&2
  fi
}

if [[ -f "$ROOT/runtime/pids/launcher.pid" ]] && kill -0 "$(cat "$ROOT/runtime/pids/launcher.pid")" 2>/dev/null; then
  echo "Bangboo 已在运行，请先执行 ./stop_all.sh" >&2; exit 1
fi
if [[ "$MODE" == "hardware" ]] && pgrep -f '/(can_bridge_node|body_control_node|dm_motor_node|dm_motors_node)' >/dev/null 2>&1; then
  echo "检测到已有 CAN/身体电机节点，拒绝启动重复的真机实例。" >&2
  echo "请先执行 ./stop_all.sh，并确认相关 ROS 节点已结束。" >&2
  exit 1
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
AUDIO_DEVICE="${BANGBOO_AUDIO_DEVICE:-hw:CARD=MAX98357A,DEV=0}"
AUDIO_SERVICE_ACTIVE=false
START_AUDIO_NODE=true
if systemctl is-active --quiet bangboo-audio.service 2>/dev/null; then
  AUDIO_SERVICE_ACTIVE=true
  START_AUDIO_NODE=false
fi
if [[ "$MODE" == "hardware" ]]; then
  ros2 launch bangboo_body sitting_bangboo_hardware.launch.py \
    audio_device:="$AUDIO_DEVICE" start_audio_node:="$START_AUDIO_NODE" \
    >"$ROOT/runtime/logs/ros.log" 2>&1 &
else
  ros2 launch bangboo_body camera.launch.py >"$ROOT/runtime/logs/ros.log" 2>&1 &
fi
echo $! > "$ROOT/runtime/pids/ros.pid"
AGENT_ARGS=(--physical-simulation)
if [[ "$MODE" == "hardware" ]]; then
  AGENT_ARGS=(--enable-hardware --physical-simulation)
fi
"$ROOT/Agent/start.sh" "${AGENT_ARGS[@]}" >"$ROOT/runtime/logs/agent.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/agent.pid"
SIMULATION_AUDIO_ARGS=(--audio-device "$AUDIO_DEVICE")
if [[ "$MODE" == "hardware" || "$AUDIO_SERVICE_ACTIVE" == true ]]; then
  SIMULATION_AUDIO_ARGS=(--no-host-audio)
fi
"$ROOT/仿真/start.sh" --host 0.0.0.0 --no-browser "${SIMULATION_AUDIO_ARGS[@]}" \
  >"$ROOT/runtime/logs/simulation.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/simulation.pid"
ISAAC_VIEWER_MODE="disabled"
if [[ "${BANGBOO_NO_ISAAC_SIM:-0}" != "1" ]]; then
  load_graphical_environment
  ISAAC_SIM_ARGS=(--zero-gravity)
  if [[ "${BANGBOO_ISAAC_HEADLESS:-0}" == "1" || (-z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}") ]]; then
    ISAAC_SIM_ARGS+=(--headless)
    ISAAC_VIEWER_MODE="headless"
  else
    ISAAC_VIEWER_MODE="visible"
  fi
  "$ROOT/仿真/isaac/start_closed_chain_bridge.sh" "${ISAAC_SIM_ARGS[@]}" \
    >"$ROOT/runtime/logs/isaac_sim.log" 2>&1 &
  echo $! > "$ROOT/runtime/pids/isaac_sim.pid"
else
  echo "已通过 BANGBOO_NO_ISAAC_SIM=1 禁用闭链 Isaac Sim。"
fi
start_expression_browser
IP_ADDR="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "Bangboo 已启动（模式: $MODE）"
echo "本机页面: http://127.0.0.1:8890"
echo "纯表情页: $EXPRESSION_URL"
[[ -n "$IP_ADDR" ]] && echo "远程页面: http://$IP_ADDR:8890"
echo "日志目录: $ROOT/runtime/logs"
if [[ "$ISAAC_VIEWER_MODE" == "visible" ]]; then
  echo "Isaac Sim Viewer: 已打开（闭链 IK + PhysX + 动画动作）"
elif [[ "$ISAAC_VIEWER_MODE" == "headless" ]]; then
  echo "Isaac Sim Viewer: headless（设置 BANGBOO_ISAAC_HEADLESS=0 并使用图形会话可显示）"
fi
if [[ -n "${BANGBOO_AUDIO_TOKEN:-}" ]]; then
  echo "远程语音接收: 127.0.0.1:8878（Token 已加载）"
else
  echo "远程语音接收: 127.0.0.1:8878（Token 未配置）"
fi
if [[ "$AUDIO_SERVICE_ACTIVE" == true ]]; then
  echo "动作音频输出: $AUDIO_DEVICE（由 bangboo-audio.service 独占）"
elif [[ "$MODE" == "hardware" ]]; then
  echo "动作音频输出: $AUDIO_DEVICE（由 raspi_audio_node 独占）"
else
  echo "动作音频输出: $AUDIO_DEVICE（网页仿真播放器）"
fi
wait
