#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-safe}"
if [[ "$MODE" != "safe" && "$MODE" != "hardware" ]]; then
  echo "用法: $0 [safe|hardware]" >&2
  exit 2
fi

CAN_RT_CPU="${BANGBOO_CAN_RT_CPU:-0}"
EAR_RT_CPU="${BANGBOO_EAR_RT_CPU:-1}"
AGENT_RT_CPU="${BANGBOO_AGENT_RT_CPU:-2}"
BACKGROUND_CPU="${BANGBOO_BACKGROUND_CPU:-3}"
AUDIO_RT_CPU="${BANGBOO_AUDIO_RT_CPU:-3}"
CAN_RT_STATUS_FILE="/run/bangboo-can-realtime.status"
EAR_USB_RT_STATUS_FILE="/run/bangboo-ear-usb-realtime.status"
if [[ "$MODE" == "hardware" ]]; then
  CPU_COUNT="$(nproc)"
  if (( CPU_COUNT < 4 )); then
    echo "当前实时分层要求至少4个CPU，实际仅有$CPU_COUNT个。" >&2
    exit 1
  fi
  for realtime_cpu in "$CAN_RT_CPU" "$EAR_RT_CPU" "$AGENT_RT_CPU" \
      "$BACKGROUND_CPU" "$AUDIO_RT_CPU"; do
    if [[ ! "$realtime_cpu" =~ ^[0-9]+$ ]] || (( realtime_cpu >= CPU_COUNT )); then
      echo "实时CPU配置无效: cpu=$realtime_cpu online=$CPU_COUNT" >&2
      exit 1
    fi
  done
  if [[ "$CAN_RT_CPU" == "$EAR_RT_CPU" || "$CAN_RT_CPU" == "$AGENT_RT_CPU" || \
        "$CAN_RT_CPU" == "$BACKGROUND_CPU" || "$EAR_RT_CPU" == "$AGENT_RT_CPU" ]]; then
    echo "CAN、耳朵控制、Agent发布CPU必须按0/1/2分离。" >&2
    exit 1
  fi
  HOUSEKEEPING_CPUS=""
  for ((cpu_index = 0; cpu_index < CPU_COUNT; ++cpu_index)); do
    [[ "$cpu_index" == "$CAN_RT_CPU" ]] && continue
    HOUSEKEEPING_CPUS+="${HOUSEKEEPING_CPUS:+,}$cpu_index"
  done
  # All ordinary children inherit the housekeeping mask. Only the two DM CAN
  # worker threads explicitly move back to the protected CAN CPU.
  taskset -pc "$HOUSEKEEPING_CPUS" "$$" >/dev/null
  echo "CAN实时保护: CPU$CAN_RT_CPU专用；普通启动负载限制在CPU $HOUSEKEEPING_CPUS。"
fi

# The complete launcher is the only owner of the Agent process. Retire all
# known standalone/transient Agent units before
# checking the project lock, so Agent/start.sh cannot reuse a process that is
# outside this launcher's PID ownership. Do not wait for either unit's full
# TimeoutStopSec: its supervisor can restart children while systemd is trying
# to stop it.
retire_standalone_agent_services() {
  local unit unit_file_state active_state attempt

  for unit in bangboo-agent.service bangboo-agent-real.service bangboo-agent-session.service; do
    unit_file_state="$(systemctl --user is-enabled "$unit" 2>/dev/null || true)"
    if [[ "$unit_file_state" == "enabled" || "$unit_file_state" == "enabled-runtime" ]]; then
      echo "正在禁用独立 $unit；Agent 由 start_all.sh 统一管理。"
      systemctl --user disable "$unit"
    fi
    active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
    if [[ "$active_state" != "active" && "$active_state" != "activating" && \
          "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
      systemctl --user reset-failed "$unit" 2>/dev/null || true
      continue
    fi
    echo "正在停止独立 $unit；Agent 由 start_all.sh 统一管理。"

    systemctl --user stop --no-block "$unit" || true
    for attempt in {1..50}; do
      active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
      if [[ "$active_state" != "active" && "$active_state" != "activating" && \
            "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
        systemctl --user reset-failed "$unit" 2>/dev/null || true
        break
      fi
      sleep 0.1
    done
    active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
    if [[ "$active_state" != "active" && "$active_state" != "activating" && \
          "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
      continue
    fi

    echo "$unit 在5秒内未停止，正在清理其残留进程。" >&2
    systemctl --user kill --kill-whom=all --signal=SIGKILL "$unit" \
      2>/dev/null || true
    for attempt in {1..20}; do
      active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
      if [[ "$active_state" != "active" && "$active_state" != "activating" && \
            "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
        systemctl --user reset-failed "$unit" 2>/dev/null || true
        break
      fi
      sleep 0.1
    done
    active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
    if [[ "$active_state" == "active" || "$active_state" == "activating" || \
          "$active_state" == "deactivating" || "$active_state" == "reloading" ]]; then
      echo "$unit 未能停止，拒绝启动重复 Agent。" >&2
      return 1
    fi
  done
}

retire_standalone_agent_services

# A manually launched Agent (or a transient unit with an unexpected name) is not
# represented by runtime/pids/agent.pid. Validate agent_instance.json against the
# live process identity and this checkout's exact run_agent.py path before stopping
# it, so the complete launcher remains the sole Agent owner without broad pkill.
project_agent_instance_pid() {
  local state_file="$ROOT/Agent/runtime/agent_instance.json"
  [[ -r "$state_file" ]] || return 0
  python3 - "$state_file" "$ROOT/Agent/run_agent.py" <<'PY'
import json
from pathlib import Path
import sys

state_path = Path(sys.argv[1])
expected_script = str(Path(sys.argv[2]).resolve())
try:
    metadata = json.loads(state_path.read_text(encoding="utf-8"))
    pid = int(metadata["pid"])
    expected_ticks = int(metadata["process_start_ticks"])
    expected_boot = metadata.get("boot_id")
    proc = Path(f"/proc/{pid}")
    stat_text = (proc / "stat").read_text(encoding="utf-8")
    actual_ticks = int(stat_text[stat_text.rfind(")") + 2:].split()[19])
    actual_boot = Path("/proc/sys/kernel/random/boot_id").read_text(
        encoding="utf-8"
    ).strip()
    argv = [
        value.decode("utf-8", "surrogateescape")
        for value in (proc / "cmdline").read_bytes().split(b"\0")
        if value
    ]
except (OSError, ValueError, KeyError, json.JSONDecodeError):
    raise SystemExit(0)
if (
    metadata.get("service") == "bangboo-agent"
    and actual_ticks == expected_ticks
    and (expected_boot is None or expected_boot == actual_boot)
    and expected_script in argv
):
    print(pid)
PY
}

stop_unmanaged_project_agent() {
  local pid managed_pid attempt
  pid="$(project_agent_instance_pid)"
  [[ -n "$pid" ]] || return 0
  managed_pid=""
  if [[ -r "$ROOT/runtime/pids/agent.pid" ]]; then
    managed_pid="$(sed -n '1p' "$ROOT/runtime/pids/agent.pid")"
  fi
  [[ "$pid" == "$managed_pid" ]] && return 0
  echo "正在停止未由 start_all.sh 纳管的项目 Agent pid=$pid。"
  kill -TERM "$pid" 2>/dev/null || true
  for attempt in {1..50}; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  echo "项目 Agent pid=$pid 在5秒内未停止，正在强制清理。" >&2
  kill -KILL "$pid" 2>/dev/null || true
}

stop_unmanaged_project_agent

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

VISION_ENV_FILE="${BANGBOO_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/bangboo-agent/vision.env}"
if [[ -f "$VISION_ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$VISION_ENV_FILE"
  set +a
fi
if [[ -z "${BANGBOO_VISION_TOKEN:-}" ]]; then
  echo "未设置BANGBOO_VISION_TOKEN，Orin视觉结果接收端无法启动。" >&2
  echo "期望的环境文件: $VISION_ENV_FILE" >&2
  exit 1
fi

VIDEO_STREAM_WAS_RUNNING=false
if systemctl --user is-active --quiet bangboo-video-stream.service; then
  VIDEO_STREAM_WAS_RUNNING=true
fi
if [[ "$VIDEO_STREAM_WAS_RUNNING" == true ]]; then
  VIDEO_STREAM_MAIN_PID="$(systemctl --user show -p MainPID --value bangboo-video-stream.service)"
  if [[ -z "$VIDEO_STREAM_MAIN_PID" ]] || \
     ! pgrep -P "$VIDEO_STREAM_MAIN_PID" -f 'bangboo-video-frame-clock-publisher' >/dev/null 2>&1; then
    echo "检测到旧版视频帧时钟链路，正在切换到内存帧时钟版本。"
    systemctl --user restart bangboo-video-stream.service
  fi
else
  echo "Pi到Orin视频推流未运行，正在启动bangboo-video-stream.service。"
  systemctl --user start bangboo-video-stream.service
fi
if ! systemctl --user is-active --quiet bangboo-video-stream.service; then
  echo "视频推流服务启动失败；请执行 systemctl --user status bangboo-video-stream.service" >&2
  exit 1
fi
VIDEO_STREAM_MAIN_PID="$(systemctl --user show -p MainPID --value bangboo-video-stream.service)"
for attempt in {1..30}; do
  if pgrep -P "$VIDEO_STREAM_MAIN_PID" -f 'bangboo-video-frame-clock-publisher' >/dev/null 2>&1; then
    break
  fi
  if [[ "$attempt" == 30 ]]; then
    echo "视频帧时钟发布器未启动；请检查 bangboo-video-stream.service 日志" >&2
    exit 1
  fi
  sleep 0.1
done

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
EVENTS_EXEC="$RESOLVED_BODY_PREFIX/lib/bangboo_body/hardware_event_collector.py"
if [[ "$RESOLVED_BODY_PREFIX" != "$EXPECTED_BODY_PREFIX" ]]; then
  echo "bangboo_body resolved to wrong workspace: $RESOLVED_BODY_PREFIX" >&2
  echo "expected: $EXPECTED_BODY_PREFIX" >&2
  exit 1
fi
if [[ ! -x "$BODY_EXEC" ]] || ! strings "$BODY_EXEC" | grep -F "startup alignment has priority" >/dev/null; then
  echo "body_control_node does not contain the startup alignment state machine; refusing hardware start." >&2
  exit 1
fi
if [[ ! -x "$EAR_EXEC" || ! -x "$MOTOR_EXEC" || ! -x "$AUDIO_EXEC" || \
      ! -x "$EVENTS_EXEC" ]]; then
  echo "ROS hardware executables are missing; rebuild the ROS workspace." >&2
  exit 1
fi
for source_binary in \
  "$ROOT/ROS/src/bangboo_body/src/body_control_node.cpp:$BODY_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/ear_servo_control_node.cpp:$EAR_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/dm_motors_node.cpp:$MOTOR_EXEC" \
  "$ROOT/ROS/src/bangboo_body/src/raspi_audio_node.cpp:$AUDIO_EXEC" \
  "$ROOT/ROS/src/bangboo_body/scripts/hardware_event_collector.py:$EVENTS_EXEC"; do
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

if [[ "$MODE" == "hardware" ]]; then
  RT_HARD_LIMIT="$(ulimit -Hr)"
  if [[ "$RT_HARD_LIMIT" == "unlimited" || "$RT_HARD_LIMIT" -ge 80 ]]; then
    ulimit -Sr 80
  else
    echo "实时优先级硬上限为 $RT_HARD_LIMIT，无法应用 FIFO 80/79/75/60 和 RR 40/35/18。" >&2
    echo "请执行 sudo ./deploy/install_boot_autostart.sh，注销并重新登录；" >&2
    echo "或通过 sudo systemctl start bangboo-autostart.service 启动。" >&2
    exit 1
  fi
fi

ROS_DAEMON_START_TIMEOUT_SECONDS=10
ROS_NODE_LIST_TIMEOUT_SECONDS=5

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
  # Ubuntu/Raspberry Pi desktop images commonly install Firefox as a snap.
  # System services use a minimal PATH, so resolve the stable snap launcher
  # explicitly instead of treating an omitted /snap/bin as a missing browser.
  if [[ -z "$firefox_bin" && -x /snap/bin/firefox ]]; then
    firefox_bin=/snap/bin/firefox
  fi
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
if [[ "$MODE" == "hardware" ]] && \
   pgrep -f '/(can_bridge_node|body_control_node|dm_motor_node|dm_motors_node)([[:space:]]|$)' \
     >/dev/null 2>&1; then
  echo "检测到已有 CAN/身体电机节点，拒绝启动重复的真机实例。" >&2
  echo "请先执行 ./stop_all.sh，并确认相关 ROS 节点已结束。" >&2
  exit 1
fi
if [[ "$MODE" == "hardware" ]] && \
   pgrep -f '/ear_servo_control_node([[:space:]]|$)' >/dev/null 2>&1; then
  echo "检测到耳朵舵机节点正在运行，拒绝启动重复的真机实例。" >&2
  echo "请先执行 ./stop_ears_test.sh 并确认 pgrep -af ear_servo_control_node 无输出。" >&2
  exit 1
fi
local_sensor_processes_running() {
  pgrep -f '/(camera_node|esp32_serial_node)([[:space:]]|$)' >/dev/null 2>&1
}

if local_sensor_processes_running; then
  echo "检测到本地camera或ESP32节点仍在运行，拒绝启动混合实例。" >&2
  echo "请先停止旧节点，并确认 pgrep -af 'camera_node|esp32_serial_node' 无输出。" >&2
  exit 1
fi
if [[ "$MODE" == "hardware" ]] && ! ip link show can0 2>/dev/null | grep -q "state UP"; then
  echo "can0 未处于 UP，拒绝启动真机输出" >&2; exit 1
fi
if [[ "$MODE" == "hardware" ]]; then
  if [[ ! -r "$CAN_RT_STATUS_FILE" ]]; then
    echo "CAN实时保护证据不存在，拒绝启动真机。" >&2
    echo "请重新安装并启动 bangboo-can0.service。" >&2
    exit 1
  fi
  CAN_USB_IRQ="$(awk -F= '$1 == "usb_irq" {print $2}' "$CAN_RT_STATUS_FILE")"
  SLCAND_PID="$(awk -F= '$1 == "slcand_pid" {print $2}' "$CAN_RT_STATUS_FILE")"
  STATUS_RT_CPU="$(awk -F= '$1 == "usb_irq_effective_cpu" {print $2}' "$CAN_RT_STATUS_FILE")"
  [[ -n "$STATUS_RT_CPU" ]] || \
    STATUS_RT_CPU="$(awk -F= '$1 == "usb_irq_affinity" {print $2}' "$CAN_RT_STATUS_FILE")"
  LIVE_IRQ_CPU="$(awk -v irq="${CAN_USB_IRQ}:" -v count="$CPU_COUNT" '
    $1 == irq {
      selected = -1
      maximum = -1
      for (cpu = 0; cpu < count; ++cpu) {
        value = $(cpu + 2) + 0
        if (value > maximum) {maximum = value; selected = cpu}
      }
      print selected
      exit
    }
  ' /proc/interrupts)"
  LIVE_SLCAND_CPU="$(awk '/^Cpus_allowed_list:/ {print $2}' \
    "/proc/$SLCAND_PID/status" 2>/dev/null || true)"
  LIVE_SLCAND_COMM="$(tr -d '[:space:]' < "/proc/$SLCAND_PID/comm" 2>/dev/null || true)"
  LIVE_SLCAND_SCHED="$(ps -o cls=,rtprio= -p "$SLCAND_PID" 2>/dev/null | awk 'NF {print $1 ":" $2}')"
  if [[ "$STATUS_RT_CPU" != "$CAN_RT_CPU" || "$LIVE_IRQ_CPU" != "$CAN_RT_CPU" || \
        "$LIVE_SLCAND_CPU" != "$CAN_RT_CPU" || "$LIVE_SLCAND_COMM" != "slcand" || \
        "$LIVE_SLCAND_SCHED" != "FF:75" ]]; then
    echo "CANable USB/SLCAN实时保护失效，拒绝启动真机。" >&2
    echo "expected_cpu=$CAN_RT_CPU irq_cpu=$LIVE_IRQ_CPU slcand_cpu=$LIVE_SLCAND_CPU "\
"slcand_comm=$LIVE_SLCAND_COMM slcand_sched=$LIVE_SLCAND_SCHED" >&2
    exit 1
  fi
  cp "$CAN_RT_STATUS_FILE" "$ROOT/runtime/logs/can-realtime-transport.log"
  if [[ ! -r "$EAR_USB_RT_STATUS_FILE" ]]; then
    echo "耳朵USB IRQ分核证据不存在，拒绝启动真机。" >&2
    echo "请执行 sudo ./deploy/install_boot_autostart.sh 后重启 bangboo-can0.service。" >&2
    exit 1
  fi
  EAR_USB_REQUESTED_CPU="$(awk -F= '$1 == "requested_cpu" {print $2}' \
    "$EAR_USB_RT_STATUS_FILE")"
  EAR_USB_ALLOWED_CPUS="$(awk -F= '$1 == "usb_irq_allowed_cpus" {print $2}' \
    "$EAR_USB_RT_STATUS_FILE")"
  EAR_USB_AFFINITY_MODE="$(awk -F= '$1 == "usb_irq_affinity_mode" {print $2}' \
    "$EAR_USB_RT_STATUS_FILE")"
  if [[ "$EAR_USB_REQUESTED_CPU" != "$EAR_RT_CPU" ]]; then
    echo "耳朵USB IRQ请求CPU不匹配: expected=$EAR_RT_CPU recorded=$EAR_USB_REQUESTED_CPU" >&2
    exit 1
  fi
  if [[ "$EAR_USB_AFFINITY_MODE" == "configured" && \
        "$EAR_USB_ALLOWED_CPUS" != "$EAR_RT_CPU" ]]; then
    echo "耳朵USB IRQ亲和性校验失败: expected=$EAR_RT_CPU allowed=$EAR_USB_ALLOWED_CPUS" >&2
    exit 1
  fi
  if [[ "$EAR_USB_AFFINITY_MODE" == "kernel-managed-unmovable" ]]; then
    echo "警告: RP1内核拒绝移动耳朵USB IRQ；控制线程仍固定CPU$EAR_RT_CPU，IRQ实际归属将在日志中保留。" >&2
  fi
  cp "$EAR_USB_RT_STATUS_FILE" "$ROOT/runtime/logs/ear-usb-realtime-transport.log"
fi

project_ros_process_pids() {
  local proc pid executable
  for proc in /proc/[0-9]*; do
    [[ -r "$proc/cmdline" ]] || continue
    executable=""
    IFS= read -r -d '' executable < "$proc/cmdline" || true
    case "$executable" in
      "$ROOT/ROS/install/"*|"$ROOT/ROS/build/"*|"$ROOT/install/"*|"$ROOT/build/"*)
        ;;
      *)
        continue
        ;;
    esac
    case "${executable##*/}" in
      dm_motors_node|body_control_node|ear_servo_control_node|raspi_audio_node|camera_node|esp32_serial_node|hardware_metrics_collector.py|hardware_event_collector.py)
        pid="${proc#/proc/}"
        [[ "$pid" != "$$" ]] && printf '%s\n' "$pid"
        ;;
    esac
  done
}

signal_project_ros_processes() {
  local signal="${1:-TERM}" pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    kill -"$signal" "$pid" 2>/dev/null || true
  done < <(project_ros_process_pids)
}

project_ros_processes_alive() {
  local pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    if kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  done < <(project_ros_process_pids)
  return 1
}

cleanup() {
  trap - EXIT INT TERM
  for pid_file in "$ROOT/runtime/pids"/*.pid; do
    [[ -f "$pid_file" ]] || continue
    pid="$(cat "$pid_file")"
    [[ "$pid" == "$$" ]] || kill -TERM "$pid" 2>/dev/null || true
  done
  # ros2 launch children may already be orphaned when launch exits or is killed.
  signal_project_ros_processes TERM
  for attempt in {1..30}; do
    alive=0
    for pid_file in "$ROOT/runtime/pids"/*.pid; do
      [[ -f "$pid_file" ]] || continue
      pid="$(cat "$pid_file")"
      [[ "$pid" == "$$" ]] || { kill -0 "$pid" 2>/dev/null && alive=1; }
    done
    project_ros_processes_alive && alive=1
    [[ "$alive" == 0 ]] && break
    sleep 0.1
  done
  for pid_file in "$ROOT/runtime/pids"/*.pid; do
    [[ -f "$pid_file" ]] || continue
    pid="$(cat "$pid_file")"
    [[ "$pid" == "$$" ]] || kill -KILL "$pid" 2>/dev/null || true
  done
  signal_project_ros_processes KILL
  wait || true
  find "$ROOT/runtime/pids" -maxdepth 1 -type f -name '*.pid' -delete
}
trap cleanup EXIT
trap 'echo "收到Ctrl+C，正在安全停止Bangboo。" >&2; exit 130' INT
trap 'echo "收到终止信号，正在安全停止Bangboo。" >&2; exit 143' TERM
echo $$ > "$ROOT/runtime/pids/launcher.pid"
AUDIO_DEVICE="${BANGBOO_AUDIO_DEVICE:-hw:CARD=MAX98357A,DEV=0}"
AUDIO_SERVICE_ACTIVE=false
START_AUDIO_NODE=true
if systemctl is-active --quiet bangboo-audio.service 2>/dev/null; then
  AUDIO_SERVICE_ACTIVE=true
  START_AUDIO_NODE=false
fi
if [[ "$MODE" == "hardware" ]]; then
  EAR_LATENCY_TIMESTAMP="$(date '+%Y%m%d-%H%M%S')"
  EAR_LATENCY_CSV="$ROOT/runtime/logs/ear-servo-full-latency-$EAR_LATENCY_TIMESTAMP.csv"
  FACE_ALIGNMENT_CSV="$ROOT/runtime/logs/face-alignment-full-load-$EAR_LATENCY_TIMESTAMP.csv"
  FACE_ALIGNMENT_SUMMARY="${FACE_ALIGNMENT_CSV%.csv}.summary.json"
  HARDWARE_EVENTS_DIR="$ROOT/runtime/logs/hardware-events-$EAR_LATENCY_TIMESTAMP"
  printf '%s\n' "$EAR_LATENCY_CSV" > \
    "$ROOT/runtime/logs/ear-servo-full-latency-latest.path"
  ln -sfn "${EAR_LATENCY_CSV##*/}" \
    "$ROOT/runtime/logs/ear-servo-full-latency-latest.csv"
  echo "耳朵真机时延记录已启用；正常停止后写入: $EAR_LATENCY_CSV"
  printf '%s\n' "$FACE_ALIGNMENT_CSV" > \
    "$ROOT/runtime/logs/face-alignment-full-load-latest.path"
  ln -sfn "${FACE_ALIGNMENT_CSV##*/}" \
    "$ROOT/runtime/logs/face-alignment-full-load-latest.csv"
  ln -sfn "${FACE_ALIGNMENT_SUMMARY##*/}" \
    "$ROOT/runtime/logs/face-alignment-full-load-latest.summary.json"
  export BANGBOO_FACE_ALIGNMENT_SHADOW=1
  export BANGBOO_FACE_ALIGNMENT_CSV="$FACE_ALIGNMENT_CSV"
  echo "人脸时序对齐影子解算已启用；正常停止后写入: $FACE_ALIGNMENT_CSV"
  printf '%s\n' "$HARDWARE_EVENTS_DIR" > \
    "$ROOT/runtime/logs/hardware-events-latest.path"
  ln -sfn "${HARDWARE_EVENTS_DIR##*/}" \
    "$ROOT/runtime/logs/hardware-events-latest"
  echo "低写盘硬件事件采集已启用；异常、摘要与事件CAN窗口将写入: $HARDWARE_EVENTS_DIR"
  echo "正在启动 ROS 2 discovery daemon。"
  if ! timeout "$ROS_DAEMON_START_TIMEOUT_SECONDS" ros2 daemon start \
      >"$ROOT/runtime/logs/ros-daemon.log" 2>&1; then
    echo "ROS 2 daemon 启动超时或失败；拒绝启动真机。" >&2
    cat "$ROOT/runtime/logs/ros-daemon.log" >&2 || true
    exit 1
  fi
  ros2 launch bangboo_body sitting_bangboo_hardware.launch.py \
    audio_device:="$AUDIO_DEVICE" start_audio_node:="$START_AUDIO_NODE" \
    can_realtime_cpu:="$CAN_RT_CPU" \
    ear_realtime_cpu:="$EAR_RT_CPU" audio_realtime_cpu:="$AUDIO_RT_CPU" \
    start_camera_node:=false start_esp32_node:=false \
    ear_latency_recording_enabled:=true \
    ear_latency_csv_path:="$EAR_LATENCY_CSV" \
    hardware_event_recording_enabled:=true \
    hardware_event_output_dir:="$HARDWARE_EVENTS_DIR" \
    >"$ROOT/runtime/logs/ros.log" 2>&1 &
  echo $! > "$ROOT/runtime/pids/ros.pid"

  # Audit scheduling as soon as the hardware worker threads exist. Keep this
  # evidence even when a later motor/ear homing safety check rejects startup.
  RT_PRIORITY_LOG="$ROOT/runtime/logs/thread-priorities.log"
  CAN_PROTECTION_LOG="$ROOT/runtime/logs/can-realtime-protection.log"
  RT_PRIORITY_READY=false
  for attempt in {1..50}; do
    ps -eLo pid=,tid=,psr=,cls=,rtprio=,comm=,args= > "$RT_PRIORITY_LOG"
    DM_RX_PID="$(awk '$4 == "FF" && $5 == 80 && $6 == "dm_can_rx" {print $1; exit}' \
      "$RT_PRIORITY_LOG")"
    DM_RX_TID="$(awk '$4 == "FF" && $5 == 80 && $6 == "dm_can_rx" {print $2; exit}' \
      "$RT_PRIORITY_LOG")"
    DM_CONTROL_TID="$(awk '$4 == "FF" && $5 == 79 && $6 == "dm_control" {print $2; exit}' \
      "$RT_PRIORITY_LOG")"
    EAR_CONTROL_PID="$(awk '$4 == "FF" && $5 == 60 && $6 == "ear_control" {print $1; exit}' \
      "$RT_PRIORITY_LOG")"
    EAR_CONTROL_TID="$(awk '$4 == "FF" && $5 == 60 && $6 == "ear_control" {print $2; exit}' \
      "$RT_PRIORITY_LOG")"
    AUDIO_PID="$(awk '$4 == "RR" && $5 == 18 && $6 == "bangboo-audio" {print $1; exit}' \
      "$RT_PRIORITY_LOG")"
    AUDIO_TID="$(awk '$4 == "RR" && $5 == 18 && $6 == "bangboo-audio" {print $2; exit}' \
      "$RT_PRIORITY_LOG")"
    DM_RX_ALLOWED="$(awk '/^Cpus_allowed_list:/ {print $2}' \
      "/proc/$DM_RX_PID/task/$DM_RX_TID/status" 2>/dev/null || true)"
    DM_CONTROL_ALLOWED="$(awk '/^Cpus_allowed_list:/ {print $2}' \
      "/proc/$DM_RX_PID/task/$DM_CONTROL_TID/status" 2>/dev/null || true)"
    EAR_CONTROL_ALLOWED="$(awk '/^Cpus_allowed_list:/ {print $2}' \
      "/proc/$EAR_CONTROL_PID/task/$EAR_CONTROL_TID/status" 2>/dev/null || true)"
    AUDIO_ALLOWED="$(awk '/^Cpus_allowed_list:/ {print $2}' \
      "/proc/$AUDIO_PID/task/$AUDIO_TID/status" 2>/dev/null || true)"
    DM_LOCKED_KIB="$(awk '/^VmLck:/ {print $2}' \
      "/proc/$DM_RX_PID/status" 2>/dev/null || true)"
    if awk '$4 == "FF" && $5 == 80 && $6 == "dm_can_rx" {found=1} END {exit !found}' \
        "$RT_PRIORITY_LOG" && \
       awk '$4 == "FF" && $5 == 79 && $6 == "dm_control" {found=1} END {exit !found}' \
        "$RT_PRIORITY_LOG" && \
       awk '$4 == "FF" && $5 == 75 && $6 == "slcand" {found=1} END {exit !found}' \
        "$RT_PRIORITY_LOG" && \
       awk '$4 == "FF" && $5 == 60 && $6 == "ear_control" {found=1} END {exit !found}' \
        "$RT_PRIORITY_LOG" && \
       awk '$4 == "RR" && $5 == 18 && $6 == "bangboo-audio" {found=1} END {exit !found}' \
        "$RT_PRIORITY_LOG" && \
       [[ "$DM_RX_ALLOWED" == "$CAN_RT_CPU" ]] && \
       [[ "$DM_CONTROL_ALLOWED" == "$CAN_RT_CPU" ]] && \
       [[ "$EAR_CONTROL_ALLOWED" == "$EAR_RT_CPU" ]] && \
       [[ "$AUDIO_ALLOWED" == "$AUDIO_RT_CPU" ]] && \
       [[ "${DM_LOCKED_KIB:-0}" -gt 0 ]]; then
      RT_PRIORITY_READY=true
      break
    fi
    sleep 0.1
  done
  grep -E 'dm_can_rx|dm_control|slcand|ear_control|bangboo-audio' \
    "$RT_PRIORITY_LOG" > "$ROOT/runtime/logs/realtime-threads.log" || true
  {
    cat "$ROOT/runtime/logs/can-realtime-transport.log"
    echo "dm_pid=$DM_RX_PID"
    echo "dm_rx_tid=$DM_RX_TID"
    echo "dm_rx_allowed_cpu=$DM_RX_ALLOWED"
    echo "dm_control_tid=$DM_CONTROL_TID"
    echo "dm_control_allowed_cpu=$DM_CONTROL_ALLOWED"
    echo "ear_control_tid=$EAR_CONTROL_TID"
    echo "ear_control_allowed_cpu=$EAR_CONTROL_ALLOWED"
    echo "audio_tid=$AUDIO_TID"
    echo "audio_allowed_cpu=$AUDIO_ALLOWED"
    echo "dm_locked_kib=${DM_LOCKED_KIB:-0}"
  } > "$CAN_PROTECTION_LOG"
  if [[ "$RT_PRIORITY_READY" != true ]]; then
    echo "实时保护未达到 CAN FIFO80/79/75@CPU$CAN_RT_CPU、"\
"耳朵FIFO60@CPU$EAR_RT_CPU、音频RR18@CPU$AUDIO_RT_CPU及内存锁定；拒绝继续真机运行。" >&2
    echo "线程审计: $RT_PRIORITY_LOG" >&2
    cat "$ROOT/runtime/logs/realtime-threads.log" >&2
    cat "$CAN_PROTECTION_LOG" >&2
    exit 1
  fi
fi
AGENT_ARGS=(--physical-simulation --no-camera)
if [[ "$MODE" == "hardware" ]]; then
  AGENT_ARGS=(--enable-hardware --physical-gpio --physical-simulation)
fi
"$ROOT/Agent/start.sh" "${AGENT_ARGS[@]}" >"$ROOT/runtime/logs/agent.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/agent.pid"
if [[ "$MODE" == "hardware" ]]; then
  AGENT_RT_READY=false
  for attempt in {1..100}; do
    ps -eLo pid=,tid=,psr=,cls=,rtprio=,comm=,args= \
      > "$ROOT/runtime/logs/thread-priorities-with-agent.log"
    EAR_OUTPUT_PID="$(awk '$4 == "RR" && $5 == 40 && $6 == "ear-output" {print $1; exit}' \
      "$ROOT/runtime/logs/thread-priorities-with-agent.log")"
    EAR_OUTPUT_TID="$(awk '$4 == "RR" && $5 == 40 && $6 == "ear-output" {print $2; exit}' \
      "$ROOT/runtime/logs/thread-priorities-with-agent.log")"
    EAR_OUTPUT_ALLOWED="$(awk '/^Cpus_allowed_list:/ {print $2}' \
      "/proc/$EAR_OUTPUT_PID/task/$EAR_OUTPUT_TID/status" 2>/dev/null || true)"
    if [[ "$EAR_OUTPUT_ALLOWED" == "$AGENT_RT_CPU" ]]; then
      AGENT_RT_READY=true
      break
    fi
    sleep 0.1
  done
  if [[ "$AGENT_RT_READY" != true ]]; then
    echo "Agent ear-output未达到RR40@CPU$AGENT_RT_CPU，拒绝继续真机运行。" >&2
    tail -n 60 "$ROOT/runtime/logs/agent.log" >&2 || true
    exit 1
  fi
fi
SIMULATION_AUDIO_ARGS=(--audio-device "$AUDIO_DEVICE")
if [[ "$MODE" == "hardware" || "$AUDIO_SERVICE_ACTIVE" == true ]]; then
  SIMULATION_AUDIO_ARGS=(--no-host-audio)
fi
VISION_API="${BANGBOO_VISION_API:-http://192.168.50.1:8878}"
"$ROOT/仿真/start.sh" --host 0.0.0.0 --no-browser "${SIMULATION_AUDIO_ARGS[@]}" \
  --vision-api "$VISION_API" \
  >"$ROOT/runtime/logs/simulation.log" 2>&1 &
echo $! > "$ROOT/runtime/pids/simulation.pid"
start_expression_browser

STARTUP_READY=false
CURRENT_NODES=""
echo "正在进行启动自检：等待Agent健康、ROS节点以及身体/耳朵归中。"
for attempt in {1..400}; do
  [[ -f "$ROOT/runtime/pids/agent.pid" ]] || break
  [[ -f "$ROOT/runtime/pids/simulation.pid" ]] || break
  kill -0 "$(cat "$ROOT/runtime/pids/agent.pid")" 2>/dev/null || break
  kill -0 "$(cat "$ROOT/runtime/pids/simulation.pid")" 2>/dev/null || break
  if curl --fail --silent --max-time 0.5 --output /dev/null \
      http://127.0.0.1:8878/healthz; then
    if [[ "$MODE" != "hardware" ]]; then
      STARTUP_READY=true
      break
    fi
    if grep -Eq 'servo control stopped:|mode=ERROR|fault is latched' \
        "$ROOT/runtime/logs/ros.log" 2>/dev/null; then
      echo "耳朵控制器在启动回中期间进入故障状态。" >&2
      break
    fi
    CURRENT_NODES="$(timeout "$ROS_NODE_LIST_TIMEOUT_SECONDS" ros2 node list \
      2>"$ROOT/runtime/logs/ros-node-list-error.log" || true)"
    printf '%s\n' "$CURRENT_NODES" > "$ROOT/runtime/logs/ros-node-list.log"
    if grep -qx /dm_motors_node <<<"$CURRENT_NODES" && \
       grep -qx /ear_servo_control_node <<<"$CURRENT_NODES" && \
       grep -qx /body_control_node <<<"$CURRENT_NODES" && \
       grep -qx /bangboo_agent_physical_output <<<"$CURRENT_NODES" && \
       ! local_sensor_processes_running && \
       grep -Fq 'startup neutral actually reached and settled' \
         "$ROOT/runtime/logs/ros.log" && \
       grep -Fq 'synchronized ear neutral settled' \
         "$ROOT/runtime/logs/ros.log"; then
      STARTUP_READY=true
      break
    fi
  fi
  sleep 0.1
done
if [[ "$STARTUP_READY" != true ]]; then
  echo "Bangboo启动自检失败；正在安全停止，检查 $ROOT/runtime/logs。" >&2
  if [[ "$MODE" == "hardware" && -f "$ROOT/runtime/logs/ros.log" ]]; then
    grep -E 'startup neutral|ear neutral|startup_home|servo control stopped|mode=ERROR|fault is latched' \
      "$ROOT/runtime/logs/ros.log" | tail -n 30 >&2 || true
    if [[ -s "$ROOT/runtime/logs/ros-node-list-error.log" ]]; then
      echo "最后一次 ROS 节点查询错误：" >&2
      tail -n 20 "$ROOT/runtime/logs/ros-node-list-error.log" >&2
    fi
    if [[ -s "$ROOT/runtime/logs/ros-node-list.log" ]]; then
      echo "最后一次 ROS 节点快照：" >&2
      cat "$ROOT/runtime/logs/ros-node-list.log" >&2
    fi
  fi
  exit 1
fi

IP_ADDR="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "Bangboo 已启动（模式: $MODE）"
echo "本机页面: http://127.0.0.1:8890"
echo "纯表情页: $EXPRESSION_URL"
[[ -n "$IP_ADDR" ]] && echo "远程页面: http://$IP_ADDR:8890"
echo "日志目录: $ROOT/runtime/logs"
echo "Pi到Orin视频: H.264 + MPEG-TS + UDP -> 192.168.50.1:5000（640x480@20, pkt_size=1316）"
echo "Orin视觉回传: POST /api/v1/perception/vision（Agent仅监听127.0.0.1:8878，供SSH隧道访问）"
echo "仿真视频上源: $VISION_API/api/v1/vision-stream（断流时回退vision-frame）"
echo "本地camera_node和esp32_serial_node: 已关闭"
if [[ -n "${BANGBOO_AUDIO_TOKEN:-}" ]]; then
  echo "远程语音接收: 192.168.50.2:8879（Token 已加载）"
else
  echo "远程语音接收: 192.168.50.2:8879（Token 未配置）"
fi
if [[ "$AUDIO_SERVICE_ACTIVE" == true ]]; then
  echo "动作音频输出: $AUDIO_DEVICE（由 bangboo-audio.service 独占）"
elif [[ "$MODE" == "hardware" ]]; then
  echo "动作音频输出: $AUDIO_DEVICE（由 raspi_audio_node 独占）"
else
  echo "动作音频输出: $AUDIO_DEVICE（网页仿真播放器）"
fi
if [[ "$MODE" == "hardware" ]]; then
  echo "触觉输入: 树莓派 BCM GPIO（头部右侧为 GPIO27）"
  echo "实时保护: CAN FIFO80/79/75@CPU$CAN_RT_CPU；耳朵FIFO60@CPU$EAR_RT_CPU；Agent RR40@CPU$AGENT_RT_CPU；音频RR18@CPU$AUDIO_RT_CPU"
  echo "physical-output将在动作预热完成后自动进入RR35@CPU$AGENT_RT_CPU。"
  echo "CAN实时审计: $ROOT/runtime/logs/can-realtime-protection.log"
  echo "耳朵时延CSV（执行 ./stop_all.sh 后落盘）: $EAR_LATENCY_CSV"
  echo "耳朵时延CSV固定入口: $ROOT/runtime/logs/ear-servo-full-latency-latest.csv"
  echo "人脸对齐影子CSV固定入口: $ROOT/runtime/logs/face-alignment-full-load-latest.csv"
  echo "实时线程审计: $ROOT/runtime/logs/realtime-threads.log"
else
  echo "触觉输入: 网页仿真"
fi
wait
