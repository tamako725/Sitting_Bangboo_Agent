#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
PID_DIR="$ROOT/runtime/pids"

# Disable and stop all known standalone Agent units as well as PID-tracked launcher
# children, keeping this script as the single shutdown entry point. The
# real-hardware unit is commonly transient, so it is stopped when active but
# only persistent/enabled units are passed to `disable`.
stop_standalone_agent_units() {
  local unit unit_file_state active_state attempt

  for unit in bangboo-agent.service bangboo-agent-real.service bangboo-agent-session.service; do
    unit_file_state="$(systemctl --user is-enabled "$unit" 2>/dev/null || true)"
    if [[ "$unit_file_state" == "enabled" || "$unit_file_state" == "enabled-runtime" ]]; then
      systemctl --user disable "$unit"
    fi
    active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
    if [[ "$active_state" == "active" || "$active_state" == "activating" || \
          "$active_state" == "deactivating" || "$active_state" == "reloading" ]]; then
      systemctl --user stop --no-block "$unit" || true
      for attempt in {1..50}; do
        active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
        if [[ "$active_state" != "active" && "$active_state" != "activating" && \
              "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
          break
        fi
        sleep 0.1
      done
      active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
      if [[ "$active_state" == "active" || "$active_state" == "activating" || \
            "$active_state" == "deactivating" || "$active_state" == "reloading" ]]; then
        echo "$unit 在5秒内未停止，正在清理其残留进程。" >&2
        systemctl --user kill --kill-whom=all --signal=SIGKILL "$unit" \
          2>/dev/null || true
        for attempt in {1..20}; do
          active_state="$(systemctl --user show "$unit" -p ActiveState --value 2>/dev/null || true)"
          if [[ "$active_state" != "active" && "$active_state" != "activating" && \
                "$active_state" != "deactivating" && "$active_state" != "reloading" ]]; then
            break
          fi
          sleep 0.1
        done
      fi
    fi
    systemctl --user reset-failed "$unit" 2>/dev/null || true
  done
}

stop_standalone_agent_units

# PID files only cover children created by start_all.sh. A directly launched
# Agent still publishes a strongly validated instance record; use it as a
# workspace-scoped fallback instead of a broad process-name kill.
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
  if [[ -r "$PID_DIR/agent.pid" ]]; then
    managed_pid="$(sed -n '1p' "$PID_DIR/agent.pid")"
  fi
  [[ "$pid" == "$managed_pid" ]] && return 0
  echo "正在停止未由 PID 文件纳管的项目 Agent pid=$pid。"
  kill -TERM "$pid" 2>/dev/null || true
  for attempt in {1..50}; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  echo "项目 Agent pid=$pid 在5秒内未停止，正在强制清理。" >&2
  kill -KILL "$pid" 2>/dev/null || true
}

stop_unmanaged_project_agent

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

force_project_ros_cleanup() {
  local attempt
  trap - EXIT INT TERM
  signal_project_ros_processes TERM
  for attempt in {1..20}; do
    if ! project_ros_processes_alive; then
      return 0
    fi
    sleep 0.1
  done
  signal_project_ros_processes KILL
}

# Even if a bounded ros2 CLI call is interrupted or the script exits early,
# project-owned hardware nodes must not be left behind as PID-1 orphans.
trap 'exit 130' INT TERM
trap force_project_ros_cleanup EXIT

stop_project_audio_players() {
  local signal="${1:-TERM}"
  local pid command
  while read -r pid; do
    [[ -n "$pid" && -r "/proc/$pid/cmdline" ]] || continue
    command="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
    [[ "$command" == *"gst-play-1.0"* && "$command" == *"$ROOT/动作集/"* ]] || continue
    kill -"$signal" "$pid" 2>/dev/null || true
  done < <(pgrep -x gst-play-1.0 2>/dev/null || true)
}

# Clear the simulator's pending/current action audio before stopping processes.
if timeout 1 ros2 topic info /esp32/speaker_command >/dev/null 2>&1; then
  for attempt in 1 2 3; do
    timeout 3 ros2 topic pub --once /esp32/speaker_command \
      std_msgs/msg/String "{data: 'stop'}" >/dev/null 2>&1 || true
  done
fi
stop_project_audio_players TERM
# Disable both the formal hardware ear topic and any isolated test instance first.
if timeout 1 ros2 topic info /ear_servo/command >/dev/null 2>&1; then
  for attempt in 1 2 3; do
    timeout 3 ros2 topic pub --once /ear_servo/command \
      std_msgs/msg/String "{data: 'off'}" >/dev/null 2>&1 || true
  done
fi
"$ROOT/stop_ears_test.sh" || true
"$ROOT/stop_can_zero.sh" || true
# ros2 launch children can survive as PID-1 orphans after a failed startup.
# Match only executables from this project so stop_all remains workspace-scoped.
signal_project_ros_processes TERM
for name in expression_browser simulation agent ros launcher; do
  file="$PID_DIR/$name.pid"; [[ -f "$file" ]] || continue
  kill -TERM "$(cat "$file")" 2>/dev/null || true
done
for attempt in {1..30}; do
  alive=0
  for file in "$PID_DIR"/*.pid; do
    [[ -f "$file" ]] || continue
    kill -0 "$(cat "$file")" 2>/dev/null && alive=1
  done
  project_ros_processes_alive && alive=1
  [[ "$alive" == 0 ]] && break; sleep 0.1
done
for file in "$PID_DIR"/*.pid; do
  [[ -f "$file" ]] || continue
  kill -KILL "$(cat "$file")" 2>/dev/null || true
done
signal_project_ros_processes KILL
stop_project_audio_players KILL
find "$PID_DIR" -maxdepth 1 -type f -name '*.pid' -delete 2>/dev/null || true
trap - EXIT INT TERM
echo "Bangboo ROS、Agent、Firefox 表情页、网页仿真和动作音频已关闭。can0与Pi到Orin视频推流保持运行。"
