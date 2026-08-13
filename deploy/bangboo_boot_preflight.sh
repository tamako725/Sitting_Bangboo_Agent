#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CAN_PORT="/dev/serial/by-id/usb-Openlight_Labs_CANable2_b158aa7_github.com_normaldotcom_canable2.git_209433743630-if00"
EAR_PORT="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00"

fail() {
  echo "Bangboo开机预检失败: $*" >&2
  exit 1
}

[[ -x "$ROOT/start_all.sh" ]] || fail "缺少可执行的start_all.sh"
[[ -x "$ROOT/stop_all.sh" ]] || fail "缺少可执行的stop_all.sh"
[[ -e "$CAN_PORT" ]] || fail "未找到CANable2: $CAN_PORT"
[[ -e "$EAR_PORT" ]] || fail "未找到耳朵信号板: $EAR_PORT"
[[ -x /snap/bin/firefox || -x /usr/bin/firefox ]] || fail "未找到Firefox浏览器"
[[ -r "$HOME/.config/bangboo-agent/vision.env" ]] || \
  fail "缺少视觉配置: $HOME/.config/bangboo-agent/vision.env"
[[ -r "$HOME/.config/bangboo/audio.env" ]] || \
  echo "警告: 缺少远程语音配置 $HOME/.config/bangboo/audio.env" >&2

ip link show can0 2>/dev/null | grep -q "state UP" || fail "can0未处于UP状态"

bash -n "$ROOT/start_all.sh"
bash -n "$ROOT/stop_all.sh"

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u

EXPECTED_PREFIX="$ROOT/ROS/install/bangboo_body"
RESOLVED_PREFIX="$(ros2 pkg prefix bangboo_body 2>/dev/null || true)"
[[ "$RESOLVED_PREFIX" == "$EXPECTED_PREFIX" ]] || \
  fail "bangboo_body工作区错误: actual=$RESOLVED_PREFIX expected=$EXPECTED_PREFIX"

for executable in dm_motors_node body_control_node ear_servo_control_node raspi_audio_node; do
  [[ -x "$RESOLVED_PREFIX/lib/bangboo_body/$executable" ]] || \
    fail "缺少ROS可执行文件: $executable"
done

echo "Bangboo开机预检通过: can0、USB设备、配置和ROS构建均已就绪。"
