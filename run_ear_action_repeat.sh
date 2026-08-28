#!/usr/bin/env bash
# Isolated production ear-action repetition with ROS bag and controller timing capture.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-M2U0I1E1}"
REPETITIONS="${2:-20}"
LOOP_COUNT="${3:-1}"
TRAJECTORY_MODE="${4:-config}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="$ROOT/runtime/logs/ear-action-${ACTION}-${TRAJECTORY_MODE}-${TIMESTAMP}"
RECORDER_PID=""
EAR_STARTED=0

if ! [[ "$ACTION" =~ ^M[1-4]U[01]I[01]E[01]$ ]]; then
  echo "用法：$0 [动作码，默认M2U0I1E1] [重复次数，默认20] [每轮loop次数，默认1]" >&2
  exit 2
fi
if ! [[ "$REPETITIONS" =~ ^[1-9][0-9]*$ ]] || ((REPETITIONS > 100)); then
  echo "重复次数必须是1..100。" >&2
  exit 2
fi
if ! [[ "$LOOP_COUNT" =~ ^[1-9][0-9]*$ ]] || ((LOOP_COUNT > 20)); then
  echo "每轮loop次数必须是1..20。" >&2
  exit 2
fi
if [[ "$TRAJECTORY_MODE" != "config" && "$TRAJECTORY_MODE" != "hermite" &&
  "$TRAJECTORY_MODE" != "linear" ]]
then
  echo "轨迹模式必须是config、hermite或linear。" >&2
  echo "用法：$0 [动作码] [重复次数] [每轮loop次数] [config|hermite|linear]" >&2
  exit 2
fi
if pgrep -f '/ear_servo_control_node' >/dev/null 2>&1; then
  echo "检测到耳朵控制节点，拒绝启动重复串口所有者。" >&2
  echo "请先执行 ./stop_all.sh 或 ./stop_ears_test.sh。" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
if [[ -e /tmp/ear_servo_latency.csv ]]; then
  mv /tmp/ear_servo_latency.csv "$OUTPUT_DIR/previous-ear-servo-latency.csv"
fi

set +u
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$ROOT/ROS/install/setup.bash"
set -u
export PYTHONPATH="$ROOT/Agent/src${PYTHONPATH:+:$PYTHONPATH}"

cleanup() {
  local saved_status=$?
  if [[ -n "$RECORDER_PID" ]] && kill -0 "$RECORDER_PID" 2>/dev/null; then
    kill -TERM "$RECORDER_PID" 2>/dev/null || true
    wait "$RECORDER_PID" 2>/dev/null || true
  fi
  if ((EAR_STARTED)); then
    "$ROOT/stop_ears_test.sh" >/dev/null 2>&1 || true
  fi
  return "$saved_status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "隔离耳朵动作测试：action=$ACTION repetitions=$REPETITIONS loops=$LOOP_COUNT trajectory=$TRAJECTORY_MODE"
echo "每轮按生产轨迹执行 entry -> loop($LOOP_COUNT次) -> exit，然后回中。"
echo "Ctrl+C会先尝试回中、发送三次off并停止隔离节点。"

"$ROOT/start_ears_test.sh"
EAR_STARTED=1

for attempt in {1..100}; do
  if timeout 1 ros2 topic type /ear_servo/test_status 2>/dev/null | grep -q .; then
    break
  fi
  sleep 0.1
done
if ! timeout 2 ros2 topic type /ear_servo/test_status 2>/dev/null | grep -q .; then
  echo "未检测到/ear_servo/test_status；查看 runtime/logs/ears-test.log" >&2
  exit 1
fi

ps -eLo pid,tid,psr,comm,cls,rtprio,args >"$OUTPUT_DIR/thread-priorities.txt"
cp "$ROOT/Agent/config/agent.toml" "$OUTPUT_DIR/agent.toml"
cp "$ROOT/ROS/src/bangboo_body/config/ear_servo_control.yaml" \
  "$OUTPUT_DIR/ear_servo_control.yaml"

RECORDER_LOG="$OUTPUT_DIR/recorder.log"
nice -n 10 ionice -c 3 ros2 bag record \
  --storage mcap \
  --storage-preset-profile fastwrite \
  --max-cache-size 16777216 \
  --disable-keyboard-controls \
  --include-unpublished-topics \
  --polling-interval 100 \
  --output "$OUTPUT_DIR/bag" \
  --topics /ear_servo/test_target /ear_servo/test_command /ear_servo/test_status \
  >"$RECORDER_LOG" 2>&1 &
RECORDER_PID=$!

recorder_ready() {
  grep -Fq "Subscribed to topic '/ear_servo/test_target'" "$RECORDER_LOG" &&
    grep -Fq "Subscribed to topic '/ear_servo/test_command'" "$RECORDER_LOG" &&
    grep -Fq "Subscribed to topic '/ear_servo/test_status'" "$RECORDER_LOG"
}

for attempt in {1..150}; do
  if recorder_ready; then
    break
  fi
  if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
    echo "rosbag提前退出；查看$RECORDER_LOG" >&2
    exit 1
  fi
  sleep 0.1
done
if ! recorder_ready; then
  echo "15秒内未完成三个耳朵测试话题订阅" >&2
  exit 1
fi

set +e
python3 "$ROOT/ROS/src/bangboo_body/scripts/ear_servo_action_repeat.py" \
  --config "$ROOT/Agent/config/agent.toml" \
  --output-dir "$OUTPUT_DIR/action-repeat" \
  --action "$ACTION" \
  --repetitions "$REPETITIONS" \
  --loop-count "$LOOP_COUNT" \
  --trajectory-mode "$TRAJECTORY_MODE" \
  2>&1 | tee "$OUTPUT_DIR/action-repeat.log"
TEST_STATUS=${PIPESTATUS[0]}
set -e

kill -TERM "$RECORDER_PID" 2>/dev/null || true
set +e
wait "$RECORDER_PID"
RECORDER_STATUS=$?
set -e
RECORDER_PID=""
ros2 bag info "$OUTPUT_DIR/bag" >"$OUTPUT_DIR/bag-info.txt"
if [[ "$RECORDER_STATUS" -ne 0 && "$RECORDER_STATUS" -ne 124 &&
  "$RECORDER_STATUS" -ne 130 ]]
then
  echo "rosbag异常退出：status=$RECORDER_STATUS；查看$RECORDER_LOG" >&2
  exit 1
fi
if ! grep -q '/ear_servo/test_status' "$OUTPUT_DIR/bag-info.txt" ||
  ! grep -q '/ear_servo/test_target' "$OUTPUT_DIR/bag-info.txt"
then
  echo "录包失败：bag缺少耳朵状态或目标话题" >&2
  exit 1
fi

"$ROOT/stop_ears_test.sh"
EAR_STARTED=0
if [[ ! -s /tmp/ear_servo_latency.csv ]]; then
  echo "控制节点未写出/tmp/ear_servo_latency.csv" >&2
  exit 1
fi
mv /tmp/ear_servo_latency.csv "$OUTPUT_DIR/control-cycle-latency.csv"
python3 "$ROOT/ROS/src/bangboo_body/scripts/analyze_ear_servo_latency.py" \
  "$OUTPUT_DIR/control-cycle-latency.csv" \
  >"$OUTPUT_DIR/control-cycle-summary.txt"

if ((TEST_STATUS != 0)); then
  echo "动作测试未通过：status=$TEST_STATUS；已保存现有日志：$OUTPUT_DIR" >&2
  exit "$TEST_STATUS"
fi

echo "完成：$OUTPUT_DIR"
echo "动作/跟踪/电流摘要：$OUTPUT_DIR/action-repeat/summary.json"
echo "50Hz目标：$OUTPUT_DIR/action-repeat/targets.csv"
echo "实际反馈：$OUTPUT_DIR/action-repeat/status.csv"
echo "控制周期摘要：$OUTPUT_DIR/control-cycle-summary.txt"
echo "ROS bag：$OUTPUT_DIR/bag"
