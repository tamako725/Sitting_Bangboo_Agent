#!/usr/bin/env bash
# Isolated four-axis step response + ROS bag + in-controller timing capture.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STEPS="${1:-20}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="$ROOT/runtime/logs/ear-servo-step-$TIMESTAMP"
RECORDER_PID=""
EAR_STARTED=0

if ! [[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || ((STEPS > 1000)); then
  echo "用法：$0 [阶跃次数，默认20]" >&2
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
cp "$ROOT/ROS/src/bangboo_body/config/ear_servo_control.yaml" \
  "$OUTPUT_DIR/ear_servo_control.yaml"

RECORDER_LOG="$OUTPUT_DIR/recorder.log"
nice -n 10 ionice -c 3 ros2 bag record \
  --storage mcap \
  --storage-preset-profile fastwrite \
  --max-cache-size 16777216 \
  --disable-keyboard-controls \
  --polling-interval 100 \
  --output "$OUTPUT_DIR/bag" \
  --topics /ear_servo/test_target /ear_servo/test_command /ear_servo/test_status \
  >"$RECORDER_LOG" 2>&1 &
RECORDER_PID=$!

for attempt in {1..150}; do
  if grep -q 'All requested topics are subscribed' "$RECORDER_LOG"; then
    break
  fi
  if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
    echo "rosbag提前退出；查看$RECORDER_LOG" >&2
    exit 1
  fi
  sleep 0.1
done
if ! grep -q 'All requested topics are subscribed' "$RECORDER_LOG"; then
  echo "15秒内未完成三个耳朵测试话题订阅" >&2
  exit 1
fi

python3 "$ROOT/ROS/src/bangboo_body/scripts/ear_servo_step_response.py" \
  --output-dir "$OUTPUT_DIR/step-response" \
  --steps "$STEPS" \
  2>&1 | tee "$OUTPUT_DIR/step-response.log"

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
if ! grep -q '/ear_servo/test_status' "$OUTPUT_DIR/bag-info.txt"; then
  echo "录包失败：bag中没有/ear_servo/test_status" >&2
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

echo "完成：$OUTPUT_DIR"
echo "到位/同步摘要：$OUTPUT_DIR/step-response/summary.json"
echo "控制周期摘要：$OUTPUT_DIR/control-cycle-summary.txt"
echo "ROS bag：$OUTPUT_DIR/bag"
