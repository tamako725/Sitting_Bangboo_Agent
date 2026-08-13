#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TIMEOUT_SELECTION="${1:-all}"
NORMAL_CYCLES="${2:-1000}"
REPETITIONS="${3:-50}"
RESULT_DIR="$ROOT/runtime/logs"
PORT="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00"
EXECUTABLE="$ROOT/ROS/install/bangboo_body/lib/bangboo_body/ear_servo_timeout_test"

case "$TIMEOUT_SELECTION" in
  all) TIMEOUTS=(8 10 15) ;;
  8|10|15) TIMEOUTS=("$TIMEOUT_SELECTION") ;;
  *)
    echo "用法：$0 [all|8|10|15] [正常读取周期数] [连续超时重复组数]" >&2
    exit 2
    ;;
esac

if pgrep -f '/ear_servo_control_node' >/dev/null 2>&1; then
  echo "检测到耳朵控制节点正在运行，拒绝抢占同一串口。" >&2
  echo "请先执行 ./stop_ears_test.sh，并确认 pgrep -af ear_servo_control_node 无输出。" >&2
  exit 1
fi

if [[ ! -x "$EXECUTABLE" ]]; then
  echo "未找到C++测试程序：$EXECUTABLE" >&2
  echo "请先执行：cd $ROOT/ROS && colcon build --packages-select bangboo_body --symlink-install" >&2
  exit 1
fi

mkdir -p "$RESULT_DIR"
timestamp="$(date +%Y%m%d-%H%M%S)"

echo "即将按顺序执行C++力矩关闭通信测试：${TIMEOUTS[*]} ms"
echo "  真实舵机ID：3、2、0、1；注入缺失ID：253"
echo "  控制周期：20 ms"
echo "  每档正常读取：$NORMAL_CYCLES 周期"
echo "  每档连续超时：1、2、5次；每种重复 $REPETITIONS 组"
echo "每个超时档位开始和退出时都会逐ID失能力矩并回读校验。"

for timeout_ms in "${TIMEOUTS[@]}"; do
  result_csv="$RESULT_DIR/ear-servo-cpp-timeout-${timeout_ms}ms-$timestamp.csv"
  result_log="$RESULT_DIR/ear-servo-cpp-timeout-${timeout_ms}ms-$timestamp.log"
  echo
  echo "===== 开始 ${timeout_ms} ms 超时测试 ====="
  "$EXECUTABLE" \
    --port "$PORT" \
    --timeout-ms "$timeout_ms" \
    --period-ms 20 \
    --normal-cycles "$NORMAL_CYCLES" \
    --repetitions "$REPETITIONS" \
    --missing-id 253 \
    --csv "$result_csv" 2>&1 | tee "$result_log"
  echo "${timeout_ms} ms逐周期CSV：$result_csv"
  echo "${timeout_ms} ms汇总日志：$result_log"
done
