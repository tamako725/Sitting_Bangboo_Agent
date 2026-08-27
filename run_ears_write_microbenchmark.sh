#!/usr/bin/env bash
# Compare four acknowledged writes with one no-reply SYNC WRITE, torque disabled.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00"
ITERATIONS="${1:-1000}"
SCRIPT="$ROOT/ROS/src/bangboo_body/scripts/ear_servo_write_microbenchmark.py"

if ! [[ "$ITERATIONS" =~ ^[1-9][0-9]*$ ]] || ((ITERATIONS > 100000)); then
  echo "用法：$0 [每种模式轮数，默认1000]" >&2
  exit 2
fi
if pgrep -f '/ear_servo_control_node' >/dev/null 2>&1; then
  echo "检测到耳朵控制节点，拒绝抢占同一串口。" >&2
  echo "请先执行 ./stop_all.sh 或 ./stop_ears_test.sh，再确认节点已退出。" >&2
  exit 1
fi
if [[ ! -r "$PORT" || ! -w "$PORT" ]]; then
  echo "耳朵串口不存在或不可读写：$PORT" >&2
  exit 1
fi

mkdir -p "$ROOT/runtime/logs"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="$ROOT/runtime/logs/ear-servo-write-microbenchmark-$TIMESTAMP"
mkdir "$OUTPUT_DIR"

echo "即将执行安全通信微基准："
echo "  舵机ID: 3,2,0,1"
echo "  每种模式: $ITERATIONS 轮，AB/BA交替"
echo "  模式A: 四次WRITE，每次等待status回包"
echo "  模式B: 一帧SYNC WRITE，不等待回包"
echo "  负载: 四轴Goal Current=0；开始和结束均验证Torque Enable=0"
echo "  只读舵机波特率寄存器，不修改EEPROM。"
echo "  Status Return Level是主机SDK收包策略：模式A等待，模式B不等待。"

python3 "$SCRIPT" \
  --port "$PORT" \
  --iterations "$ITERATIONS" \
  --csv "$OUTPUT_DIR/rounds.csv" \
  --summary-json "$OUTPUT_DIR/summary.json" \
  2>&1 | tee "$OUTPUT_DIR/run.log"

echo "完成：$OUTPUT_DIR"
