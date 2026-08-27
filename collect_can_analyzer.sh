#!/usr/bin/env bash
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INTERFACE="can1"
DURATION_SECONDS="80"
OUTPUT_DIR=""
ALLOW_ACTIVE_LISTENER=false

usage() {
  cat <<'EOF'
用法：
  ./collect_can_analyzer.sh [选项]

选项：
  --interface IFACE       独立CAN分析仪的SocketCAN接口，默认can1
  --duration SECONDS      采集秒数，默认80秒
  --output-dir DIR        输出目录；默认runtime/logs/can-analyzer-<时间>
  --allow-active-listener 允许接口不处于listen-only模式（不推荐）
  -h, --help              显示帮助

本脚本只运行candump，不发送CAN帧，也不会配置或改动接口。
为避免改变被测总线，默认要求分析仪接口已经处于listen-only模式。
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --interface)
      [[ $# -ge 2 ]] || { echo "--interface缺少参数" >&2; exit 2; }
      INTERFACE="$2"
      shift 2
      ;;
    --duration)
      [[ $# -ge 2 ]] || { echo "--duration缺少参数" >&2; exit 2; }
      DURATION_SECONDS="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "--output-dir缺少参数" >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --allow-active-listener)
      ALLOW_ACTIVE_LISTENER=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数：$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$INTERFACE" =~ ^[[:alnum:]_.-]+$ ]]; then
  echo "非法接口名：$INTERFACE" >&2
  exit 2
fi
if [[ "$INTERFACE" == "can0" ]]; then
  echo "拒绝使用控制接口can0；请把独立分析仪配置为can1或其他接口。" >&2
  exit 2
fi
if [[ ! "$DURATION_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || \
   ! awk -v value="$DURATION_SECONDS" 'BEGIN {exit !(value > 0 && value <= 3600)}'; then
  echo "--duration必须在(0, 3600]秒内" >&2
  exit 2
fi

for command_name in ip candump timeout awk date; do
  command -v "$command_name" >/dev/null 2>&1 || {
    echo "缺少命令：$command_name" >&2
    exit 1
  }
done

if ! ip link show dev "$INTERFACE" >/dev/null 2>&1; then
  echo "没有找到分析仪接口$INTERFACE；当前CAN接口：" >&2
  ip -brief link show type can >&2 || true
  exit 1
fi

INTERFACE_DETAILS="$(ip -details -statistics link show dev "$INTERFACE")"
if ! grep -Eq '<[^>]*UP([,>])' <<<"$INTERFACE_DETAILS"; then
  echo "分析仪接口$INTERFACE尚未UP；本脚本不会自动配置接口。" >&2
  exit 1
fi
LISTEN_ONLY_VERIFIED=false
if grep -Eqi 'LISTEN-ONLY|listen-only[[:space:]]+on' <<<"$INTERFACE_DETAILS"; then
  LISTEN_ONLY_VERIFIED=true
fi
if [[ "$ALLOW_ACTIVE_LISTENER" != true && "$LISTEN_ONLY_VERIFIED" != true ]]; then
  echo "分析仪接口$INTERFACE没有listen-only证据，拒绝采集以免改变总线ACK行为。" >&2
  echo "请先按该分析仪驱动方式配置1 Mbps、listen-only，再重试。" >&2
  echo "若设备确实只能主动监听，可显式加入--allow-active-listener并在报告中注明。" >&2
  exit 1
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$ROOT/runtime/logs/can-analyzer-$(date '+%Y%m%d-%H%M%S')"
elif [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$ROOT/$OUTPUT_DIR"
fi
mkdir -p -- "$(dirname -- "$OUTPUT_DIR")"
if ! mkdir -- "$OUTPUT_DIR"; then
  echo "输出目录已存在或无法创建：$OUTPUT_DIR" >&2
  exit 1
fi

RAW_LOG="$OUTPUT_DIR/candump.log"
STDERR_LOG="$OUTPUT_DIR/candump.stderr.log"
START_DETAILS="$OUTPUT_DIR/can-interface-start.txt"
END_DETAILS="$OUTPUT_DIR/can-interface-end.txt"
TIMESTAMP_CAPABILITIES="$OUTPUT_DIR/timestamp-capabilities.txt"
METADATA="$OUTPUT_DIR/metadata.txt"

printf '%s\n' "$INTERFACE_DETAILS" >"$START_DETAILS"
if command -v ethtool >/dev/null 2>&1; then
  ethtool -T "$INTERFACE" >"$TIMESTAMP_CAPABILITIES" 2>&1 || true
else
  printf '%s\n' 'ethtool不可用，无法检查硬件时间戳能力。' >"$TIMESTAMP_CAPABILITIES"
fi

TIMESTAMP_MODE="software-system"
CANDUMP_ARGS=(-L -d -r 1048576)
if grep -q 'hardware-receive' "$TIMESTAMP_CAPABILITIES"; then
  TIMESTAMP_MODE="hardware-receive"
  CANDUMP_ARGS+=(-H)
fi

STARTED_AT_UTC="$(date --utc --iso-8601=ns)"
{
  printf 'schema_version=1\n'
  printf 'interface=%s\n' "$INTERFACE"
  printf 'duration_seconds=%s\n' "$DURATION_SECONDS"
  printf 'started_at_utc=%s\n' "$STARTED_AT_UTC"
  printf 'timestamp_mode=%s\n' "$TIMESTAMP_MODE"
  printf 'listen_only_verified=%s\n' "$LISTEN_ONLY_VERIFIED"
  printf 'filter=all_data_and_error_frames\n'
  printf 'receive_buffer_bytes=1048576\n'
} >"$METADATA"

echo "[INFO] 独立CAN分析仪开始采集：interface=$INTERFACE duration=${DURATION_SECONDS}s"
echo "[INFO] timestamp_mode=$TIMESTAMP_MODE output=$OUTPUT_DIR"
set +e
timeout --foreground --signal=INT --kill-after=2s "${DURATION_SECONDS}s" \
  candump "${CANDUMP_ARGS[@]}" "${INTERFACE},0:0,#FFFFFFFF" \
  >"$RAW_LOG" 2>"$STDERR_LOG"
CANDUMP_STATUS=$?
set -e
if [[ "$CANDUMP_STATUS" -ne 0 && "$CANDUMP_STATUS" -ne 124 && \
      "$CANDUMP_STATUS" -ne 130 ]]; then
  echo "candump异常退出：status=$CANDUMP_STATUS，详情见$STDERR_LOG" >&2
fi

ip -details -statistics link show dev "$INTERFACE" >"$END_DETAILS" 2>&1 || true
ENDED_AT_UTC="$(date --utc --iso-8601=ns)"
FRAME_COUNT="$(wc -l <"$RAW_LOG")"
FILE_BYTES="$(stat -c '%s' "$RAW_LOG")"
{
  printf 'ended_at_utc=%s\n' "$ENDED_AT_UTC"
  printf 'candump_exit_status=%s\n' "$CANDUMP_STATUS"
  printf 'frame_count=%s\n' "$FRAME_COUNT"
  printf 'raw_log_bytes=%s\n' "$FILE_BYTES"
} >>"$METADATA"

echo "[INFO] 独立CAN采集完成：frames=$FRAME_COUNT"
echo "CAN原始帧：$RAW_LOG"
echo "元数据：$METADATA"
if [[ "$CANDUMP_STATUS" -ne 0 && "$CANDUMP_STATUS" -ne 124 && \
      "$CANDUMP_STATUS" -ne 130 ]]; then
  exit "$CANDUMP_STATUS"
fi
