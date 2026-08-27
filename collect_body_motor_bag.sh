#!/usr/bin/env bash
# Copyright 2026 zero
# Licensed under the Apache License, Version 2.0 (the "License");
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DURATION_SECONDS="60"
NOTES=""
CAN_INTERFACE="can0"
CAN_SERVICE="bangboo-can0.service"
OUTPUT_DIR=""

usage() {
  cat <<'EOF'
用法：
  ./collect_body_motor_bag.sh static [选项]
  ./collect_body_motor_bag.sh sine [选项]
  ./collect_body_motor_bag.sh agent-full-load [选项]

只订阅并记录，不会使能、失能或控制电机。默认使用MCAP快速写入、32 MiB
双缓冲和低CPU/I/O优先级，严格记录60秒：
  /body_motors/state
  /body_motors/command
  /body_motors/control

选项：
  --duration SEC       记录时长，默认60
  --notes TEXT         工况备注
  --output-dir PATH    自定义输出目录；默认写入runtime/logs
  --can-interface IF   CAN接口，默认can0
  --can-service UNIT   CAN systemd服务，默认bangboo-can0.service
  -h, --help           显示帮助

示例：
  ./collect_body_motor_bag.sh static --notes '三轴使能，零位保持，不发布变化目标'
  ./collect_body_motor_bag.sh sine --notes 'yaw；0.1/0.2/0.5/1.0Hz；0.02rad'
  ./collect_body_motor_bag.sh agent-full-load --notes '视觉+Agent+动作全开'
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

CONDITION="$1"
shift
case "$CONDITION" in
  static|sine|agent-full-load) ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "未知工况：$CONDITION" >&2
    usage >&2
    exit 2
    ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration)
      [[ $# -ge 2 ]] || { echo "--duration缺少参数" >&2; exit 2; }
      DURATION_SECONDS="$2"
      shift 2
      ;;
    --notes)
      [[ $# -ge 2 ]] || { echo "--notes缺少参数" >&2; exit 2; }
      NOTES="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "--output-dir缺少参数" >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --can-interface)
      [[ $# -ge 2 ]] || { echo "--can-interface缺少参数" >&2; exit 2; }
      CAN_INTERFACE="$2"
      shift 2
      ;;
    --can-service)
      [[ $# -ge 2 ]] || { echo "--can-service缺少参数" >&2; exit 2; }
      CAN_SERVICE="$2"
      shift 2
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

if ! [[ "$DURATION_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
  ! awk -v value="$DURATION_SECONDS" 'BEGIN {exit !(value > 0 && value <= 3600)}'
then
  echo "--duration必须在(0, 3600]秒内" >&2
  exit 2
fi

# ROS 2的setup.bash会读取若干可选环境变量；加载期间不能启用nounset。
set +u
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH
source /opt/ros/jazzy/setup.bash
source "$PROJECT_ROOT/ROS/install/setup.bash"
set -u

for command_name in ros2 timeout nice ionice ip ps; do
  command -v "$command_name" >/dev/null || {
    echo "缺少命令：$command_name" >&2
    exit 1
  }
done

for topic_name in /body_motors/state /body_motors/command; do
  topic_type="$(timeout 5s ros2 topic type "$topic_name" 2>/dev/null || true)"
  if [[ -z "$topic_type" ]]; then
    echo "未检测到话题：$topic_name；请先启动对应真机工况" >&2
    exit 1
  fi
done

if [[ -z "$OUTPUT_DIR" ]]; then
  TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
  OUTPUT_DIR="$PROJECT_ROOT/runtime/logs/body-motor-bag-$CONDITION-$TIMESTAMP"
elif [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$PROJECT_ROOT/$OUTPUT_DIR"
fi

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "输出目录已存在：$OUTPUT_DIR" >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"

QOS_FILE="$PROJECT_ROOT/config/body_motor_bag_qos.yaml"
if [[ ! -r "$QOS_FILE" ]]; then
  echo "缺少QoS配置：$QOS_FILE" >&2
  exit 1
fi

write_environment_snapshot() {
  local label="$1"
  date --iso-8601=ns >"$OUTPUT_DIR/wall-time-$label.txt"
  ip -details -statistics link show "$CAN_INTERFACE" \
    >"$OUTPUT_DIR/can-interface-$label.txt" 2>&1 || true
  systemctl show "$CAN_SERVICE" \
    -p ActiveState -p SubState -p FragmentPath -p ExecStart \
    >"$OUTPUT_DIR/can-service-$label.txt" 2>&1 || true
  ps -eLo pid,tid,psr,comm,cls,rtprio,args \
    >"$OUTPUT_DIR/thread-priorities-all-$label.txt"
  awk 'NR == 1 || /dm_/ || /slcand/' \
    "$OUTPUT_DIR/thread-priorities-all-$label.txt" \
    >"$OUTPUT_DIR/realtime-threads-$label.txt"
  if [[ -r /run/bangboo-can-realtime.status ]]; then
    cp /run/bangboo-can-realtime.status \
      "$OUTPUT_DIR/can-realtime-status-$label.txt"
  fi
  if [[ -r "$PROJECT_ROOT/runtime/logs/can-realtime-protection.log" ]]; then
    cp "$PROJECT_ROOT/runtime/logs/can-realtime-protection.log" \
      "$OUTPUT_DIR/can-realtime-protection-$label.log"
  fi
}

write_environment_snapshot start

RECORDER_LOG="$OUTPUT_DIR/recorder.log"
BAG_DIR="$OUTPUT_DIR/bag"

PROCESS_STARTED_AT="$(date --iso-8601=ns)"
nice -n 10 ionice -c 3 \
  ros2 bag record \
    --storage mcap \
    --storage-preset-profile fastwrite \
    --max-cache-size 33554432 \
    --disable-keyboard-controls \
    --polling-interval 100 \
    --qos-profile-overrides-path "$QOS_FILE" \
    --output "$BAG_DIR" \
    --custom-data "condition=$CONDITION" "notes=$NOTES" \
      "can_bitrate_bps=1000000" \
    --topics /body_motors/state /body_motors/command /body_motors/control \
    >"$RECORDER_LOG" 2>&1 &
RECORDER_PID=$!

stop_recorder() {
  if kill -0 "$RECORDER_PID" 2>/dev/null; then
    # 后台异步命令可能继承Shell对SIGINT的忽略；rosbag对SIGTERM会优雅落盘退出。
    kill -TERM "$RECORDER_PID" 2>/dev/null || true
  fi
}
trap stop_recorder INT TERM

SUBSCRIPTIONS_READY=0
for ((attempt = 0; attempt < 150; ++attempt)); do
  if grep -q 'All requested topics are subscribed' "$RECORDER_LOG" 2>/dev/null; then
    SUBSCRIPTIONS_READY=1
    break
  fi
  if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

if [[ "$SUBSCRIPTIONS_READY" -eq 1 ]]; then
  STARTED_AT="$(date --iso-8601=ns)"
  sleep "$DURATION_SECONDS"
else
  STARTED_AT="$PROCESS_STARTED_AT"
  echo "录包器未在15秒内完成三个话题订阅" >>"$RECORDER_LOG"
fi

stop_recorder
set +e
wait "$RECORDER_PID"
RECORDER_STATUS=$?
set -e
trap - INT TERM

ENDED_AT="$(date --iso-8601=ns)"
write_environment_snapshot end

if [[ -d "$BAG_DIR" ]]; then
  ros2 bag info "$BAG_DIR" >"$OUTPUT_DIR/bag-info.txt" 2>&1 || true
  if [[ -r "$BAG_DIR/metadata.yaml" ]]; then
    cp "$BAG_DIR/metadata.yaml" "$OUTPUT_DIR/bag-info.yaml"
  fi
fi

RECORDED_DURATION_SECONDS="$(
  awk '/^Duration:/ {value = $2; sub(/s$/, "", value); print value; exit}' \
    "$OUTPUT_DIR/bag-info.txt" 2>/dev/null || true
)"

{
  echo "schema_version=1"
  echo "condition=$CONDITION"
  echo "notes=$NOTES"
  echo "requested_duration_s=$DURATION_SECONDS"
  echo "recorded_duration_s=$RECORDED_DURATION_SECONDS"
  echo "process_started_at=$PROCESS_STARTED_AT"
  echo "started_at=$STARTED_AT"
  echo "ended_at=$ENDED_AT"
  echo "recorder_exit_status=$RECORDER_STATUS"
  echo "storage=mcap"
  echo "storage_preset=fastwrite"
  echo "max_cache_size_bytes=33554432"
  echo "process_nice=10"
  echo "io_class=idle"
  echo "can_interface=$CAN_INTERFACE"
  echo "can_service=$CAN_SERVICE"
  echo "can_bitrate_bps=1000000"
  echo "can_bitrate_evidence=slcan_speed_-s8"
  echo "topics=/body_motors/state,/body_motors/command,/body_motors/control"
} >"$OUTPUT_DIR/metadata.txt"

if [[ ! -s "$BAG_DIR/metadata.yaml" ]]; then
  echo "result=failed" >>"$OUTPUT_DIR/metadata.txt"
  echo "failure_reason=bag metadata.yaml missing" >>"$OUTPUT_DIR/metadata.txt"
  echo "录包失败：未生成bag metadata.yaml；请检查：$RECORDER_LOG" >&2
  exit 1
fi

if [[ "$SUBSCRIPTIONS_READY" -ne 1 ]]; then
  echo "result=failed" >>"$OUTPUT_DIR/metadata.txt"
  echo "failure_reason=topic subscriptions not ready" >>"$OUTPUT_DIR/metadata.txt"
  echo "录包失败：三个话题订阅未全部建立；请检查：$RECORDER_LOG" >&2
  exit 1
fi

if ! grep -q '/body_motors/state' "$OUTPUT_DIR/bag-info.txt"; then
  echo "result=failed" >>"$OUTPUT_DIR/metadata.txt"
  echo "failure_reason=/body_motors/state missing from bag" >>"$OUTPUT_DIR/metadata.txt"
  echo "录包失败：bag中没有/body_motors/state" >&2
  exit 1
fi

if [[ -z "$RECORDED_DURATION_SECONDS" ]] ||
  ! awk -v recorded="$RECORDED_DURATION_SECONDS" -v requested="$DURATION_SECONDS" \
    'BEGIN {exit !(recorded + 0.05 >= requested)}'
then
  echo "result=failed" >>"$OUTPUT_DIR/metadata.txt"
  echo "failure_reason=recorded duration shorter than requested" \
    >>"$OUTPUT_DIR/metadata.txt"
  echo "录包失败：实际时长${RECORDED_DURATION_SECONDS:-未知}秒，小于请求的${DURATION_SECONDS}秒" >&2
  exit 1
fi

if [[ "$RECORDER_STATUS" -ne 0 && "$RECORDER_STATUS" -ne 124 &&
  "$RECORDER_STATUS" -ne 130 ]]
then
  echo "result=failed" >>"$OUTPUT_DIR/metadata.txt"
  echo "failure_reason=recorder exit status $RECORDER_STATUS" \
    >>"$OUTPUT_DIR/metadata.txt"
  echo "录包进程异常退出：status=$RECORDER_STATUS；请检查：$RECORDER_LOG" >&2
  exit 1
fi

echo "result=complete" >>"$OUTPUT_DIR/metadata.txt"
echo "完成：$OUTPUT_DIR"
echo "Bag信息：$OUTPUT_DIR/bag-info.txt"
echo "实时线程证据：$OUTPUT_DIR/realtime-threads-start.txt"
