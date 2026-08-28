#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
START_NOW=false

if [[ "${1:-}" == "--start-now" ]]; then
  START_NOW=true
elif [[ $# -ne 0 ]]; then
  echo "用法: sudo $0 [--start-now]" >&2
  exit 2
fi

if [[ $EUID -ne 0 ]]; then
  echo "此安装器需要root权限。请执行:" >&2
  if [[ "$START_NOW" == true ]]; then
    echo "  sudo '$0' --start-now" >&2
  else
    echo "  sudo '$0'" >&2
  fi
  exit 1
fi

[[ "$PROJECT_ROOT" == "/home/onana/Desktop/Sitting_Bangboo_Agent" ]] || {
  echo "项目必须位于 /home/onana/Desktop/Sitting_Bangboo_Agent" >&2
  exit 1
}

install -o root -g root -m 0644 \
  "$SCRIPT_DIR/bangboo-can0.service" /etc/systemd/system/bangboo-can0.service
install -o root -g root -m 0644 \
  "$SCRIPT_DIR/bangboo-autostart.service" /etc/systemd/system/bangboo-autostart.service
install -o root -g root -m 0644 \
  "$SCRIPT_DIR/99-bangboo-realtime.conf" /etc/security/limits.d/99-bangboo-realtime.conf
chmod 0755 "$SCRIPT_DIR/bangboo_boot_preflight.sh" \
  "$SCRIPT_DIR/configure_can_realtime.sh" \
  "$SCRIPT_DIR/configure_usb_irq_affinity.sh" "$PROJECT_ROOT/start_all.sh" \
  "$PROJECT_ROOT/stop_all.sh"

loginctl enable-linger onana
systemctl daemon-reload
systemctl enable bangboo-can0.service bangboo-autostart.service
systemctl reset-failed bangboo-can0.service bangboo-autostart.service

if [[ "$START_NOW" == true ]]; then
  echo "即将启动实体电机完整项目。"
  systemctl restart bangboo-can0.service
  systemctl restart bangboo-autostart.service
fi

echo "Bangboo开机自启已安装。"
echo "实时保护: CAN=CPU0 FIFO80/79/75；耳朵=CPU1 FIFO60；Agent发布=CPU2 RR40/35；音频=CPU3 RR18。"
echo "手动启动需注销并重新登录后使rtprio/memlock限制生效。"
echo "状态: systemctl status bangboo-can0.service bangboo-autostart.service"
echo "日志: journalctl -u bangboo-can0.service -u bangboo-autostart.service -f"
echo "停止: sudo systemctl stop bangboo-autostart.service"
echo "禁用: sudo systemctl disable --now bangboo-autostart.service bangboo-can0.service"
