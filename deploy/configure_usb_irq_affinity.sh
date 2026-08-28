#!/usr/bin/env bash
set -euo pipefail

SERIAL_PORT="${1:?serial port path is required}"
REQUESTED_CPU="${2:?requested CPU is required}"
STATUS_FILE="${3:?status file is required}"
DEVICE_LABEL="${4:-usb-serial}"

if [[ $EUID -ne 0 ]]; then
  echo "$DEVICE_LABEL IRQ affinity must run as root" >&2
  exit 1
fi
if [[ ! "$REQUESTED_CPU" =~ ^[0-9]+$ ]] || (( REQUESTED_CPU >= $(nproc) )); then
  echo "$DEVICE_LABEL requested CPU is invalid: $REQUESTED_CPU" >&2
  exit 1
fi

RESOLVED_PORT="$(readlink -f -- "$SERIAL_PORT")"
TTY_NAME="${RESOLVED_PORT##*/}"
TTY_DEVICE_PATH="$(readlink -f -- "/sys/class/tty/$TTY_NAME/device")"
USB_BUS="$(sed -nE 's#.*\/usb([0-9]+)\/.*#\1#p' <<<"$TTY_DEVICE_PATH")"
if [[ -z "$USB_BUS" ]]; then
  echo "cannot resolve $DEVICE_LABEL USB bus from $TTY_DEVICE_PATH" >&2
  exit 1
fi

IRQ_LABEL="xhci-hcd:usb$USB_BUS"
USB_IRQ="$(awk -v label="$IRQ_LABEL" '
  index($0, label) {gsub(":", "", $1); print $1; exit}
' /proc/interrupts)"
if [[ -z "$USB_IRQ" || ! -w "/proc/irq/$USB_IRQ/smp_affinity_list" ]]; then
  echo "cannot configure $DEVICE_LABEL IRQ affinity for $IRQ_LABEL" >&2
  exit 1
fi

AFFINITY_MODE="configured"
WRITE_ERROR=""
if ! WRITE_ERROR="$({ printf '%s\n' "$REQUESTED_CPU" \
    > "/proc/irq/$USB_IRQ/smp_affinity_list"; } 2>&1)"; then
  # Some RP1 xHCI interrupts are kernel-managed and reject affinity writes.
  # Preserve a machine-readable degraded status rather than silently claiming
  # that the requested isolation took effect.
  AFFINITY_MODE="kernel-managed-unmovable"
  echo "warning: $DEVICE_LABEL $IRQ_LABEL IRQ $USB_IRQ cannot move to CPU$REQUESTED_CPU: $WRITE_ERROR" >&2
fi

ALLOWED_CPUS="$(tr -d '[:space:]' < "/proc/irq/$USB_IRQ/smp_affinity_list")"
{
  echo "device=$DEVICE_LABEL"
  echo "serial_port=$RESOLVED_PORT"
  echo "usb_bus=$USB_BUS"
  echo "usb_irq=$USB_IRQ"
  echo "requested_cpu=$REQUESTED_CPU"
  echo "usb_irq_allowed_cpus=$ALLOWED_CPUS"
  echo "usb_irq_affinity_mode=$AFFINITY_MODE"
  echo "write_error=$WRITE_ERROR"
} > "$STATUS_FILE"

echo "$DEVICE_LABEL IRQ configured: bus=$USB_BUS irq=$USB_IRQ requested_cpu=$REQUESTED_CPU allowed=$ALLOWED_CPUS mode=$AFFINITY_MODE"
