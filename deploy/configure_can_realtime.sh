#!/usr/bin/env bash
set -euo pipefail

CAN_PORT="${1:?CAN serial port path is required}"
CAN_INTERFACE="${2:-can0}"
REQUESTED_CAN_RT_CPU="${3:-0}"
SLCAND_FIFO_PRIORITY="${4:-75}"

if [[ $EUID -ne 0 ]]; then
  echo "CAN realtime protection must run as root" >&2
  exit 1
fi
if [[ ! "$REQUESTED_CAN_RT_CPU" =~ ^[0-9]+$ ]] || \
   (( REQUESTED_CAN_RT_CPU >= $(nproc) )); then
  echo "invalid CAN realtime CPU: $REQUESTED_CAN_RT_CPU" >&2
  exit 1
fi
if [[ ! "$SLCAND_FIFO_PRIORITY" =~ ^[0-9]+$ ]] || \
   (( SLCAND_FIFO_PRIORITY < 1 || SLCAND_FIFO_PRIORITY >= 79 )); then
  echo "slcand FIFO priority must be in 1..78" >&2
  exit 1
fi

RESOLVED_CAN_PORT="$(readlink -f -- "$CAN_PORT")"
TTY_NAME="${RESOLVED_CAN_PORT##*/}"
TTY_DEVICE_PATH="$(readlink -f -- "/sys/class/tty/$TTY_NAME/device")"
USB_BUS="$(sed -nE 's#.*\/usb([0-9]+)\/.*#\1#p' <<<"$TTY_DEVICE_PATH")"
if [[ -z "$USB_BUS" ]]; then
  echo "cannot resolve USB bus from $TTY_DEVICE_PATH" >&2
  exit 1
fi

IRQ_LABEL="xhci-hcd:usb$USB_BUS"
CAN_USB_IRQ="$(awk -v label="$IRQ_LABEL" '
  index($0, label) {gsub(":", "", $1); print $1; exit}
' /proc/interrupts)"
if [[ -z "$CAN_USB_IRQ" || ! -r "/proc/irq/$CAN_USB_IRQ/smp_affinity_list" ]]; then
  echo "cannot find IRQ affinity for $IRQ_LABEL" >&2
  exit 1
fi

CPU_COUNT="$(nproc)"
OBSERVED_IRQ_CPU="$(awk -v irq="${CAN_USB_IRQ}:" -v count="$CPU_COUNT" '
  $1 == irq {
    selected = -1
    maximum = -1
    for (cpu = 0; cpu < count; ++cpu) {
      value = $(cpu + 2) + 0
      if (value > maximum) {
        maximum = value
        selected = cpu
      }
    }
    print selected
    exit
  }
' /proc/interrupts)"
if [[ ! "$OBSERVED_IRQ_CPU" =~ ^[0-9]+$ ]]; then
  echo "cannot determine effective CPU for IRQ $CAN_USB_IRQ ($IRQ_LABEL)" >&2
  exit 1
fi

CAN_RT_CPU="$REQUESTED_CAN_RT_CPU"
IRQ_AFFINITY_MODE="already-effective"
IRQ_WRITE_ERROR=""
if [[ "$OBSERVED_IRQ_CPU" != "$REQUESTED_CAN_RT_CPU" ]]; then
  if IRQ_WRITE_ERROR="$(
    { printf '%s\n' "$REQUESTED_CAN_RT_CPU" \
        > "/proc/irq/$CAN_USB_IRQ/smp_affinity_list"; } 2>&1
  )"; then
    IRQ_AFFINITY_MODE="configured"
  else
    # Raspberry Pi 5/RP1 exposes some xHCI IRQs as kernel-managed interrupts.
    # Their affinity file exists but rejects writes with EIO. Align the full
    # userspace CAN path with the CPU that actually receives the IRQ instead.
    CAN_RT_CPU="$OBSERVED_IRQ_CPU"
    IRQ_AFFINITY_MODE="fixed-observed-fallback"
    echo "warning: $IRQ_LABEL IRQ $CAN_USB_IRQ cannot move to CPU$REQUESTED_CAN_RT_CPU; "\
"using observed CPU$CAN_RT_CPU (${IRQ_WRITE_ERROR:-affinity write rejected})" >&2
  fi
fi

SLCAND_PID="$(pgrep -f "slcand.*${CAN_INTERFACE}([[:space:]]|$)" | head -n 1 || true)"
if [[ -z "$SLCAND_PID" ]]; then
  echo "cannot find slcand process for $CAN_INTERFACE" >&2
  exit 1
fi
taskset -pc "$CAN_RT_CPU" "$SLCAND_PID" >/dev/null
chrt -f -p "$SLCAND_FIFO_PRIORITY" "$SLCAND_PID"

IRQ_ALLOWED_CPUS="$(tr -d '[:space:]' < "/proc/irq/$CAN_USB_IRQ/smp_affinity_list")"
SLCAND_AFFINITY="$(awk '/^Cpus_allowed_list:/ {print $2}' \
  "/proc/$SLCAND_PID/status")"
SLCAND_POLICY="$(chrt -p "$SLCAND_PID" | tr '\n' ';')"
if [[ "$SLCAND_AFFINITY" != "$CAN_RT_CPU" ]]; then
  echo "CAN realtime affinity verification failed" >&2
  exit 1
fi

STATUS_FILE="/run/bangboo-can-realtime.status"
{
  echo "interface=$CAN_INTERFACE"
  echo "serial_port=$RESOLVED_CAN_PORT"
  echo "usb_bus=$USB_BUS"
  echo "usb_irq=$CAN_USB_IRQ"
  echo "requested_cpu=$REQUESTED_CAN_RT_CPU"
  echo "usb_irq_effective_cpu=$CAN_RT_CPU"
  echo "usb_irq_affinity=$CAN_RT_CPU"
  echo "usb_irq_allowed_cpus=$IRQ_ALLOWED_CPUS"
  echo "usb_irq_affinity_mode=$IRQ_AFFINITY_MODE"
  echo "slcand_pid=$SLCAND_PID"
  echo "slcand_cpu=$SLCAND_AFFINITY"
  echo "slcand_fifo_priority=$SLCAND_FIFO_PRIORITY"
  echo "slcand_policy=$SLCAND_POLICY"
} > "$STATUS_FILE"

echo "CAN realtime protection active: interface=$CAN_INTERFACE cpu=$CAN_RT_CPU "\
"usb_irq=$CAN_USB_IRQ irq_mode=$IRQ_AFFINITY_MODE slcand_pid=$SLCAND_PID "\
"slcand_fifo=$SLCAND_FIFO_PRIORITY"
