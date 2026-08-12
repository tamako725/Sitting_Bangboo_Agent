#!/usr/bin/env python3
"""Continuously read ear-servo position and status without writing registers."""

import argparse
import fcntl
import os
import select
import sys
import termios
import time
from dataclasses import dataclass


DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00"
PRESENT_POSITION_ADDRESS = 56


@dataclass(frozen=True)
class Axis:
    name: str
    servo_id: int
    min_deg: float
    max_deg: float
    min_raw: int
    max_raw: int


AXES = (
    Axis("left_roll", 3, -18.23, 30.09, 2037, 2654),
    Axis("left_pitch", 2, -50.00, 34.02, 2994, 2051),
    Axis("right_roll", 0, -25.26, 16.22, 1502, 2037),
    Axis("right_pitch", 1, -49.91, 34.22, 1086, 2051),
)


def checksum(packet_without_checksum):
    return (~sum(packet_without_checksum[2:])) & 0xFF


def decode_signed_15(value):
    return -(value & 0x7FFF) if value & 0x8000 else value


def raw_to_deg(axis, raw):
    return axis.min_deg + (raw - axis.min_raw) * (axis.max_deg - axis.min_deg) / (
        axis.max_raw - axis.min_raw
    )


class ReadOnlyBus:
    def __init__(self, port, timeout):
        self.port = port
        self.timeout = timeout
        self.fd = -1

    def __enter__(self):
        self.fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            os.close(self.fd)
            self.fd = -1
            raise RuntimeError("serial port is already locked by another process") from error

        attrs = termios.tcgetattr(self.fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CLOCAL | termios.CREAD | termios.CS8
        attrs[3] = 0
        attrs[4] = termios.B1000000
        attrs[5] = termios.B1000000
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        return self

    def __exit__(self, _type, _value, _traceback):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def read_position(self, servo_id):
        # Protocol instruction 0x02 is READ. This program contains no WRITE
        # instruction and never accesses torque, mode, goal, or EEPROM registers.
        packet = bytearray((0xFF, 0xFF, servo_id, 4, 0x02,
                            PRESENT_POSITION_ADDRESS, 4))
        packet.append(checksum(packet))
        termios.tcflush(self.fd, termios.TCIFLUSH)
        os.write(self.fd, packet)
        termios.tcdrain(self.fd)
        response = self._receive()

        if response[2] != servo_id:
            raise RuntimeError(f"expected ID{servo_id}, received ID{response[2]}")
        parameters = response[5:-1]
        if len(parameters) < 4:
            raise RuntimeError(f"ID{servo_id} returned only {len(parameters)} data bytes")
        position = decode_signed_15(parameters[0] | parameters[1] << 8)
        speed = decode_signed_15(parameters[2] | parameters[3] << 8)
        return position, speed, response[4]

    def _receive(self):
        data = bytearray()
        deadline = time.monotonic() + self.timeout
        expected = None
        while time.monotonic() < deadline:
            readable, _, _ = select.select([self.fd], [], [], max(0, deadline - time.monotonic()))
            if not readable:
                continue
            chunk = os.read(self.fd, 128)
            if chunk:
                data.extend(chunk)
            while len(data) >= 2 and data[:2] != b"\xff\xff":
                del data[0]
            if len(data) >= 4:
                expected = data[3] + 4
            if expected is not None and len(data) >= expected:
                response = data[:expected]
                if response[-1] != checksum(response[:-1]):
                    raise RuntimeError("response checksum mismatch")
                return response
        raise TimeoutError("response timeout")


def main():
    parser = argparse.ArgumentParser(
        description="Read four ear-servo positions and response error bytes (READ-only)."
    )
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--rate", type=float, default=5.0, help="samples per second (default: 5)")
    parser.add_argument("--timeout-ms", type=int, default=50)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.rate <= 0 or args.timeout_ms <= 0:
        parser.error("--rate and --timeout-ms must be positive")

    print("READ-ONLY: address 56 (position + speed); no register writes will be sent.")
    print("Stop all ear/hardware control nodes first. Press Ctrl-C to stop.")
    previous_errors = {axis.servo_id: None for axis in AXES}
    period = 1.0 / args.rate
    try:
        with ReadOnlyBus(args.port, args.timeout_ms / 1000.0) as bus:
            while True:
                started = time.monotonic()
                fields = [time.strftime("%H:%M:%S")]
                for axis in AXES:
                    try:
                        raw, speed, error = bus.read_position(axis.servo_id)
                        angle = raw_to_deg(axis, raw)
                        low, high = sorted((axis.min_raw, axis.max_raw))
                        in_ros_limit = low <= raw <= high
                        changed = previous_errors[axis.servo_id] != error
                        marker = " ERROR_CHANGED" if changed and error else ""
                        fields.append(
                            f"{axis.name}(ID{axis.servo_id}) raw={raw} "
                            f"deg={angle:+.2f} speed_raw={speed:+d} "
                            f"error=0x{error:02x} ros_limit={'OK' if in_ros_limit else 'OUT'}{marker}"
                        )
                        previous_errors[axis.servo_id] = error
                    except Exception as error:  # Keep sampling other servos.
                        fields.append(f"{axis.name}(ID{axis.servo_id}) READ_FAILED={error}")
                print(" | ".join(fields), flush=True)
                if args.once:
                    break
                time.sleep(max(0.0, period - (time.monotonic() - started)))
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as error:
        print(f"diagnostic failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
