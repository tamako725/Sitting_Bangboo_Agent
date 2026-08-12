#!/usr/bin/env python3
"""Continuously read the raw logic level of Raspberry Pi BCM GPIO22."""

from __future__ import annotations

import argparse
import sys
import time


GPIO_BCM = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read BCM GPIO22 with the Raspberry Pi internal pull-up enabled. "
            "The reported value is the electrical level: HIGH=1, LOW=0."
        )
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.05,
        help="polling interval in seconds (default: 0.05)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="print one reading and exit",
    )
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    return args


def raw_level(device: object) -> int:
    # With pull_up=True gpiozero treats LOW as the logical active state.
    # Invert is_active so the printed value remains the raw electrical level.
    return 0 if device.is_active else 1


def main() -> int:
    args = parse_args()

    try:
        from gpiozero import DigitalInputDevice
    except ImportError:
        print(
            "错误：缺少 gpiozero，请运行 sudo apt install python3-gpiozero",
            file=sys.stderr,
        )
        return 1

    try:
        device = DigitalInputDevice(
            GPIO_BCM,
            pull_up=True,
            bounce_time=None,
        )
    except Exception as error:
        print(f"错误：无法打开 BCM GPIO{GPIO_BCM}：{error}", file=sys.stderr)
        print("如果主项目正在占用该引脚，请先运行 ./stop_all.sh。", file=sys.stderr)
        return 1

    try:
        print(
            f"读取 BCM GPIO{GPIO_BCM}（内部上拉；HIGH=1，LOW=0；Ctrl+C 退出）",
            flush=True,
        )
        previous: int | None = None
        while True:
            level = raw_level(device)
            if level != previous:
                label = "HIGH" if level else "LOW"
                print(f"GPIO{GPIO_BCM}={level} ({label})", flush=True)
                previous = level
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
        return 0
    finally:
        device.close()


if __name__ == "__main__":
    raise SystemExit(main())
