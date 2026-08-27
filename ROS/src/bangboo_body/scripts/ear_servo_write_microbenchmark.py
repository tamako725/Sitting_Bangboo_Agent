#!/usr/bin/env python3
"""Compare acknowledged per-servo WRITE with no-reply SYNC WRITE safely."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

from ear_servo_sync_stress import (
    Bus,
    disable_and_verify,
    GOAL_CURRENT_ADDRESS,
    WRITE,
)


BAUD_RATE_ADDRESS = 6
SECOND_ID_ADDRESS = 7
SERVO_IDS = (3, 2, 0, 1)
CSV_FIELDS = (
    "sequence",
    "iteration",
    "mode",
    "order_in_pair",
    "started_ns",
    "finished_ns",
    "elapsed_us",
    "expected_status_packets",
    "received_status_packets",
    "unexpected_rx_bytes",
    "bad_checksums",
    "malformed_packets",
    "success",
    "error",
)


def nearest_rank(values: list[float], fraction: float) -> float:
    """Return the nearest-rank percentile for a non-empty series."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def summary(values: list[float]) -> dict[str, float | int]:
    """Summarize microseconds without changing their unit."""
    return {
        "count": len(values),
        "mean_us": statistics.fmean(values),
        "std_us": statistics.pstdev(values),
        "p50_us": nearest_rank(values, 0.50),
        "p95_us": nearest_rank(values, 0.95),
        "p99_us": nearest_rank(values, 0.99),
        "p99_9_us": nearest_rank(values, 0.999),
        "min_us": min(values),
        "max_us": max(values),
    }


def read_configuration(bus: Bus) -> list[dict[str, int]]:
    """Read documented HLS baud and second-ID registers without modifying EEPROM."""
    configurations = []
    for servo_id in SERVO_IDS:
        results, bad, malformed, _raw_bytes = bus.read(
            servo_id, BAUD_RATE_ADDRESS, SECOND_ID_ADDRESS - BAUD_RATE_ADDRESS + 1
        )
        payload = results.get(servo_id)
        if payload is None or len(payload) != 2 or bad or malformed:
            raise RuntimeError(
                f"ID{servo_id}: failed to read baud/second-ID registers"
            )
        configurations.append(
            {
                "servo_id": servo_id,
                "baud_register_raw": payload[0],
                "second_id_raw": payload[1],
            }
        )
    return configurations


def sequential_write_round(bus: Bus) -> tuple[int, int, int]:
    """Write zero current to four IDs and wait for four status packets."""
    received = 0
    bad_checksums = 0
    malformed_packets = 0
    for servo_id in SERVO_IDS:
        bus.send(servo_id, WRITE, (GOAL_CURRENT_ADDRESS, 0, 0))
        results, bad, malformed, _raw_bytes = bus.receive_frames((servo_id,), 0)
        received += int(servo_id in results)
        bad_checksums += bad
        malformed_packets += malformed
        if servo_id not in results:
            raise RuntimeError(f"ID{servo_id}: acknowledged WRITE status missing")
    return received, bad_checksums, malformed_packets


def sync_write_round(bus: Bus) -> tuple[int, int, int]:
    """Send one broadcast zero-current SYNC WRITE without waiting for status."""
    bus.sync_write_zero_current(SERVO_IDS)
    return 0, 0, 0


def run_round(
    bus: Bus,
    sequence: int,
    iteration: int,
    mode: str,
    order_in_pair: int,
    no_reply_guard_seconds: float,
) -> dict[str, object]:
    """Measure one complete four-axis command round."""
    started_ns = time.monotonic_ns()
    received = 0
    unexpected = 0
    bad = 0
    malformed = 0
    error = ""
    try:
        if mode == "sequential_write_ack":
            received, bad, malformed = sequential_write_round(bus)
        else:
            received, bad, malformed = sync_write_round(bus)
        finished_ns = time.monotonic_ns()
        if mode == "sync_write_no_reply":
            time.sleep(no_reply_guard_seconds)
            unexpected = int(bus.serial.in_waiting)
            if unexpected:
                bus.serial.read(unexpected)
                raise RuntimeError(
                    f"SYNC WRITE unexpectedly produced {unexpected} receive bytes"
                )
    except Exception as exception:  # Preserve the row, then recover the bus.
        finished_ns = time.monotonic_ns()
        error = str(exception)
        bus.recover()
    expected = 4 if mode == "sequential_write_ack" else 0
    success = (
        not error
        and received == expected
        and unexpected == 0
        and bad == 0
        and malformed == 0
    )
    return {
        "sequence": sequence,
        "iteration": iteration,
        "mode": mode,
        "order_in_pair": order_in_pair,
        "started_ns": started_ns,
        "finished_ns": finished_ns,
        "elapsed_us": (finished_ns - started_ns) / 1000.0,
        "expected_status_packets": expected,
        "received_status_packets": received,
        "unexpected_rx_bytes": unexpected,
        "bad_checksums": bad,
        "malformed_packets": malformed,
        "success": int(success),
        "error": error,
    }


def warm_up(bus: Bus, count: int, guard_seconds: float) -> None:
    """Warm both paths without retaining their timing samples."""
    sequence = 0
    for iteration in range(1, count + 1):
        for mode in ("sequential_write_ack", "sync_write_no_reply"):
            sequence += 1
            row = run_round(
                bus, sequence, iteration, mode, 0, guard_seconds
            )
            if not row["success"]:
                raise RuntimeError(
                    f"warm-up failed: mode={mode} error={row['error']}"
                )


def parse_args() -> argparse.Namespace:
    """Parse bounded, safety-oriented benchmark arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port",
        default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00",
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--timeout-ms", type=float, default=15.0)
    parser.add_argument("--no-reply-guard-ms", type=float, default=1.0)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()
    if args.iterations <= 0 or args.iterations > 100000:
        parser.error("--iterations must be in 1..100000")
    if args.warmup < 0 or args.timeout_ms <= 0 or args.no_reply_guard_ms < 0:
        parser.error("warmup/timeout/guard arguments are outside their valid range")
    return args


def main() -> int:
    """Run a paired, order-balanced A/B test with torque disabled."""
    args = parse_args()
    output_csv = Path(args.csv).expanduser().resolve()
    output_json = Path(args.summary_json).expanduser().resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    bus = Bus(args.port, args.timeout_ms / 1000.0)
    rows: list[dict[str, object]] = []
    configuration: list[dict[str, int]] = []
    try:
        disable_and_verify(bus, SERVO_IDS)
        configuration = read_configuration(bus)
        baud_registers = {row["baud_register_raw"] for row in configuration}
        if baud_registers != {0}:
            raise RuntimeError(
                "1 Mbps benchmark requires HLS baud register raw=0 on all axes; "
                f"observed={configuration}; configuration was not modified"
            )
        print("Torque disabled and verified on IDs 3,2,0,1.", flush=True)
        print(
            "Configuration: serial=1000000 baud, "
            f"servos={configuration}, production_write=SYNC_WRITE(no reply), "
            "host_return_policy=explicit per-mode",
            flush=True,
        )
        guard_seconds = args.no_reply_guard_ms / 1000.0
        warm_up(bus, args.warmup, guard_seconds)
        sequence = 0
        for iteration in range(1, args.iterations + 1):
            # AB/BA alternation balances thermal, scheduler, and order drift.
            modes = (
                ("sequential_write_ack", "sync_write_no_reply")
                if iteration % 2
                else ("sync_write_no_reply", "sequential_write_ack")
            )
            for order_in_pair, mode in enumerate(modes, start=1):
                sequence += 1
                rows.append(
                    run_round(
                        bus,
                        sequence,
                        iteration,
                        mode,
                        order_in_pair,
                        guard_seconds,
                    )
                )
            if iteration % 100 == 0:
                failures = sum(not row["success"] for row in rows)
                print(
                    f"paired rounds: {iteration}/{args.iterations}, "
                    f"samples={len(rows)}, failures={failures}",
                    flush=True,
                )
    finally:
        try:
            bus.sync_write_zero_current(SERVO_IDS)
            disable_and_verify(bus, SERVO_IDS)
        finally:
            bus.close()

    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    mode_summaries = {}
    for mode in ("sequential_write_ack", "sync_write_no_reply"):
        selected = [row for row in rows if row["mode"] == mode]
        successful = [row for row in selected if row["success"]]
        values = [float(row["elapsed_us"]) for row in successful]
        mode_summaries[mode] = {
            "attempts": len(selected),
            "successes": len(successful),
            "failures": len(selected) - len(successful),
            "latency": summary(values) if values else None,
        }
    sequential = mode_summaries["sequential_write_ack"]["latency"]
    synchronous = mode_summaries["sync_write_no_reply"]["latency"]
    difference = None
    speedup = None
    if sequential and synchronous:
        difference = {
            key: sequential[key] - synchronous[key]
            for key in ("mean_us", "p50_us", "p95_us", "p99_us", "max_us")
        }
        speedup = sequential["mean_us"] / synchronous["mean_us"]
    result = {
        "schema_version": 1,
        "safety": {
            "torque_disabled_and_verified": True,
            "payload": "four-axis goal current = 0",
            "final_zero_current_and_disable_verified": True,
        },
        "configuration": {
            "host_serial_baud_bps": 1000000,
            "servo_registers": configuration,
            "status_return_level": {
                "kind": (
                    "host-side receive policy in the official HLS SDK; "
                    "not an HLS EEPROM register"
                ),
                "production_runtime_equivalent": (
                    "0 for broadcast SYNC WRITE: do not wait for status"
                ),
                "benchmark_sequential_equivalent": (
                    "1: wait for each unicast WRITE status"
                ),
                "benchmark_sync_equivalent": "0: broadcast SYNC WRITE has no status",
            },
            "production_feedback": "one four-axis SYNC READ per 20 ms cycle",
            "production_command": "one broadcast SYNC WRITE per 20 ms cycle; no status reply",
        },
        "design": {
            "iterations_per_mode": args.iterations,
            "warmup_per_mode": args.warmup,
            "order": "paired AB/BA alternating",
            "clock": "time.monotonic_ns",
            "sequential_mode": "four WRITE instructions; wait for four status packets",
            "sync_mode": "one broadcast SYNC WRITE; no status packet",
        },
        "modes": mode_summaries,
        "sequential_minus_sync": difference,
        "mean_speedup_ratio": speedup,
        "csv": str(output_csv),
    }
    output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if any(details["failures"] for details in mode_summaries.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
