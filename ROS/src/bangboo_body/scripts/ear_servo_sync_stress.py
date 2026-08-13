#!/usr/bin/env python3
"""Stress-test Feetech single and synchronous reads with servo torque disabled."""

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import serial


HEADER = b'\xff\xff'
BROADCAST_ID = 0xFE
READ = 0x02
WRITE = 0x03
SYNC_READ = 0x82
SYNC_WRITE = 0x83
TORQUE_ENABLE_ADDRESS = 40
GOAL_CURRENT_ADDRESS = 44
PRESENT_POSITION_ADDRESS = 56
PRESENT_CURRENT_ADDRESS = 69
PRESENT_TELEMETRY_LENGTH = 15
DEFAULT_MISSING_ID = 253


def packet(servo_id, instruction, parameters):
    body = bytes((servo_id, len(parameters) + 2, instruction)) + bytes(parameters)
    return HEADER + body + bytes((~sum(body) & 0xFF,))


class Bus:
    def __init__(self, port, timeout):
        self.serial = serial.Serial(
            port, 1_000_000, timeout=0, write_timeout=timeout, exclusive=True)
        self.timeout = timeout
        self.buffer = bytearray()

    def close(self):
        self.serial.close()

    def recover(self):
        started = time.monotonic()
        self.buffer.clear()
        self.serial.reset_input_buffer()
        quiet_until = time.monotonic() + 0.003
        while time.monotonic() < quiet_until:
            waiting = self.serial.in_waiting
            if waiting:
                self.serial.read(waiting)
                quiet_until = time.monotonic() + 0.003
            else:
                time.sleep(0.0002)
        self.serial.reset_input_buffer()
        return time.monotonic() - started

    def send(self, servo_id, instruction, parameters):
        self.serial.write(packet(servo_id, instruction, parameters))
        self.serial.flush()

    def receive_frames(self, expected_ids, parameter_count):
        expected_size = parameter_count + 6
        results = {}
        bad_checksums = 0
        malformed = 0
        raw_bytes = 0
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline and len(results) < len(expected_ids):
            while True:
                header = self.buffer.find(HEADER)
                if header < 0:
                    if self.buffer.endswith(b'\xff'):
                        self.buffer[:] = b'\xff'
                    else:
                        self.buffer.clear()
                    break
                if header:
                    del self.buffer[:header]
                if len(self.buffer) < 4:
                    break
                frame_size = self.buffer[3] + 4
                if frame_size != expected_size:
                    malformed += 1
                    del self.buffer[0]
                    continue
                if len(self.buffer) < frame_size:
                    break
                frame = bytes(self.buffer[:frame_size])
                expected_checksum = ~sum(frame[2:-1]) & 0xFF
                if frame[-1] != expected_checksum:
                    bad_checksums += 1
                    del self.buffer[0]
                    continue
                del self.buffer[:frame_size]
                servo_id = frame[2]
                if servo_id not in expected_ids or servo_id in results or frame[4] != 0:
                    malformed += 1
                    continue
                results[servo_id] = frame[5:-1]
            if len(results) == len(expected_ids):
                break
            waiting = self.serial.in_waiting
            if waiting:
                chunk = self.serial.read(waiting)
                raw_bytes += len(chunk)
                self.buffer.extend(chunk)
            else:
                time.sleep(0.0001)
        return results, bad_checksums, malformed, raw_bytes

    def read(self, servo_id, address, length):
        self.send(servo_id, READ, (address, length))
        return self.receive_frames((servo_id,), length)

    def sync_read(self, ids, address, length):
        self.send(BROADCAST_ID, SYNC_READ, (address, length, *ids))
        return self.receive_frames(tuple(ids), length)

    def sync_write_zero_current(self, ids):
        parameters = [GOAL_CURRENT_ADDRESS, 2]
        for servo_id in ids:
            parameters.extend((servo_id, 0, 0))
        self.send(BROADCAST_ID, SYNC_WRITE, parameters)

    def write_byte(self, servo_id, address, value):
        self.send(servo_id, WRITE, (address, value))
        return self.receive_frames((servo_id,), 0)


def disable_and_verify(bus, ids):
    for servo_id in ids:
        results, _, _, _ = bus.write_byte(servo_id, TORQUE_ENABLE_ADDRESS, 0)
        if servo_id not in results:
            raise RuntimeError(f'ID{servo_id}: torque-disable write was not acknowledged')
    for servo_id in ids:
        results, _, _, _ = bus.read(servo_id, TORQUE_ENABLE_ADDRESS, 1)
        if results.get(servo_id) != b'\x00':
            raise RuntimeError(f'ID{servo_id}: torque-disable verification failed')


def run_case(bus, name, count, operation, expected_ids, interval):
    latencies = []
    failures = 0
    partial = 0
    bad_checksums = 0
    malformed = 0
    total_raw_bytes = 0
    missing = {servo_id: 0 for servo_id in expected_ids}
    started = time.monotonic()
    for iteration in range(count):
        transaction_started = time.monotonic()
        results, bad, malformed_count, raw_bytes = operation()
        elapsed_ms = (time.monotonic() - transaction_started) * 1000.0
        bad_checksums += bad
        malformed += malformed_count
        total_raw_bytes += raw_bytes
        if len(results) == len(expected_ids):
            latencies.append(elapsed_ms)
        else:
            failures += 1
            if results:
                partial += 1
            for servo_id in expected_ids:
                if servo_id not in results:
                    missing[servo_id] += 1
            bus.recover()
        if interval:
            time.sleep(interval)
        if (iteration + 1) % 250 == 0:
            print(f'  {name}: {iteration + 1}/{count}, failures={failures}', flush=True)
    duration = time.monotonic() - started
    success = count - failures
    latency = 'n/a'
    if latencies:
        latency = (
            f'avg={statistics.fmean(latencies):.3f}ms '
            f'p99={sorted(latencies)[max(0, int(len(latencies) * 0.99) - 1)]:.3f}ms '
            f'max={max(latencies):.3f}ms')
    print(
        f'{name}: success={success}/{count} ({success / count:.2%}), failures={failures}, '
        f'partial={partial}, checksum={bad_checksums}, malformed={malformed}, '
        f'missing={missing}, latency[{latency}], bytes={total_raw_bytes}, '
        f'duration={duration:.2f}s', flush=True)


def run_mixed_case(bus, ids, count, period):
    failures = 0
    position_failures = 0
    current_failures = 0
    bad_checksums = 0
    malformed = 0
    cycle_latencies = []
    next_cycle = time.monotonic()
    for iteration in range(count):
        started = time.monotonic()
        position, bad, bad_length, _ = bus.sync_read(
            ids, PRESENT_POSITION_ADDRESS, 4)
        bad_checksums += bad
        malformed += bad_length
        current, bad, bad_length, _ = bus.sync_read(ids, PRESENT_CURRENT_ADDRESS, 2)
        bad_checksums += bad
        malformed += bad_length
        bus.sync_write_zero_current(ids)
        position_ok = len(position) == len(ids)
        current_ok = len(current) == len(ids)
        if not position_ok or not current_ok:
            failures += 1
            position_failures += int(not position_ok)
            current_failures += int(not current_ok)
            bus.recover()
        cycle_latencies.append((time.monotonic() - started) * 1000.0)
        next_cycle += period
        delay = next_cycle - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_cycle = time.monotonic()
        if (iteration + 1) % 250 == 0:
            print(f'  mixed-control-cycle: {iteration + 1}/{count}, failures={failures}', flush=True)
    ordered = sorted(cycle_latencies)
    print(
        f'mixed-control-cycle: success={count - failures}/{count} '
        f'({(count - failures) / count:.2%}), failures={failures}, '
        f'position_failures={position_failures}, current_failures={current_failures}, '
        f'checksum={bad_checksums}, malformed={malformed}, '
        f'latency[avg={statistics.fmean(cycle_latencies):.3f}ms '
        f'p99={ordered[max(0, int(len(ordered) * 0.99) - 1)]:.3f}ms '
        f'max={max(cycle_latencies):.3f}ms]', flush=True)


TIMEOUT_CSV_FIELDS = (
    'sequence', 'burst_size', 'repetition', 'phase', 'expected_timeout',
    'scheduled_ns', 'woke_ns', 'read_started_ns', 'read_finished_ns',
    'recover_finished_ns', 'write_finished_ns', 'cycle_finished_ns',
    'wake_jitter_us', 'read_us', 'recover_us', 'write_us', 'cycle_us',
    'deadline_slack_us', 'received_count', 'received_real_count',
    'missing_ids', 'bad_checksums', 'malformed', 'raw_bytes', 'write_attempted',
    'outcome_ok',
)


def nearest_rank(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def wait_until_ns(scheduled_ns):
    delay_ns = scheduled_ns - time.monotonic_ns()
    if delay_ns > 0:
        time.sleep(delay_ns / 1_000_000_000.0)
    return time.monotonic_ns()


def run_timeout_cycle(
        bus, real_ids, missing_id, burst_size, repetition, phase,
        expected_timeout, scheduled_ns, period_ns, sequence):
    woke_ns = wait_until_ns(scheduled_ns)
    requested_ids = (*real_ids, missing_id) if expected_timeout else real_ids
    read_started_ns = time.monotonic_ns()
    results, bad_checksums, malformed, raw_bytes = bus.sync_read(
        requested_ids, PRESENT_POSITION_ADDRESS, PRESENT_TELEMETRY_LENGTH)
    read_finished_ns = time.monotonic_ns()

    received_real = sum(servo_id in results for servo_id in real_ids)
    missing_ids = [servo_id for servo_id in requested_ids if servo_id not in results]
    recover_finished_ns = read_finished_ns
    if len(results) != len(requested_ids):
        bus.recover()
        recover_finished_ns = time.monotonic_ns()

    write_finished_ns = recover_finished_ns
    if not expected_timeout and received_real == len(real_ids):
        bus.sync_write_zero_current(real_ids)
        write_finished_ns = time.monotonic_ns()
    cycle_finished_ns = time.monotonic_ns()

    if expected_timeout:
        outcome_ok = (
            received_real == len(real_ids)
            and missing_id not in results
            and missing_ids == [missing_id]
            and bad_checksums == 0
            and malformed == 0
        )
    else:
        outcome_ok = (
            received_real == len(real_ids)
            and not missing_ids
            and bad_checksums == 0
            and malformed == 0
        )

    return {
        'sequence': sequence,
        'burst_size': burst_size,
        'repetition': repetition,
        'phase': phase,
        'expected_timeout': int(expected_timeout),
        'scheduled_ns': scheduled_ns,
        'woke_ns': woke_ns,
        'read_started_ns': read_started_ns,
        'read_finished_ns': read_finished_ns,
        'recover_finished_ns': recover_finished_ns,
        'write_finished_ns': write_finished_ns,
        'cycle_finished_ns': cycle_finished_ns,
        'wake_jitter_us': (woke_ns - scheduled_ns) / 1000.0,
        'read_us': (read_finished_ns - read_started_ns) / 1000.0,
        'recover_us': (recover_finished_ns - read_finished_ns) / 1000.0,
        'write_us': (write_finished_ns - recover_finished_ns) / 1000.0,
        'cycle_us': (cycle_finished_ns - woke_ns) / 1000.0,
        'deadline_slack_us': (scheduled_ns + period_ns - cycle_finished_ns) / 1000.0,
        'received_count': len(results),
        'received_real_count': received_real,
        'missing_ids': ';'.join(str(servo_id) for servo_id in missing_ids),
        'bad_checksums': bad_checksums,
        'malformed': malformed,
        'raw_bytes': raw_bytes,
        'write_attempted': int(not expected_timeout and received_real == len(real_ids)),
        'outcome_ok': int(outcome_ok),
    }


def validate_missing_id(bus, real_ids, missing_id):
    if missing_id in real_ids or not 0 <= missing_id < BROADCAST_ID:
        raise ValueError(f'--missing-id must be in 0..253 and not one of {real_ids}')
    results, bad_checksums, malformed, _ = bus.sync_read(
        (missing_id,), PRESENT_POSITION_ADDRESS, PRESENT_TELEMETRY_LENGTH)
    bus.recover()
    if missing_id in results:
        raise RuntimeError(
            f'ID{missing_id} responded and is not safe to use as the injected missing ID')
    if bad_checksums or malformed:
        raise RuntimeError(
            f'missing-ID preflight received invalid traffic: checksum={bad_checksums} '
            f'malformed={malformed}')
    print(f'Missing-ID preflight passed: ID{missing_id} did not respond.', flush=True)


def run_timeout_fault_test(
        bus, real_ids, missing_id, repetitions, period, rows):
    period_ns = int(period * 1_000_000_000)
    sequence = 0
    next_cycle_ns = time.monotonic_ns()
    for burst_size in (1, 2, 5):
        print(
            f'Running timeout bursts: consecutive={burst_size}, repetitions={repetitions}',
            flush=True)
        for repetition in range(1, repetitions + 1):
            sequence += 1
            rows.append(run_timeout_cycle(
                bus, real_ids, missing_id, burst_size, repetition, 'precheck',
                False, next_cycle_ns, period_ns, sequence))
            next_cycle_ns += period_ns

            for timeout_index in range(1, burst_size + 1):
                sequence += 1
                rows.append(run_timeout_cycle(
                    bus, real_ids, missing_id, burst_size, repetition,
                    f'timeout_{timeout_index}_of_{burst_size}', True,
                    next_cycle_ns, period_ns, sequence))
                next_cycle_ns += period_ns

            sequence += 1
            rows.append(run_timeout_cycle(
                bus, real_ids, missing_id, burst_size, repetition, 'recovery',
                False, next_cycle_ns, period_ns, sequence))
            next_cycle_ns += period_ns
        timeout_rows = [
            row for row in rows
            if row['burst_size'] == burst_size and row['expected_timeout'] == 1
        ]
        recovery_rows = [
            row for row in rows
            if row['burst_size'] == burst_size and row['phase'] == 'recovery'
        ]
        precheck_rows = [
            row for row in rows
            if row['burst_size'] == burst_size and row['phase'] == 'precheck'
        ]
        print_timeout_summary(burst_size, precheck_rows, timeout_rows, recovery_rows)
    failed_rows = [row for row in rows if not row['outcome_ok']]
    if failed_rows:
        raise RuntimeError(
            f'timeout test had {len(failed_rows)} unexpected cycles; inspect the CSV')


def print_timeout_summary(burst_size, precheck_rows, timeout_rows, recovery_rows):
    def latency(name, rows):
        values = [row[name] / 1000.0 for row in rows]
        return (
            f'avg={statistics.fmean(values):.3f}ms '
            f'p99={nearest_rank(values, 0.99):.3f}ms max={max(values):.3f}ms')

    timeout_ok = sum(row['outcome_ok'] for row in timeout_rows)
    precheck_ok = sum(row['outcome_ok'] for row in precheck_rows)
    recovery_ok = sum(row['outcome_ok'] for row in recovery_rows)
    deadline_misses = sum(row['deadline_slack_us'] < 0 for row in timeout_rows)
    print(
        f'consecutive-{burst_size}: precheck={precheck_ok}/{len(precheck_rows)} '
        f'expected_timeouts={timeout_ok}/{len(timeout_rows)} '
        f'recovery={recovery_ok}/{len(recovery_rows)} deadline_misses={deadline_misses} '
        f'timeout_read[{latency("read_us", timeout_rows)}] '
        f'timeout_recover[{latency("recover_us", timeout_rows)}] '
        f'timeout_cycle[{latency("cycle_us", timeout_rows)}] '
        f'recovery_read[{latency("read_us", recovery_rows)}]',
        flush=True)


def write_timeout_csv(path, rows):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=TIMEOUT_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Timeout test CSV written: {output_path} rows={len(rows)}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--port', default='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79030534-if00')
    parser.add_argument('--mode', choices=('timeout', 'legacy'), default='timeout')
    parser.add_argument('--timeout-ms', type=float, default=15.0)
    parser.add_argument('--interval-ms', type=float, default=2.0)
    parser.add_argument('--period-ms', type=float, default=20.0)
    parser.add_argument('--repetitions', type=int, default=50)
    parser.add_argument('--missing-id', type=int, default=DEFAULT_MISSING_ID)
    parser.add_argument(
        '--csv', default='/tmp/ear_servo_timeout.csv',
        help='per-cycle output for timeout mode')
    args = parser.parse_args()
    if args.timeout_ms <= 0 or args.period_ms <= 0 or args.repetitions <= 0:
        parser.error('--timeout-ms, --period-ms, and --repetitions must be positive')
    ids = (3, 2, 0, 1)
    bus = Bus(args.port, args.timeout_ms / 1000.0)
    timeout_rows = []
    try:
        disable_and_verify(bus, ids)
        print('Torque disabled and verified on IDs 3,2,0,1.', flush=True)
        bus.sync_write_zero_current(ids)
        if args.mode == 'timeout':
            validate_missing_id(bus, ids, args.missing_id)
            run_timeout_fault_test(
                bus, ids, args.missing_id, args.repetitions,
                args.period_ms / 1000.0, timeout_rows)
        else:
            interval = args.interval_ms / 1000.0
            for servo_id in ids:
                run_case(
                    bus, f'normal-read-ID{servo_id}', 250,
                    lambda servo_id=servo_id: bus.read(
                        servo_id, PRESENT_POSITION_ADDRESS, 4),
                    (servo_id,), interval)
            for servo_id in ids:
                run_case(
                    bus, f'sync-read-1-ID{servo_id}', 250,
                    lambda servo_id=servo_id: bus.sync_read(
                        (servo_id,), PRESENT_POSITION_ADDRESS, 4),
                    (servo_id,), interval)
            for pair in ((3, 2), (0, 1)):
                run_case(
                    bus, f'sync-read-2-{pair[0]}-{pair[1]}', 500,
                    lambda pair=pair: bus.sync_read(pair, PRESENT_POSITION_ADDRESS, 4),
                    pair, interval)
            run_case(
                bus, 'sync-read-4', 1000,
                lambda: bus.sync_read(ids, PRESENT_POSITION_ADDRESS, 4), ids, interval)
            run_mixed_case(bus, ids, 1000, 0.02)
    finally:
        try:
            disable_and_verify(bus, ids)
        finally:
            bus.close()
            if timeout_rows:
                write_timeout_csv(args.csv, timeout_rows)


if __name__ == '__main__':
    main()
