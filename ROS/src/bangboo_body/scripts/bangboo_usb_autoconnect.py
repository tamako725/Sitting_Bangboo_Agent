#!/usr/bin/env python3

# Copyright 2026 zero
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ESP32_KEYWORDS = ('espressif', 'esp32', 'usb_jtag_serial')
CAN_KEYWORDS = ('canable', 'usb2can', 'candlelight', 'openlight', 'slcan')


def run(cmd, check=True):
    print('+ ' + ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=check)


def list_by_id_devices():
    by_id = Path('/dev/serial/by-id')
    if not by_id.exists():
        return []
    return sorted(p for p in by_id.iterdir() if p.exists() or p.is_symlink())


def match_device(devices, keywords):
    matches = []
    for path in devices:
        name = path.name.lower()
        if any(keyword in name for keyword in keywords):
            matches.append(path)
    return matches


def choose_one(label, matches):
    if not matches:
        return None
    if len(matches) > 1:
        print(f'ERROR: multiple {label} devices found:', file=sys.stderr)
        for item in matches:
            print(f'  {item} -> {item.resolve()}', file=sys.stderr)
        print(f'Pass --{label}-port explicitly.', file=sys.stderr)
        sys.exit(2)
    return matches[0]


def device_target(path):
    try:
        return str(path.resolve())
    except FileNotFoundError:
        return str(path)


def chmod_if_requested(path, mode):
    if not mode:
        return
    target = device_target(path)
    run(['chmod', mode, target], check=False)


def link_exists(interface):
    return subprocess.run(
        ['ip', 'link', 'show', interface],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def setup_slcan(can_port, interface, slcan_speed, uart_speed, chmod_mode):
    slcand = shutil.which('slcand')
    ip = shutil.which('ip')
    if not ip:
        print('ERROR: ip command not found; cannot configure CAN interface.', file=sys.stderr)
        return 1
    if not slcand:
        print('ERROR: slcand not found. Install can-utils first:', file=sys.stderr)
        print('  sudo apt install can-utils', file=sys.stderr)
        return 1

    chmod_if_requested(can_port, chmod_mode)

    if link_exists(interface):
        run([ip, 'link', 'set', interface, 'down'], check=False)
        run(['pkill', '-f', f'slcand.*{interface}'], check=False)
    else:
        run(['pkill', '-f', f'slcand.*{interface}'], check=False)

    run([slcand, '-o', '-c', '-f', slcan_speed, '-S', uart_speed, str(can_port), interface])
    run([ip, 'link', 'set', interface, 'txqueuelen', '1000'])
    run([ip, 'link', 'set', interface, 'up'])
    run([ip, 'link', 'show', interface], check=False)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description='Auto-detect Bangboo ESP32-S3 and CANable/USB2CAN serial devices.'
    )
    parser.add_argument('--esp32-port', default='auto', help='ESP32 serial device or auto.')
    parser.add_argument(
        '--can-port', default='auto', help='CANable/USB2CAN serial device or auto.'
    )
    parser.add_argument(
        '--can-interface', default='can0', help='SocketCAN interface name to create.'
    )
    parser.add_argument('--slcan-speed', default='-s8', help='slcand CAN speed option, -s8 is 1 Mbps.')
    parser.add_argument('--uart-speed', default='1000000', help='slcand UART speed in baud.')
    parser.add_argument(
        '--chmod',
        default='666',
        help='Temporary chmod mode for detected tty devices; set empty to disable.',
    )
    parser.add_argument(
        '--detect-only',
        action='store_true',
        help='Only print detected devices; do not run slcand/ip.',
    )
    args = parser.parse_args()

    devices = list_by_id_devices()
    if not devices:
        print('ERROR: no /dev/serial/by-id devices found.', file=sys.stderr)
        return 2

    print('Detected serial devices:')
    for dev in devices:
        print(f'  {dev} -> {device_target(dev)}')

    esp32 = (
        Path(args.esp32_port)
        if args.esp32_port != 'auto'
        else choose_one('esp32', match_device(devices, ESP32_KEYWORDS))
    )
    can = (
        Path(args.can_port)
        if args.can_port != 'auto'
        else choose_one('can', match_device(devices, CAN_KEYWORDS))
    )

    if esp32:
        print(f'ESP32 port: {esp32} -> {device_target(esp32)}')
    else:
        print('WARNING: ESP32 device was not found.', file=sys.stderr)

    if can:
        print(f'CAN adapter port: {can} -> {device_target(can)}')
    else:
        print('WARNING: CAN adapter device was not found.', file=sys.stderr)
        return 2

    if args.detect_only:
        return 0

    if esp32:
        chmod_if_requested(esp32, args.chmod)
    return setup_slcan(can, args.can_interface, args.slcan_speed, args.uart_speed, args.chmod)


if __name__ == '__main__':
    sys.exit(main())
