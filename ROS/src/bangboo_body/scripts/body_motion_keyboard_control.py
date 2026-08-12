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

import sys
import termios
import tty

import rclpy
from std_msgs.msg import String

COMMANDS = {
    'r': ('reset', 'reset'),
    'R': ('reset', 'reset'),
    '0': ('calibrate', 'calibrate'),
    '1': ('idle', 'idle'),
    '2': ('sleepy', 'sleepy'),
    '3': ('alert', 'alert'),
    '4': ('protest', 'protest'),
    '5': ('happy', 'happy'),
    ' ': ('stop', 'stop'),
}


def publish(pub, data):
    msg = String()
    msg.data = data
    pub.publish(msg)


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else 'body_motion/keyboard'
    rclpy.init()
    node = rclpy.create_node('body_motion_keyboard_control')
    pub = node.create_publisher(String, topic, 10)

    old = termios.tcgetattr(sys.stdin)
    print('Body motion window')
    print('R: reset body target to 0,0,0')
    print('0: run body calibration motion')
    print('1: run standby idle motion')
    print('2: run sleepy motion')
    print('3: run alert peek motion')
    print('4: run startled/protest motion')
    print('5: run happy welcome motion')
    print('Space: stop motion / body STOP')
    print('Q: quit this keyboard window')
    try:
        tty.setcbreak(sys.stdin.fileno())
        while rclpy.ok():
            ch = sys.stdin.read(1)
            if ch in COMMANDS:
                command, label = COMMANDS[ch]
                publish(pub, command)
                rclpy.spin_once(node, timeout_sec=0.0)
                print(label)
            elif ch in ('q', 'Q'):
                break
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
