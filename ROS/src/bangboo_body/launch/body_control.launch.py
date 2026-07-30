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

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('bangboo_body')
    config_file = os.path.join(
        package_share,
        'config',
        'body_control.yaml',
    )
    esp32_config_file = os.path.join(
        package_share,
        'config',
        'esp32_serial.yaml',
    )

    return LaunchDescription(
        [
            Node(
                package='bangboo_body',
                executable='dm_motor_node',
                name='yaw_dm_motor',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='dm_motor_node',
                name='roll_dm_motor',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='dm_motor_node',
                name='pitch_dm_motor',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='controller_node',
                name='yaw_torque_feedforward_controller',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='controller_node',
                name='roll_torque_feedforward_controller',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='controller_node',
                name='pitch_torque_feedforward_controller',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='body_control_node',
                name='body_control_node',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='camera_node',
                name='camera_node',
                output='screen',
                emulate_tty=True,
                parameters=[config_file],
            ),
            Node(
                package='bangboo_body',
                executable='esp32_serial_node',
                name='esp32_serial_node',
                output='screen',
                emulate_tty=True,
                parameters=[esp32_config_file],
            ),
        ]
    )
