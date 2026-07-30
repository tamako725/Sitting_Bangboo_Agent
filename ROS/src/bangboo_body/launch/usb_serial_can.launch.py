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
from launch.actions import DeclareLaunchArgument
from launch.actions import ExecuteProcess
from launch.actions import TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_share = get_package_share_directory('bangboo_body')
    esp32_config = os.path.join(package_share, 'config', 'esp32_serial.yaml')
    can_config = os.path.join(package_share, 'config', 'can_bridge.yaml')

    return LaunchDescription(
        [
            DeclareLaunchArgument('can_interface', default_value='can0'),
            DeclareLaunchArgument('slcan_speed', default_value='-s8'),
            DeclareLaunchArgument('chmod', default_value='666'),
            DeclareLaunchArgument('esp32_port', default_value='auto'),
            DeclareLaunchArgument('baud_rate', default_value='115200'),
            DeclareLaunchArgument('can_keyboard', default_value='false'),
            ExecuteProcess(
                cmd=[
                    'ros2',
                    'run',
                    'bangboo_body',
                    'bangboo_usb_autoconnect.py',
                    '--can-interface',
                    LaunchConfiguration('can_interface'),
                    ['--slcan-speed=', LaunchConfiguration('slcan_speed')],
                    '--chmod',
                    LaunchConfiguration('chmod'),
                ],
                output='screen',
            ),
            TimerAction(
                period=2.0,
                actions=[
                    Node(
                        package='bangboo_body',
                        executable='can_bridge_node',
                        name='can_bridge_node',
                        output='screen',
                        emulate_tty=True,
                        parameters=[
                            can_config,
                            {
                                'interface_name': LaunchConfiguration('can_interface'),
                                'enable_keyboard': ParameterValue(
                                    LaunchConfiguration('can_keyboard'), value_type=bool
                                ),
                            },
                        ],
                    ),
                    Node(
                        package='bangboo_body',
                        executable='esp32_serial_node',
                        name='esp32_serial_node',
                        output='screen',
                        emulate_tty=True,
                        parameters=[
                            esp32_config,
                            {
                                'port': LaunchConfiguration('esp32_port'),
                                'baud_rate': ParameterValue(
                                    LaunchConfiguration('baud_rate'), value_type=int
                                ),
                            },
                        ],
                    ),
                ],
            ),
        ]
    )
