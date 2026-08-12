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
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config_file = os.path.join(
        get_package_share_directory('bangboo_body'),
        'config',
        'esp32_serial.yaml',
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument('port', default_value='auto'),
            DeclareLaunchArgument('baud_rate', default_value='115200'),
            DeclareLaunchArgument('enable_audio', default_value='true'),
            DeclareLaunchArgument('show_audio_window', default_value='true'),
            DeclareLaunchArgument('open_audio_terminal', default_value='true'),
            DeclareLaunchArgument('display_command_topic', default_value='esp32/display_command'),
            DeclareLaunchArgument('speaker_command_topic', default_value='esp32/speaker_command'),
            DeclareLaunchArgument('test_image_path', default_value=''),
            DeclareLaunchArgument('test_audio_path', default_value=''),
            DeclareLaunchArgument('default_brightness', default_value='50'),
            DeclareLaunchArgument('default_volume', default_value='60'),
            Node(
                package='bangboo_body',
                executable='esp32_serial_node',
                name='esp32_serial_node',
                output='screen',
                emulate_tty=True,
                parameters=[
                    config_file,
                    {
                        'port': LaunchConfiguration('port'),
                        'baud_rate': ParameterValue(
                            LaunchConfiguration('baud_rate'), value_type=int
                        ),
                        'enable_audio': ParameterValue(
                            LaunchConfiguration('enable_audio'), value_type=bool
                        ),
                        'show_audio_window': ParameterValue(
                            LaunchConfiguration('show_audio_window'), value_type=bool
                        ),
                        'open_audio_terminal': ParameterValue(
                            LaunchConfiguration('open_audio_terminal'), value_type=bool
                        ),
                        'display_command_topic': LaunchConfiguration('display_command_topic'),
                        'speaker_command_topic': LaunchConfiguration('speaker_command_topic'),
                        'test_image_path': LaunchConfiguration('test_image_path'),
                        'test_audio_path': LaunchConfiguration('test_audio_path'),
                        'default_brightness': ParameterValue(
                            LaunchConfiguration('default_brightness'), value_type=int
                        ),
                        'default_volume': ParameterValue(
                            LaunchConfiguration('default_volume'), value_type=int
                        ),
                    },
                ],
            )
        ]
    )
