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

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('bangboo_body'))
    body_cfg = str(share / 'config' / 'body_control.yaml')
    ear_cfg = str(share / 'config' / 'ear_servo_control.yaml')
    esp_cfg = str(share / 'config' / 'esp32_serial.yaml')
    audio_cfg = str(share / 'config' / 'raspi_audio.yaml')
    can_if = LaunchConfiguration('can_interface')
    nodes = [
        Node(
            package='bangboo_body',
            executable='dm_motors_node',
            parameters=[
                body_cfg,
                {
                    'can_interface': can_if,
                    'realtime_cpu': ParameterValue(
                        LaunchConfiguration('can_realtime_cpu'), value_type=int
                    ),
                },
            ],
            output='screen',
            emulate_tty=True,
        ),
        Node(
            package='bangboo_body',
            executable='esp32_serial_node',
            parameters=[
                esp_cfg,
                {
                    'port': LaunchConfiguration('esp32_port'),
                    'baud_rate': ParameterValue(
                        LaunchConfiguration('baud_rate'), value_type=int
                    ),
                    'enable_speaker_output': False,
                },
            ],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(LaunchConfiguration('start_esp32_node')),
        ),
        Node(
            package='bangboo_body',
            executable='raspi_audio_node',
            parameters=[
                audio_cfg,
                {
                    'device': LaunchConfiguration('audio_device'),
                    'realtime_cpu': ParameterValue(
                        LaunchConfiguration('audio_realtime_cpu'), value_type=int
                    ),
                },
            ],
            condition=IfCondition(LaunchConfiguration('start_audio_node')),
            output='screen',
            emulate_tty=True,
            respawn=True,
            respawn_delay=0.5,
        ),
        Node(
            package='bangboo_body',
            executable='ear_servo_control_node',
            parameters=[
                ear_cfg,
                {
                    'target_topic': '/ear_servo/target',
                    'command_topic': '/ear_servo/command',
                    'status_topic': '/ear_servo/status',
                    'open_control_terminal': False,
                    'realtime_cpu': ParameterValue(
                        LaunchConfiguration('ear_realtime_cpu'), value_type=int
                    ),
                    'latency_recording_enabled': ParameterValue(
                        LaunchConfiguration('ear_latency_recording_enabled'),
                        value_type=bool,
                    ),
                    'latency_csv_path': LaunchConfiguration(
                        'ear_latency_csv_path'
                    ),
                },
            ],
            output='screen',
            emulate_tty=True,
        ),
        Node(
            package='bangboo_body',
            executable='body_control_node',
            parameters=[body_cfg, {'open_feedback_terminal': False}],
            output='screen',
            emulate_tty=True,
        ),
        Node(
            package='bangboo_body',
            executable='hardware_event_collector.py',
            arguments=[
                '--output-dir',
                LaunchConfiguration('hardware_event_output_dir'),
                '--report-period',
                LaunchConfiguration('hardware_event_report_period'),
                '--feedback-gap-ms',
                LaunchConfiguration('hardware_event_feedback_gap_ms'),
                '--can-capture-gap-ms',
                LaunchConfiguration('hardware_event_can_capture_gap_ms'),
                '--can-interface',
                can_if,
                '--dm-current-a-per-nm',
                LaunchConfiguration('dm_current_a_per_nm'),
            ],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(
                LaunchConfiguration('hardware_event_recording_enabled')
            ),
        ),
        Node(
            package='bangboo_body',
            executable='camera_node',
            parameters=[
                body_cfg,
                {'show_window': False, 'publish_image_info': False},
            ],
            output='screen',
            emulate_tty=True,
            condition=IfCondition(LaunchConfiguration('start_camera_node')),
        ),
    ]
    return LaunchDescription(
        [
            DeclareLaunchArgument('can_interface', default_value='can0'),
            DeclareLaunchArgument('can_realtime_cpu', default_value='0'),
            DeclareLaunchArgument('ear_realtime_cpu', default_value='1'),
            DeclareLaunchArgument('audio_realtime_cpu', default_value='3'),
            DeclareLaunchArgument('esp32_port', default_value='auto'),
            DeclareLaunchArgument('baud_rate', default_value='115200'),
            DeclareLaunchArgument(
                'audio_device', default_value='hw:CARD=MAX98357A,DEV=0'
            ),
            DeclareLaunchArgument('start_audio_node', default_value='true'),
            DeclareLaunchArgument('start_esp32_node', default_value='false'),
            DeclareLaunchArgument('start_camera_node', default_value='false'),
            DeclareLaunchArgument(
                'ear_latency_recording_enabled', default_value='false'
            ),
            DeclareLaunchArgument(
                'ear_latency_csv_path',
                default_value='/tmp/ear_servo_latency.csv',
            ),
            DeclareLaunchArgument(
                'hardware_event_recording_enabled', default_value='false'
            ),
            DeclareLaunchArgument(
                'hardware_event_output_dir',
                default_value='/tmp/bangboo-hardware-events',
            ),
            DeclareLaunchArgument(
                'hardware_event_report_period', default_value='10.0'
            ),
            DeclareLaunchArgument(
                'hardware_event_feedback_gap_ms', default_value='50.0'
            ),
            DeclareLaunchArgument(
                'hardware_event_can_capture_gap_ms', default_value='100.0'
            ),
            DeclareLaunchArgument('dm_current_a_per_nm', default_value='3.75'),
            TimerAction(period=1.0, actions=nodes),
        ]
    )
