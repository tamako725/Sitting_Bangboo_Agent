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
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


AGENT_DIR_NAME = 'Bangboo_Rule_Based_Agent-Head_with_sim'


def find_agent_root(package_share):
    configured = os.environ.get('BANGBOO_AGENT_ROOT', '')
    candidates = [Path(configured)] if configured else []
    for origin in (Path.cwd(), Path(package_share).resolve()):
        candidates.extend(parent / AGENT_DIR_NAME for parent in (origin, *origin.parents))
        candidates.extend(parent.parent / AGENT_DIR_NAME for parent in (origin, *origin.parents))
    for candidate in candidates:
        if (candidate / 'bombu_live_demo.py').is_file():
            return candidate.resolve()
    raise RuntimeError(
        f'Cannot find {AGENT_DIR_NAME}; set BANGBOO_AGENT_ROOT to its absolute path.')


def generate_launch_description():
    share = Path(get_package_share_directory('bangboo_body'))
    agent_root = find_agent_root(share)
    python = agent_root / '.venv' / 'bin' / 'python3'
    python_executable = str(python) if python.is_file() else 'python3'
    agent_cfg = str(share / 'config' / 'bangboo_agent.yaml')
    body_cfg = str(share / 'config' / 'body_control.yaml')
    can_cfg = str(share / 'config' / 'can_bridge.yaml')
    esp_cfg = str(share / 'config' / 'esp32_serial.yaml')
    can_if = LaunchConfiguration('can_interface')

    body_nodes = [
        Node(package='bangboo_body', executable='dm_motor_node', name=f'{axis}_dm_motor',
             parameters=[body_cfg], output='screen', emulate_tty=True)
        for axis in ('yaw', 'roll', 'pitch')
    ] + [
        Node(package='bangboo_body', executable='controller_node',
             name=f'{axis}_torque_feedforward_controller', parameters=[body_cfg],
             output='screen', emulate_tty=True)
        for axis in ('yaw', 'roll', 'pitch')
    ]

    nodes = [
        Node(package='bangboo_body', executable='can_bridge_node', parameters=[can_cfg, {
            'interface_name': can_if, 'enable_keyboard': False,
        }], output='screen', emulate_tty=True),
        Node(package='bangboo_body', executable='esp32_serial_node', parameters=[esp_cfg, {
            'port': LaunchConfiguration('esp32_port'),
            'baud_rate': ParameterValue(LaunchConfiguration('baud_rate'), value_type=int),
        }], output='screen', emulate_tty=True),
        *body_nodes,
        Node(package='bangboo_body', executable='body_control_node',
             parameters=[body_cfg, {'open_feedback_terminal': False}],
             output='screen', emulate_tty=True),
        Node(package='bangboo_body', executable='body_motion_runtime.py',
             parameters=[body_cfg, {
                 'agent_root': str(agent_root),
                 'open_control_terminal': False,
                 'publish_esp32_expression': True,
                 'playback_rate_hz': 60.0,
             }],
             output='screen', emulate_tty=True),
        Node(package='bangboo_body', executable='camera_node',
             parameters=[body_cfg, {
                 'frame_width': 640,
                 'frame_height': 480,
                 'fps': 30.0,
                 'show_window': False,
                 'publish_image_info': False,
             }], output='screen', emulate_tty=True),
        Node(package='bangboo_body', executable='bangboo_upper_computer_node', parameters=[
            agent_cfg, {
                'agent_root': str(agent_root),
                'python_executable': python_executable,
                'audio_assets_root': str(agent_root / 'sim' / 'assets' / 'audio'),
                'start_web': ParameterValue(LaunchConfiguration('start_web'), value_type=bool),
                'connect_camera_api': ParameterValue(
                    LaunchConfiguration('connect_camera_api'), value_type=bool),
                'camera_topic': LaunchConfiguration('camera_topic'),
                'connect_audio_api': ParameterValue(
                    LaunchConfiguration('connect_audio_api'), value_type=bool),
                'audio_topic': LaunchConfiguration('audio_topic'),
                'body_motion_topic': 'body_motion/keyboard',
                'publish_direct_body_target': False,
                'publish_external_body_target': False,
                'publish_esp32_expression': False,
            },
        ], output='screen'),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('setup_usb', default_value='true'),
        DeclareLaunchArgument('start_web', default_value='true'),
        DeclareLaunchArgument('connect_camera_api', default_value='true'),
        DeclareLaunchArgument('camera_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('connect_audio_api', default_value='true'),
        DeclareLaunchArgument('audio_topic', default_value='/esp32_audio/pcm_s16le'),
        DeclareLaunchArgument('can_interface', default_value='can0'),
        DeclareLaunchArgument('slcan_speed', default_value='-s8'),
        DeclareLaunchArgument('chmod', default_value='666'),
        DeclareLaunchArgument('esp32_port', default_value='auto'),
        DeclareLaunchArgument('baud_rate', default_value='115200'),
        ExecuteProcess(condition=IfCondition(LaunchConfiguration('setup_usb')), cmd=[
            'ros2', 'run', 'bangboo_body', 'bangboo_usb_autoconnect.py',
            '--can-interface', can_if,
            ['--slcan-speed=', LaunchConfiguration('slcan_speed')],
            '--chmod', LaunchConfiguration('chmod'),
        ], output='screen'),
        TimerAction(period=2.0, actions=nodes),
    ])
