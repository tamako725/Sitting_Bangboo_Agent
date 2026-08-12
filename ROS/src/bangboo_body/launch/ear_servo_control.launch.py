from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config_file = str(
        Path(get_package_share_directory("bangboo_body"))
        / "config"
        / "ear_servo_control.yaml"
    )
    return LaunchDescription([
        Node(
            package="bangboo_body",
            executable="ear_servo_control_node",
            name="ear_servo_control_node",
            output="screen",
            emulate_tty=True,
            parameters=[config_file],
        ),
    ])
