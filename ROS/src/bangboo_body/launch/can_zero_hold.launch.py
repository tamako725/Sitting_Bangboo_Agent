from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("bangboo_body"))
    body_cfg = str(share / "config" / "body_control.yaml")
    nodes = [
        Node(
            package="bangboo_body",
            executable="dm_motors_node",
            parameters=[body_cfg, {"can_interface": "can0"}],
            output="screen",
            emulate_tty=True,
        ),
    ]
    nodes.append(
        Node(
            package="bangboo_body",
            executable="body_control_node",
            parameters=[
                body_cfg,
                {
                    "open_feedback_terminal": False,
                },
            ],
            output="screen",
            emulate_tty=True,
        )
    )

    hold_zero = ExecuteProcess(
        cmd=[
            "ros2",
            "topic",
            "pub",
            "--once",
            "/body_control/test_command",
            "std_msgs/msg/String",
            "{data: 'reset_zero'}",
        ],
        output="screen",
    )

    return LaunchDescription(
        nodes + [TimerAction(period=2.0, actions=[hold_zero])]
    )
