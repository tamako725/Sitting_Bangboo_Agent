from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("bangboo_body"))
    body_cfg = str(share / "config" / "body_control.yaml")
    can_cfg = str(share / "config" / "can_bridge.yaml")

    nodes = [
        Node(
            package="bangboo_body",
            executable="can_bridge_node",
            parameters=[can_cfg, {"interface_name": "can0", "enable_keyboard": False}],
            output="screen",
            emulate_tty=True,
        ),
    ]
    nodes.extend(
        Node(
            package="bangboo_body",
            executable="dm_motor_node",
            name=f"{axis}_dm_motor",
            parameters=[body_cfg],
            output="screen",
            emulate_tty=True,
        )
        for axis in ("yaw", "roll", "pitch")
    )
    nodes.extend(
        Node(
            package="bangboo_body",
            executable="controller_node",
            name=f"{axis}_torque_feedforward_controller",
            parameters=[body_cfg],
            output="screen",
            emulate_tty=True,
        )
        for axis in ("yaw", "roll", "pitch")
    )
    nodes.append(
        Node(
            package="bangboo_body",
            executable="body_control_node",
            parameters=[
                body_cfg,
                {
                    "open_feedback_terminal": False,
                    "enable_ear_can_output": False,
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
