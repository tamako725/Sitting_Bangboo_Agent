from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("bangboo_body"))
    body_cfg = str(share / "config" / "body_control.yaml")
    nodes = [
        Node(
            package="bangboo_body",
            executable="dm_motors_node",
            parameters=[body_cfg, {
                "can_interface": "can0",
                "yaw.motor_can_id": 1,
                "yaw.master_id": 17,
            }],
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
                    "wait_for_external_target_before_enable": True,
                    "yaw.active": True,
                    "yaw.motor_can_id": 1,
                    "yaw.master_id": 17,
                    "roll.active": False,
                    "pitch.active": False,
                },
            ],
            output="screen",
            emulate_tty=True,
        )
    )

    return LaunchDescription(nodes)
