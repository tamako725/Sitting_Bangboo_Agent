from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("bangboo_body"))
    body_cfg = str(share / "config" / "body_control.yaml")
    ear_cfg = str(share / "config" / "ear_servo_control.yaml")
    esp_cfg = str(share / "config" / "esp32_serial.yaml")
    can_if = LaunchConfiguration("can_interface")
    nodes = [
        Node(package="bangboo_body", executable="dm_motors_node",
             parameters=[body_cfg, {"can_interface": can_if}],
             output="screen", emulate_tty=True),
        Node(package="bangboo_body", executable="esp32_serial_node",
             parameters=[esp_cfg, {"port": LaunchConfiguration("esp32_port"),
                 "baud_rate": ParameterValue(LaunchConfiguration("baud_rate"), value_type=int)}],
             output="screen", emulate_tty=True),
        Node(package="bangboo_body", executable="ear_servo_control_node",
             parameters=[ear_cfg, {
                 "target_topic": "/ear_servo/target",
                 "command_topic": "/ear_servo/command",
                 "status_topic": "/ear_servo/status",
                 "open_control_terminal": False,
             }],
             output="screen", emulate_tty=True),
    ]
    nodes.extend([
        Node(package="bangboo_body", executable="body_control_node",
             parameters=[body_cfg, {
                 "open_feedback_terminal": False,
             }],
             output="screen", emulate_tty=True),
        Node(package="bangboo_body", executable="camera_node",
             parameters=[body_cfg, {"show_window": False, "publish_image_info": False}],
             output="screen", emulate_tty=True),
    ])
    return LaunchDescription([
        DeclareLaunchArgument("can_interface", default_value="can0"),
        DeclareLaunchArgument("esp32_port", default_value="auto"),
        DeclareLaunchArgument("baud_rate", default_value="115200"),
        TimerAction(period=1.0, actions=nodes),
    ])
