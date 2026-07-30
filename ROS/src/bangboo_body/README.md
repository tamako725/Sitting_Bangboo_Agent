# bangboo_body

`ament_cmake` ROS2 package，面向树莓派 5 上的邦布硬件、感知与 Agent 集成。

## 主要节点

| 节点 | 职责 |
| --- | --- |
| `bangboo_upper_computer_node` | 管理 Agent/网页，发布决策、动作、表情和音频命令 |
| `camera_node` | 树莓派或 V4L2 相机采集 |
| `esp32_serial_node` | ESP32 麦克风上行、屏幕/扬声器下行 |
| `body_motion_node` | action code/BVH 到身体弧度和耳朵角度 |
| `body_control_node` | 三轴限位、MIT 命令、耳朵 CAN 编码与离线保护 |
| `dm_motor_node` | 达妙电机 CAN 编解码 |
| `can_bridge_node` | SocketCAN 与 ROS2 话题桥接 |
| `controller_node` | 三轴前馈/PID 辅助控制 |

## 构建与启动

```bash
cd bangboo_body-main
colcon build --packages-select bangboo_body
source install/setup.bash
ros2 launch bangboo_body bangboo_agent.launch.py
```

`bangboo_agent.launch.py` 会自动连接 USB/CAN，并启动 CAN 桥、ESP32、相机、三轴电机、身体控制和 Agent。Agent 目录默认从相邻工作空间自动发现，也可使用 `BANGBOO_AGENT_ROOT` 指定。

常用独立启动：

```bash
ros2 launch bangboo_body body_control.launch.py
ros2 launch bangboo_body camera.launch.py
ros2 launch bangboo_body esp32_serial.launch.py
ros2 launch bangboo_body can_bridge.launch.py
```

## 关键话题

| 话题 | 类型/用途 |
| --- | --- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` |
| `/esp32_audio/pcm_s16le` | `std_msgs/msg/Int16MultiArray` |
| `/bangboo/decision` | Agent 决策 JSON |
| `/body_motion/keyboard` | 动作码 |
| `/body_control/test_command` | Test-only fixed/body-motion commands such as `body_target yaw roll pitch` |
| `/body_control/external_targets` | Agent/external target command: `targets yaw roll pitch left_ear_roll left_ear_pitch right_ear_roll right_ear_pitch` |
| `/body_motion/ear_target` | 四路耳朵角度 |
| `/esp32/display_command` | RGB565 屏幕命令 |
| `/esp32/speaker_command` | 扬声器播放/停止 |
| `/can_tx`, `/can_rx` | CAN 桥接 |

## 配置

- `config/body_control.yaml`：电机 ID、限位、PID、耳朵 CAN 映射、相机。
- `config/esp32_serial.yaml`：串口、屏幕、麦克风和扬声器。
- `config/bangboo_agent.yaml`：Agent 话题、网页、表情与音频输出。

身体三轴使用弧度；耳朵使用度。实机运行前应先确认电机 ID、零点、转向和限位。
