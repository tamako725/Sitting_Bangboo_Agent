# bangboo_body

`ament_cmake` ROS2 package，面向树莓派 5 上的邦布硬件、感知与 Agent 集成。

## 主要节点

| 节点 | 职责 |
| --- | --- |
| `bangboo_upper_computer_node` | 管理 Agent/网页，发布决策、动作、表情和音频命令 |
| `camera_node` | 树莓派或 V4L2 相机采集 |
| `esp32_serial_node` | ESP32 麦克风上行、屏幕/扬声器下行 |
| `body_motion_node` | action code/BVH 到身体弧度和耳朵角度 |
| `body_control_node` | 三轴限位、MIT 命令、启动对齐和耳朵同步回中触发 |
| `dm_motors_node` | 单 SocketCAN、统一三轴达妙电机控制与反馈 |
| `ear_servo_control_node` | 四路 HLS 耳朵舵机串口反馈、电流 PD 控制和故障锁存 |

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
ros2 launch bangboo_body dm_motor.launch.py
```

## 独立三轴电机手动测试

只启动 SocketCAN、三个 DM 电机节点和 body control：

```bash
ros2 launch bangboo_body motor_manual.launch.py
```

该入口在使能前持续发送零增益、零力矩 MIT。先发送 `enable_only`，确认反馈
`state=1` 后读取当前 pitch 位置。再用当前实际位置作为首个目标并发送 `mit_on`，
随后才以小步进修改 `body_target yaw roll pitch`。当前配置仅 `pitch.active=true`，
因此三轴命令中只有第三个值会驱动 ID 1 / master 0x11。`stop` 回到零增益输出，
`mit_off` 等价，`disable` 需直接发给对应 dm_motor command topic。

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
| `/ear_servo/target` | Agent 50 Hz流式耳朵 `q/v/a` 目标及滤波前诊断位置 |
| `/ear_servo/command` | 耳朵控制命令：`startup_home 秒数`、`stop`、`reset`、`status` |
| `/ear_servo/status` | 耳朵位置、电流、同步回中和故障锁存状态 |
| `/esp32/display_command` | RGB565 屏幕命令 |
| `/esp32/speaker_command` | 扬声器播放/停止 |

## 配置

- `config/body_control.yaml`：电机 ID、限位、PID、耳朵 CAN 映射、相机。
- `config/ear_servo_control.yaml`：舵机串口、ID、零位、角度/编码器范围和电流 PD 参数。
- `config/esp32_serial.yaml`：串口、屏幕、麦克风和扬声器。
- `config/bangboo_agent.yaml`：Agent 话题、网页、表情与音频输出。

身体三轴使用弧度；耳朵使用度。实机运行前应先确认电机 ID、零点、转向和限位。

硬件启动时，耳朵节点先只读取反馈。身体三轴保持实测位置后，
`body_control_node` 在开始中立位过渡时发送同持续时间的 `startup_home`，
使身体和耳朵同步回中。耳朵使用固定起终点的 minimum-jerk 轨迹，3 秒后
继续保持中位，只有四轴位置与速度都进入配置容差才开放 Agent；第一条
Agent 目标不会缩短尚未完成的启动轨迹。同步完成前会忽略 Agent 耳朵目标。短暂串口通信
丢失时，控制器冻结在最后一次完整反馈的位置，暂停接收新动作并持续重试；通信恢复后先保持
该位置，再由新的 Agent 目标平滑接管。只有连续通信丢失达到配置的 5 秒才锁存 `ERROR` 并
尝试关闭全部耳朵力矩。其他舵机状态或安全保护错误仍立即锁存；检查硬件后必须显式发送
`reset`，再由 `startup_home` 重新进入控制，流式 Agent 目标不会自动复位故障。

耳朵各轴可通过 `current_feedforward_raw` 配置沿标定轴正方向的恒定电流前馈；控制器先将其
与 PD 输出相加，再通过 `current_sign` 映射为硬件电流方向，并继续执行全部电流和安全限幅。
`setpoint_velocity_limit_enabled` 和 `setpoint_acceleration_limit_enabled` 分别控制耳朵设定值的
速度、加速度限制；关闭它们不会关闭位置软限位、电流限幅、过流或温度保护。
Agent 端的对应开关为 `ear_velocity_limit_enabled`、`ear_acceleration_limit_enabled` 和
`ear_jerk_limit_enabled`；三者关闭后不再按动力学峰值缩放动作片段或过渡桥接时间。

Agent流式协议为 `stream sequence steady_timestamp_ns action phase frame q[4] v[4] a[4] raw_q[4]`；
控制器仍兼容只含 `q/v` 的旧流式消息。`a` 和 `raw_q` 用于诊断，控制使用发布后的目标位置与速度。
节点拒绝过期序号，但允许发送进程重启后建立新序号周期。每条流式消息只更新移动目标，
不会清零当前设定速度或重启长时间插值；50 Hz控制循环以目标速度前馈加位置误差修正进行
连续跟踪，位置误差修正时间常数默认50 ms，并继续执行120°/s速度和600°/s²加速度限制。
旧的 `q[4] duration` 格式仍用于启动归中和隔离测试。
