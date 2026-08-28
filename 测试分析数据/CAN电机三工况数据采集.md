# CAN电机三工况控制与通信数据采集

## 当前判读口径

高频Python CSV订阅器自身的回调到达空窗不再记为CAN故障。CAN控制与通信以消息内的`feedback_stamp[3]`、DM内部反馈间隔计数、FIFO79控制周期诊断、CAN收发计数和SocketCAN错误/溢出为准；不能使用CSV的`receive_monotonic_ns`直接代表CAN周期。

为了避免逐行Python格式化和写盘扰动Agent满负荷工况，正式三工况留档改用ROS bag。新脚本使用C++ `rosbag2`、MCAP fastwrite、32 MiB双缓冲、nice 10和idle I/O优先级，记录完成后再离线转CSV或计算指标。

## 当前数据盘点

- 21:50的Agent满负荷CSV来自当前解耦架构，DM内部计数和控制诊断有效，可作为压力测试证据。
- 16:42静止CSV和17:02正弦CSV都早于FIFO80/79与ROS发布解耦改造，不能作为“当前版本”三工况的同口径最终数据。
- 17:02正弦目录中命令记录为0条，三轴位置跨度不足0.001 rad，实际上没有形成要求的正弦跟踪，必须重测。
- 因此最终留档应重新采集静止、正弦扫频和Agent满负荷三个bag。

## Bag记录内容

脚本记录：

- `/body_motors/state`：包含三轴反馈时间戳、位置、速度、扭矩、在线、state、MOS/线圈温度、CAN计数、socket overflow、控制周期和DM内部反馈诊断。
- `/body_motors/command`：用于计算目标跟踪误差和相位滞后。
- `/body_motors/control`：用于复核使能、失能和清错事件。

每个目录同时保存：

- `can-interface-start/end.txt`
- `can-service-start/end.txt`
- `can-realtime-status-start/end.txt`
- `can-realtime-protection-start/end.log`
- `realtime-threads-start/end.txt`
- `bag-info.txt`和`bag-info.yaml`
- `metadata.txt`

CAN波特率证据为服务实际参数`--slcan-speed=-s8`，项目和SLCAN协议映射为1 Mbps。SLCAN的`ip -details`显示`bitrate 0`是驱动不回报bit timing，不代表实际0 bps。

实时线程证据必须看到：

```text
dm_can_rx   FF 80
dm_control  FF 79
slcand      FF 75
```

## 一、当前版本静止基线

完整Agent项目必须停止，只运行零位保持：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_can_zero.sh
./collect_body_motor_bag.sh static \
  --notes '当前实时解耦版本；三轴使能；零位保持；无变化目标'
./stop_can_zero.sh
```

60秒内不要触摸、语音交互或发布新目标。完成后把生成的`body-motor-bag-static-*`目录保留。

## 二、当前版本正弦扫频

停止Agent、零位保持和其他命令发布器。终端A只启动DM节点：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
source /opt/ros/jazzy/setup.bash
source ROS/install/setup.bash
ros2 launch bangboo_body dm_motor.launch.py
```

终端B记录一份覆盖全部扫频段的bag：

```bash
./collect_body_motor_bag.sh sine \
  --duration 60 \
  --notes 'yaw；0.1/0.2/0.5/1.0Hz；0.02rad；Kp9.6；Kd0.3'
```

终端C在bag开始后依次执行四段10秒小幅正弦：

```bash
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.1 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.2 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.5 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 1.0 --kp 9.6 --kd 0.3 --duration 10
```

每段工具会另外生成详细跟踪CSV和summary；bag用于保留三轴完整状态、命令和控制事件。测试前必须确认机械空间、限位和急停安全。

## 三、当前版本Agent满负荷

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh hardware
./collect_body_motor_bag.sh agent-full-load \
  --notes '当前实时解耦版本；视觉+Agent+动作全开；真实交互'
```

录包60秒期间保持正常视觉、动作、触摸或语音工况，不运行高频Python CSV。低写盘事件采集继续常驻，用于独立记录50/100 ms内部事件。

## 离线计算指标

- 控制/反馈周期：对每轴`feedback_stamp`去重后做相邻差值。
- 周期抖动：周期差值的std、p99和max；发现消息序号跳变时不能把跨越多个样本的差值当成单周期max。
- 三轴同步误差：同一状态消息内三轴`feedback_stamp`最大值减最小值。
- CAN计数闭合：窗口末减窗口初，比较TX/RX并检查drop/error/overflow。
- 跟踪误差：按命令时间戳与状态反馈时间戳对齐，计算目标位置减实际位置。
- 相位滞后：每个频率段对命令与实际位置做同频正弦拟合或互相关，不能使用bag落盘时间代替消息时间戳。
- 热稳定性：比较MOS温度的开始、结束、最大值和升温斜率。

## 有效性标准

- 三轴全程`online=true`且`state==1`。
- `can_tx_drop_count`、`can_error_count`、`can_rx_overflow_count`增量为0。
- `control_cycle_overrun_count`增量为0。
- DM内部`feedback_gap_over_50ms_count`和`feedback_gap_over_100ms_count`在正式窗口内不增加。
- FIFO80/79和slcand的SCHED_FIFO证据完整。
- bag中状态消息数量应接近9,000条/60秒；如果明显不足，先判断bag订阅漏样，不能直接认定CAN丢帧。

