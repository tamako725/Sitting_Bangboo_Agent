# CAN实时保护验收测试

## 目标

不能用“一次启动成功”证明问题解决。验收分为配置生效、静止基线、Agent满负荷、CSV额外压力四层；最终至少完成3次冷启动和一次10分钟Agent满负荷运行。

修正前的可复现实证是：约92.6秒Agent满负荷日志中三轴最大反馈空洞约330毫秒，每轴`over_50ms=8`、`over_100ms=1`，虽然CAN总线错误和发送丢弃均为0。修正后的同等工况必须显著优于该基线。

本轮验收还要验证DM实时控制与ROS/DDS解耦是否有效。`/body_motors/state`新增DM内部诊断，不能再只凭ROS订阅侧相邻样本间隔判断CAN控制周期。

## 0. 安装并验证系统配置

保持完整真机服务停止，然后安装新单元：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo systemctl stop bangboo-autostart.service
sudo ./deploy/install_boot_autostart.sh
sudo systemctl restart bangboo-can0.service
systemctl status bangboo-can0.service --no-pager -l
cat /run/bangboo-can-realtime.status
```

必须同时满足：

- 服务是`active (exited)`，没有5秒一次的自动重启。
- `requested_cpu=0`，不是旧单元的3。
- `usb_irq_effective_cpu=0`。
- `usb_irq_affinity_mode=already-effective`。
- `slcand_cpu=0`、`slcand_fifo_priority=75`。
- `journalctl -u bangboo-can0.service -b`中没有新的`Input/output error`。
- `ip -details -statistics link show can0`为`ERROR-ACTIVE`，`bus-errors/error-warn/error-pass/bus-off`均为0。

## 1. 启动审计

在机械空间安全、急停可用的情况下启动：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh hardware
cat runtime/logs/can-realtime-protection.log
ps -eLo pid,tid,psr,comm,cls,rtprio | grep -E 'dm_|slcand'
```

`start_all.sh`会在Agent启动前硬性审计，任一项失败就拒绝继续。通过时应看到：

```text
usb_irq_effective_cpu=0
slcand_cpu=0
slcand_fifo_priority=75
dm_rx_allowed_cpu=0
dm_control_allowed_cpu=0
dm_locked_kib=<大于0>
```

线程表必须为`dm_can_rx FF/80`、`dm_control FF/79`、`slcand FF/75`。

## 2. 静止基线

先用独立零位保持启动，不开启Agent、视觉、仿真和耳朵：

```bash
./start_can_zero.sh
./collect_body_motor_data.sh static \
  --notes '实时保护修正后；三轴零位保持；不改变目标；静止基线'
./stop_can_zero.sh
```

CSV必须完整约9000条、三轴无离线、无无效反馈时间戳、CAN drop/error增量均为0。高频CSV是额外压力，不替代低写盘生产验收。

## 3. 正弦跟踪

完整Agent项目和零位保持必须先停止。终端A只启动DM节点：

```bash
source /opt/ros/jazzy/setup.bash
source ROS/install/setup.bash
ros2 launch bangboo_body dm_motor.launch.py
```

终端B启动60秒统一采集：

```bash
./collect_body_motor_data.sh sine \
  --notes 'yaw；0.1/0.2/0.5/1.0Hz；0.02rad；Kp9.6；Kd0.3'
```

终端C依次运行四段小幅测试，每段结束工具都会安全失能该轴，下一段会重新显式使能：

```bash
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.1 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.2 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 0.5 --kp 9.6 --kd 0.3 --duration 10
python3 ROS/src/bangboo_body/scripts/motor_sine_test.py --axis yaw --amplitude 0.02 --frequency 1.0 --kp 9.6 --kd 0.3 --duration 10
```

只在机械限位和周围空间确认安全后执行。通过标准仍是无离线、无CAN drop/error增量、无大于50毫秒反馈间隔；各段`.summary.txt`另外用于比较跟踪误差和最大反馈周期。

## 4. Agent满负荷主验收

重新运行`./start_all.sh hardware`，开启视觉、Agent、仿真页面、耳朵和正常机身动作，持续至少10分钟。此阶段不要另开高频CSV。正常停止后按第2节读取事件汇总。

硬性标准：

- 任一轴`over_100ms=0`、`over_500ms=0`、`over_1s=0`。
- 不出现三轴离线、`state!=1`、保护失能或虚假回中。
- `can_tx_drop_count`和`can_error_count`运行期间不增加，SocketCAN ring的`kernel_drop_count=0`。
- `can_rx_overflow_count=0`、`command_snapshot_drop_count=0`、`control_cycle_overrun_count=0`。
- 三轴`feedback_gap_over_100ms_count[]`运行期间不增加；这些计数来自DM接收线程的内核时间戳，不是ROS订阅样本间隔。
- 没有因机身通信空洞触发的耳朵抽动/频繁回中。

推荐严格标准是三轴`over_50ms`也全部为0。如果只出现50–100毫秒事件，不能直接宣布解决；应结合对应`events.jsonl`时间点和系统pressure继续排查。

严格通过标准还包括：三轴`over_50ms=0`，无非`initial`的`axis_transition`，无`can_counter_change`，最终`online=[true,true,true]`且`state=[1,1,1]`，CAN ring的`kernel_drop_count=0`。

`state_snapshot_drop_count`最好不增加，但它单独增加不判定控制失败：它表示非实时ROS发布端落后时，接收线程跳过了一次监控快照，CAN实时线程没有等待。若事件采集出现ROS `feedback_gap`而DM内部50/100 ms计数不增加，也只证明观测链延迟，不证明CAN发送或反馈停顿。

故障分层判据：

- 控制超限计数增加：真实控制发送周期迟到。
- 内部反馈长尾增加、控制超限不增加：优先排查USB/SLCAN/CANable/物理反馈链。
- 两者都不增加、只有ROS反馈空洞：优先排查DDS状态发布或采集订阅漏样。
- Socket接收溢出增加：DM CAN socket消费不及时或缓冲不足。

## 5. CSV压力复测

只有低写盘的10分钟Agent主验收通过后，才在完整负荷下额外开启60秒CSV：

```bash
./collect_body_motor_data.sh agent-full-load \
  --notes '实时保护修正后；视觉+Agent+动作全开；额外CSV压力'
```

如果无CSV时通过、加CSV后再次出现50/100毫秒长尾，则不能认为隔离完全解决，只能说明生产低写盘模式规避了问题。此时保留该CSV目录和同一时间的事件pcap继续分析。

## 6. 最终证明强度

- 最低可接受：3次冷启动均通过启动审计，5分钟静止无事件，10分钟Agent满负荷无100毫秒长尾/离线/错误。
- 较强证据：连续30分钟Agent满负荷，且60秒CSV额外压力也不产生50毫秒长尾。
- 若偶发问题原来一天只出现一次，10分钟不能证明根治；应将低写盘事件采集保持一整个典型工作时段。
