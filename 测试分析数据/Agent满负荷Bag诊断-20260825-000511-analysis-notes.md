# Agent满负荷Bag分析说明

## 报告任务

- 问题：当前实时解耦版本在视觉、Agent、动作和ROS bag同时运行时，CAN与控制是否仍保持安全稳定。
- 技术受众；时间范围为2026-08-25 00:05:13.982至00:06:14.762（Asia/Shanghai）。
- 同版本静止基线：2026-08-24 22:25录制。
- 60秒通过口径：三轴始终online/state正常；CAN drop/error/socket overflow、控制超限和DM内部运行期50/100 ms长尾增量均为0；实时线程证据完整。

## 报告结构映射

技术报告要求的标题、技术摘要、关键证据、范围/定义、方法、限制/稳健性、下一步和后续问题均保留。实时链、ROS观测链和运动/热状态分别承担独立证据角色。

## 图表地图

- `publisher_timing_chart`：静止与Agent满负荷的ROS状态header周期p99/max离散比较；单序列柱状图，单位ms，从0开始。用途是说明非实时状态发布在负载下变慢，但不能用来表示FIFO79控制周期。
- 三轴运动、负载、近似跟踪与温度需要精确查值，因此使用审计表，不再增加装饰性图表。

## 来源与复现

- MCAP：`runtime/logs/body-motor-bag-agent-full-load-20260825-000511/bag/bag_0.mcap`
- 事件：`runtime/logs/hardware-events-20260825-000448/events.jsonl`、`summary.json`和两组事件pcap。
- 静止基线：`静止Bag诊断-20260824-222521/evidence.json`
- 实际执行脚本：`Agent满负荷Bag诊断-20260825-000511/analyze_agent_full_load.py`
- 结构化结果：`Agent满负荷Bag诊断-20260825-000511/evidence.json`

## 关键口径与限制

- 状态header周期是普通ROS发布周期，不是FIFO79控制循环周期。
- 控制循环只以内部累计超限计数和最大迟到/执行时间判断；满负荷窗口内最大迟到从0.294增至0.469 ms，最大执行从0.481增至0.865 ms，仍低于6.667 ms控制周期且超限增量为0。
- 事件pcap由普通Python线程在`recvmsg`返回后读取用户态时间，能排除约140 ms级同步静默，但其约55 ms最大间隔可能包含采集线程本身调度，不作为物理CAN逐帧抖动。
- 00:05:13.607的约140 ms ROS反馈空窗比bag第一条状态早约0.375秒，属于录包启动/发现阶段。该时刻DM内部长尾与控制超限均未增加；正式bag窗口没有新的feedback_gap事件。
- 跟踪误差按状态header对齐当时最近的命令快照，适合Agent动作粗略误差，不替代正弦同频拟合或相位分析。
- 60秒满负荷窗口不能证明低频长尾在更长时间里绝不会复现；根治验收仍需至少10分钟低写盘Agent满负荷。

## Notebook状态

`analysis.ipynb`按分析报告结构保存，但本机缺少`jupyter`、`nbformat`、`nbclient`和`ipykernel`，因此未执行。实际结论来自已成功执行的Python脚本和`evidence.json`。本地复现命令：

```bash
set +u
source /opt/ros/jazzy/setup.bash
source /home/onana/Desktop/Sitting_Bangboo_Agent/ROS/install/setup.bash
set -u
python3 /home/onana/ONANA/Sitting_Bangboo_Agent/Agent满负荷Bag诊断-20260825-000511/analyze_agent_full_load.py
```

如安装Notebook依赖，可执行：

```bash
python3 -m jupyter nbconvert --execute --to notebook --inplace \
  /home/onana/ONANA/Sitting_Bangboo_Agent/Agent满负荷Bag诊断-20260825-000511/analysis.ipynb
```
