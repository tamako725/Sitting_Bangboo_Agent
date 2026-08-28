# Source notes

- `ear_motion_csv`: 真机 `/ear_servo/status` 采集，60.023 秒、3,011 条样本。
- `ear_latency_csv`: 控制线程内部循环记录；报告仅统计与运动采集重叠的 2,991 个成功周期。
- `code_review`: 当前工作区与 Git HEAD `6722fd7` 的耳朵链路差异；未修改用户工作区。
- `agent_log`: 本轮动作预热开始与结束记录。

## Chart map

| Chart | Dataset | X | Series | Transform |
|---|---|---|---|---|
| 右 Pitch 最坏跟踪事件 | `right_pitch_event` | 相对接收时间 ms | 目标、实际、误差 | 从 `samples.csv` 截取 sample 760–770；误差沿用采集器字段 |

## Derived checks

- q/v 一致性：去重 feedback sequence，并跳过采集初始 20 条；当位置增量方向同时违背前后两个同号且绝对值大于 20°/s 的速度时记为矛盾。
- 快速跨帧：相邻快照时间不足 30 ms，动作 frame 增量大于 1。
- 单周期目标跳变：按去重后的相邻控制快照计算。
