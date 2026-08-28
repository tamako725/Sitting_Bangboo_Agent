# Source notes

## Required structure mapping

- Title：报告标题块。
- Technical summary：`恢复版本并不等于当时的稳定基线`。
- Key findings：最新电流、历史峰值、同资产动力学、时延证据。
- Scope and definitions：`数据范围与指标定义`。
- Methodology：`诊断方法`。
- Limitations：`限制与稳健性`。
- Recommended next steps：精确恢复两项基线配置并做固定序列A/B。
- Further questions：报告末节。

## Chart map

| Section | Question | Chart | Fields | Claim |
|---|---|---|---|---|
| 同版本波动 | 不同轮次Pitch电流如何变化 | 分组柱状图 | run, axis, peak_abs_ma | 同版本也可能因动作窗口显著恶化 |
| 配置反事实 | 误撤销对M2动力学影响多大 | 柱状图 | metric, ratio | 当前M2速度/加速度/jerk分别放大2.46/2.22/3.15倍 |

## Reproducibility notes

- 历史电流来自各目录`summary.json`的`ear.<axis>.command_current_ma`。
- 最新稳定期固定为sequence 367–5967；sequence 286–319和356–366作为启动停更单列。
- 动作资产对照保持同一动作库、幅度、全局限幅关闭和源帧率，只切换`ear_endpoint_smoothing_seconds`与`ear_pitch_peak_smoothing_enabled`。
- 最新未录50Hz完整运动CSV，所以精确action/frame因果仍需下一轮采集。
