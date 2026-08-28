# 分析与图表说明

## 报告结构映射

- 技术摘要：`technical_summary`
- CSV 观测与实时层对照：`diagnostic_counts_chart_block`、`top_gaps_table_block`
- CAN/控制稳定性：`realtime_finding`
- 命令与耳朵：`command_finding`、`ear_finding`
- 范围与方法：`scope_definitions`、`methodology`
- 限制与建议：`limitations`、`recommended_next_steps`

## 图表契约

- 分析问题：高频 CSV 观察到的长尾是否进入 DM 内部反馈或实时控制循环？
- 一句话结论：CSV 订阅出现 11 次大于50 ms空窗，但 DM 内部、控制超限和CAN错误增量均为0。
- 图表族：分类比较；单序列水平/竖向 bar，由原生 artifact reader 自适应。
- 数据：6个诊断事件计数；同一60秒窗口；所有数值均为事件次数或计数增量。
- 调色：single-root preferred；单序列，不用颜色承担层级语义。
- 最终表面：自包含 HTML 报告中的原生 artifact chart。
- 非颜色区分：轴标签、精确值和相邻解释正文。

## 复现说明

- CSV/JSONL 使用 Python 标准库读取。
- 分位数使用线性插值；阈值次数按相邻回调接收单调时间差严格大于阈值统计。
- `state_sequence`漏样数为所有正向步长减1后的总和。
- CSV窗口通过 `receive_monotonic_ns` 与耳朵 `t0_ns` 对齐。
- 图表与表格数据分别通过实际执行的 SQLite `WITH ... VALUES` 查询复核，查询文本保留在 canonical source metadata。
- 结论是分层诊断，不把同一时间发生自动解释为物理因果。

## QA限制

- 本机若无兼容 Chromium，portable builder 只能完成 payload 等值、运行时根节点和语义 fallback 的结构级验证；报告保留图表语义表格。
- 没有原始硬件 CAN 分析仪时间戳；不过本轮判断主要依赖 DM FIFO80 内核时间戳统计、FIFO79 控制计数和并行低写盘订阅器。

