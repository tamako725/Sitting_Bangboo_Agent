# Source notes

## 报告任务

- 问题：确认用户记忆中的耳朵动作首尾平滑和 Pitch 局部 minimum-jerk 架构是否仍存在、当前是否生效，并解释最新 16:11 真机日志。
- 受众：技术。
- 时间范围：16:11:10–16:14:15；与 15:47:21–15:49:24 的误关闭动作重塑运行作描述性参照。
- 成功标准：明确区分局部 Pitch 阈值与全局运行时限幅，并用代码、完整动作库审计和真机日志三类证据交叉验证。

## 来源与粒度

- `hardware-events-20260827-161110/summary.json`：约 10 Hz 低写盘耳朵电流/温度指标；1,589 个耳朵样本。
- `ear-servo-full-latency-20260827-161110.csv`：50 Hz 耳朵实时控制周期；共 9,019 行，非回中阶段 8,867 行。
- `ros.log`：约 1 Hz 电流与约 2 秒目标打印，只用于候选动作定位。
- 当前 `agent.toml`、`motion.py`、`output_service.py`和 ROS YAML：生产配置与实现真值。
- `ActionLibrary`完整审计：62 个真实动作片段，按当前生产配置加载。

## 计算与复核

- 控制周期统计只包含 `startup_homing == 0`；所有 8,867 行 `success == 1`。
- `deadline_slack_us`最小 5,244 us；没有负值。
- sequence 153–213 的目标年龄大于 100 ms，发生在首次实时 Agent 目标之前；未将其解释为运行期串口失败。
- 真机前后轮电流比较不控制动作码、变体、时长，故只作描述性证据。
- 完整动作库审计结果：19 个片段、38 个窗口、702 个修改帧、最大调整 21.2754507346°、errors=[]。

## 图表契约

- 段落：16:11 运行通信稳定，但 Pitch 峰值没有统一下降。
- 问题：精确恢复动作重塑后，Pitch 指令电流 RMS 如何变化？
- 结论：Left/Right RMS 分别降低 20.6%/10.2%，但不同动作组合使这不是因果 A/B。
- 形式：分组柱状图；x=Pitch 轴，y=RMS mA，颜色=运行配置。
- 数据：4 行、两轮、两轴；绝对峰值、样本数和采集时长保留为 tooltip 上下文。
- 配色：两根非中性根色上限，另用轴分组和直接标签保证非颜色辨识。
- QA：由 portable report builder 对桌面和窄屏统一验证。

## 可视化省略说明

- 动作速度、加速度和 jerk 单位不同，不在同一坐标轴绘图；使用精确表格更诚实。
- 只有两轮离散运行，不绘制趋势线。

## 技术报告结构映射

- Title：报告标题块。
- Technical summary：`technical_summary`。
- Key findings with visual evidence：架构表、候选动作审计表、RMS 柱状图、电流/周期表。
- Scope/data/definitions：`scope`。
- Methodology：`methodology`。
- Limitations/robustness：`limitations`。
- Recommended next steps：`next_steps`。
- Further questions：`questions`。
