# 分析与图表说明

## 技术报告结构

- 标题与技术摘要：bag是否能作为当前静止基线。
- 关键发现：通信/控制完整性与反馈快照采样混叠。
- 数据和定义：60.131秒MCAP，状态、命令、反馈时间戳、计数器。
- 方法：rosbag2_py反序列化，序号完整性、首尾差分、线性插值分位数。
- 限制：没有连续SocketCAN逐帧文件，不能恢复未进入状态快照的中间反馈时间戳。
- 建议：后续bag同步连续raw CAN记录，并补一轮同口径静止。

## 图表契约

- 分析问题：状态快照看到的反馈更新率是否等同于实际CAN反馈率？
- 结论：CAN计数折算每轴150.000 Hz，但roll/pitch状态快照只保留141.468/125.402 Hz的不同时间戳，证明快照采样混叠。
- 图表族：分类比较；单序列bar。
- 数据：4个同单位Hz指标；完整60.127秒状态窗口。
- 视觉：single-root preferred；轴标签承担类别区分，不使用冗余图例。
- 表面：portable HTML原生artifact chart。

## 可复现性

- 已执行脚本：`analyze_static_bag.py`。
- 执行输出：`analysis-output.txt`、`evidence.json`。
- Notebook：`analysis.ipynb`已生成，但本机缺少`jupyter`、`nbformat`、`nbclient`和`ipykernel`，未执行；可在安装后运行：

  `source /opt/ros/jazzy/setup.bash && source /home/onana/Desktop/Sitting_Bangboo_Agent/ROS/install/setup.bash && python3 -m jupyter nbconvert --execute --to notebook --inplace analysis.ipynb`

- HTML若报告`structural_only`，表示本机无Chromium，只完成payload等值和语义fallback结构验证。

