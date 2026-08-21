# Orin 平台 ASR 部署与性能决策

> 状态：讨论稿
> 范围：仅 Agent 音频前端、ASR、语义接口和部署策略
> 对照实现：`Bangboo_Rule_Based_Agent` 最新 `main` 与 `Sitting_Bangboo_Agent/Agent`

## 1. 背景

旧规则版本的 Windows/云机 ASR 链路在实际测试中表现出更好的识别准确率和响应速度。真机部署到 Orin 后，视觉链长期占用 GPU，ASR 被迫运行在 ARM CPU，导致流式字幕和句末终稿延迟明显升高，远慢于纯软件端。

当前双阶段 ASR 由以下模型组成：

| 模型 | 本地目录体积 | 职责 |
|---|---:|---|
| Online Paraformer | 约 849 MB | 讲话过程中的流式临时字幕 |
| SeACo hotword Paraformer | 约 953 MB | 句末完整音频热词终稿 |
| BGE-small-zh-v1.5 | 约 184 MB | 最终文本的语义意图分类 |

当前推理流程不是单次识别：

```text
讲话过程中：
每累积约 0.6 秒音频 -> Online Paraformer

讲话结束后：
完整语句 -> SeACo 再识别一次

取得终稿后：
文本 -> BGE 意图分类
```

因此，把两套 Paraformer 和 BGE 全部放到 Orin CPU，不仅影响流式反馈，还会在句末产生一次与语句长度相关的额外等待。

## 2. 必须拆分的两个问题

### 2.1 识别准确率

旧版“更准”不一定来自模型差异。旧版与当前 Agent 使用同类 Online Paraformer 和 SeACo，准确率差异更可能来自音频输入和切句策略：

- Windows 麦克风通常比机器人本体麦克风更干净。
- 机器人功放、风扇、电机和结构振动会污染输入。
- 旧版启动时执行约 2.5 秒环境底噪校准。
- 旧版动态调整 VAD 和 RMS 门槛。
- 旧版保留约 500 ms 句首 pre-roll。
- 当前 Agent 配置只保留约 200 ms pre-roll。
- 旧版等待约 0.8 秒静音后封口。
- 音频增益、削波、重采样和声道格式可能不同。
- FunASR 版本以及 `language="zh"`/`"auto"` 参数可能不同。

GPU 可以改善速度，但不能修复句首被吞、提前封口、削波、错误重采样或机器人自声。

### 2.2 推理延迟

延迟主要受以下因素影响：

- 两套 Paraformer 权重合计约 1.8 GB。
- Online Paraformer 在一句话中会被调用多次。
- SeACo 在句末对完整语句重新识别。
- Orin ARM CPU 上的 PyTorch/FunASR 性能弱于桌面 x86 CPU 和 CUDA GPU。
- 视觉线程可能同时争抢 CPU、内存带宽和热设计功耗。
- 长语句使 SeACo CPU 终稿延迟进一步增加。

准确率与延迟需要分别测量，不能只通过切换 CPU/GPU 得出结论。

## 3. 首要诊断实验

### 3.1 固定音频 A/B 测试

必须保存一组真机麦克风的原始 PCM，在不同环境中重复输入同一段完整音频：

```text
同一段真机原始 PCM
  ├── Orin 当前 ASR 链路
  ├── 云机当前 Agent ASR 链路
  └── 旧版 Windows/云机 ASR 链路
```

判断方式：

- 同一段完整 PCM 在三边结果接近：问题主要在真机采集、增益、VAD和切句。
- 同一段完整 PCM 在 Orin 仍明显更差：检查模型文件、FunASR版本、推理参数、数据类型和 CPU 数值路径。
- 只有实时输入较差、离线完整 WAV 正常：优先修复端点检测和音频缓冲。

### 3.2 分模块性能测试

在 Orin 上分别测量：

1. Online Paraformer CPU。
2. SeACo CPU。
3. BGE CPU。
4. Online Paraformer GPU。
5. SeACo GPU。
6. 视觉正常运行时的 ASR。
7. 视觉降频或暂停时的 ASR。

每项至少记录：

- 模型加载时间。
- 常驻内存和共享显存占用。
- CPU、GPU 和内存带宽利用率。
- 首个 partial 延迟。
- partial 间隔和是否落后于实时音频。
- 句末到 SeACo 终稿的延迟。
- BGE 分类延迟。
- 完整链路 p50、p95 和最大延迟。
- 实时率 RTF：`推理耗时 / 音频时长`。
- 功耗模式、温度和是否降频。

建议使用短句、正常句和长句三档，例如 1–2 秒、4–6 秒、9–10 秒。

## 4. 推荐部署架构

不建议长期采用“视觉全部占 GPU、ASR 全部放 CPU”的静态划分。推荐事件驱动的 GPU 调度：

```text
平时：
视觉按正常频率运行

检测到用户开始说话：
降低非关键视觉模型帧率
Online Paraformer 获得 GPU 时间

检测到用户说完：
短暂暂停低优先级视觉推理
SeACo 终稿获得最高推理优先级

终稿完成：
恢复视觉频率
```

建议职责分配：

| 模块 | 推荐设备 | 原因 |
|---|---|---|
| 音频采集、RMS、格式转换 | CPU | 计算量低 |
| Silero VAD、端点检测 | CPU | 低成本、持续运行 |
| BGE-small | CPU | 每句话一次、模型较小 |
| Online Paraformer | GPU | 决定流式反馈是否跟得上实时语音 |
| SeACo 终稿 | GPU，高优先级 | 直接决定正式动作提交时间 |
| 人脸基础跟踪 | GPU/既有路径持续运行 | 保持主来客状态连续 |
| YOLO、表情、手势等非关键视觉 | 动态降频 | 为说话和句末 ASR 让出算力 |

ASR 具有明显的间歇性，不需要全天持续占满 GPU。SeACo 的高优先级窗口通常只发生在句末，可通过短时视觉降频换取明显的交互延迟改善。

## 5. GPU 只能容纳一个 ASR 模型时

如果 Orin 的内存或算力只允许一个 Paraformer 使用 GPU，优先把 SeACo 终稿放在 GPU。

```text
Silero VAD             CPU
轻量 Online ASR         CPU 或替换为更小模型
SeACo 最终识别          GPU
BGE                     CPU
```

原因是正式动作依赖最终语义。Online partial 变慢会削弱“正在听”的体验，而 SeACo 终稿延迟会直接推迟正式动作。

如果当前约 849 MB 的 Online Paraformer 在 Orin CPU 上无法达到 RTF 小于 1，则不应继续把它作为 CPU 流式模型使用，应评估更小的在线模型或只保留低风险 VAD 倾听反馈。

## 6. 备选方案

| 方案 | 延迟 | 准确率 | 离线能力 | 工程代价 | 说明 |
|---|---:|---:|---:|---:|---|
| 两个 Paraformer 全部 CPU | 差 | 高 | 好 | 低 | 当前问题方案，不建议作为最终交付 |
| 两个 Paraformer 使用 GPU | 最好 | 高 | 好 | 中 | 需要预留共享内存和调度窗口 |
| SeACo GPU、Online CPU | 中等 | 高 | 好 | 中 | GPU只能容纳一个模型时的优先方案 |
| 视觉动态降频、ASR共享GPU | 很好 | 高 | 好 | 中 | 推荐优先验证 |
| TensorRT FP16/INT8 | 很好 | 需校准 | 好 | 高 | 需要导出、算子验证和精度回归 |
| 音频发送云端识别 | 很好 | 高 | 差 | 中 | 适合稳定专网或开发联调 |
| 更换小型 CPU ASR | 中等 | 可能下降 | 好 | 中 | 需要真实展会语料评估 |

### 6.1 TensorRT 注意事项

TensorRT FP16/INT8 可能显著改善 Orin 推理效率，但不能直接假设所有 Paraformer 算子和流式 cache 都能无损导出。实施前需要：

- 验证 Online Paraformer 流式 cache。
- 验证 SeACo hotword 输入。
- 对热词、人名、短句和噪声语料做精度回归。
- 测量引擎常驻内存和构建时间。
- 不依赖 DLA，除非确认全部算子受支持。

### 6.2 云端 ASR

16 kHz 单声道 PCM int16 音频带宽约为：

```text
16000 samples/s × 2 bytes ≈ 32 KB/s
```

因此云端卸载的带宽压力很低，可直接复用高质量双 Paraformer 链路。但正式交付需评估网络抖动、断线、隐私、并发和云机成本。

推荐把云端识别定位为：

- 开发和回归测试的基准链路。
- 有稳定专网时的可选高质量主链路。
- 本地性能不足时的阶段性方案。

不建议在没有本地回退的情况下把展会交互完全绑定到公网。

## 7. 准确率前端改进

无论最终选择 CPU、GPU 还是云端，都建议先将旧版已验证的音频前端能力迁入正式 Agent：

- 启动时环境底噪校准。
- 动态 VAD 和 RMS 门槛。
- 将 pre-roll 从 200 ms 与旧版 500 ms 做 A/B 测试。
- 明确句末静音长度并保留最大句长强制封口。
- 记录 RMS、VAD、削波率、实际语句时长和封口原因。
- 播放机器人声音时使用自声抑制或提高唤醒门槛。
- 保留原始 PCM 的临时调试开关，但默认关闭且不得进入正式日志。
- 固定音频格式、采样率、声道、数据类型和缩放系数。

这些改进解决的是“送进模型的音频是否完整、干净”，与模型运行设备无关。

## 8. Agent 侧调度要求

Agent 应提供统一的资源状态机，而不是让音频和视觉进程自行抢占：

```text
NORMAL
  -> SPEECH_STREAMING
  -> ASR_FINALIZING
  -> NORMAL
```

建议行为：

- `NORMAL`：视觉正常频率。
- `SPEECH_STREAMING`：降低表情、手势和非关键检测频率，保证 Online ASR。
- `ASR_FINALIZING`：SeACo 最高优先级，短暂暂停可延迟视觉任务。
- 任何安全输入、急停和基础人脸存在检测不得被暂停。
- ASR 超时后恢复视觉并产生明确的回退状态。
- 资源切换应有最短保持时间，避免 VAD 抖动造成视觉频率反复切换。

需要观测的 Agent 字段：

```json
{
  "asr_status": "streaming|recognizing|ready|error",
  "asr_device": "cpu|cuda",
  "asr_partial_latency_seconds": 0.0,
  "asr_final_latency_seconds": 0.0,
  "asr_audio_seconds": 0.0,
  "asr_rtf": 0.0,
  "vision_throttle_reason": "none|speech_streaming|asr_finalizing"
}
```

## 9. 建议实施顺序

1. 确认 Orin 型号、内存容量、功耗模式和视觉模型清单。
2. 录制真机原始 PCM，完成固定音频 A/B 测试。
3. 分别测量 Online、SeACo 和 BGE 的 CPU/GPU 延迟与内存。
4. 恢复旧版底噪校准、动态门槛和更长 pre-roll，验证准确率。
5. 实现 `NORMAL -> SPEECH_STREAMING -> ASR_FINALIZING` 资源状态机。
6. 首先验证 SeACo GPU 高优先级窗口。
7. 再验证 Online Paraformer GPU 与视觉动态降频。
8. 如果共享 GPU 仍不满足目标，再评估 TensorRT或小型 Online ASR。
9. 云端 ASR 始终保留为对照基准和可选部署方案。

## 10. 验收建议

| 指标 | 建议目标 |
|---|---:|
| Online ASR 实时率 RTF | `< 1.0` |
| 首个稳定 partial | `<= 1.0 s` |
| 句末到 SeACo 终稿 | 目标 `<= 1.0–1.5 s` |
| 终稿加 BGE 到动作候选完成 | 目标 `<= 1.5 s` |
| 固定 PCM 云机/Orin 识别差异 | 可解释且可回归 |
| 句首被吞和提前封口 | 接近 0 |
| ASR 期间基础人脸跟踪中断 | 0 |
| ASR 超时后视觉无法恢复 | 0 |

具体目标需要结合 Orin 型号和完整视觉负载实测后冻结。

## 11. 待硬件团队确认

- Orin 具体型号：Nano、NX 或 AGX。
- 统一内存容量：8/16/32/64 GB。
- 当前功耗模式和频率锁定方式。
- 视觉模型名称、框架、精度、分辨率和实际 FPS。
- 视觉 GPU 常驻内存、峰值内存和利用率。
- 是否允许说话期间降低非关键视觉 FPS。
- 是否允许 SeACo 句末短暂停止非关键视觉推理。
- 麦克风型号、采样链、增益、通道和是否存在硬件 AEC。
- 机器人扬声器播放期间是否有可供 Agent 使用的 playback 状态。

在这些数据明确之前，不应直接决定购买更大硬件或永久采用云端 ASR。

## 12. 当前推荐结论

当前优先推荐：

```text
Orin CPU：音频前端、Silero VAD、端点检测、BGE
Orin GPU：视觉与双 Paraformer 事件驱动共享
云端：开发基准、回归测试和可选高质量兜底
```

如果 GPU 只能容纳一个 ASR 模型，则优先让 SeACo 使用 GPU。准确率问题先通过固定 PCM 对照和旧版音频前端迁移解决，延迟问题再通过设备分配与资源调度解决，避免把两类问题混为一谈。
