# 2026-08-25 Agent 工作总结

> 项目：`Sitting_Bangboo_Agent`
> 分支：`agent/llm-cs`
> 工作范围：将 `Bangboo_Rule_Based_Agent` 后续完成的 ASR 与 SeACo BF16 方案迁移到 LLM C/S 版本，同时保留该分支独有功能

## 1. 今日目标

- 理清 Jetson、JetPack、TensorRT 与 PyTorch 的关系，并明确上层软件和 Orin 环境的职责边界。
- 在不破坏 `agent/llm-cs` 独有 LLM、ExperienceEngine 和 Windows/云端 C/S 功能的前提下升级 ASR。
- 将 SeACo 终稿模型由 FP32 压缩为 BF16，并验证真实推理效果。
- 完成回归测试，将稳定版本提交并推送到远程 `agent/llm-cs`。

## 2. Orin、JetPack、TensorRT 与 PyTorch 结论

几者不是互相替代的同类组件：

```text
Jetson Orin：硬件平台
  └── JetPack：NVIDIA 为 Jetson 提供的系统软件套件
        ├── CUDA
        ├── cuDNN
        └── TensorRT

PyTorch / FunASR：当前上层模型框架与推理实现
TensorRT：面向 NVIDIA GPU 的部署推理引擎
```

当前职责边界确定为：

- 结构/硬件同事负责在 Orin 上安装与硬件匹配的 JetPack，确保 CUDA、cuDNN 和 TensorRT 可用。
- 上层软件负责模型导出、TensorRT engine 构建或加载、输入输出适配、热词处理、流式状态以及回退策略。
- 不需要把项目里的所有 Torch 包逐个“换成 TensorRT 包”。只有需要由 TensorRT 加速的模型推理路径需要增加 TensorRT 后端；VAD、音频缓冲、业务逻辑、HTTP/WebSocket 和动作决策等普通代码无需替换。
- 今日完成的是 PyTorch/FunASR BF16 CUDA 路线，不等同于 TensorRT 适配。Orin TensorRT 后端仍属于后续工作。

关于精度：TensorRT 部署优先评估 FP16，而不是直接假设 BF16 最优。实际选择需要结合 Orin 型号、TensorRT 版本、算子支持、模型导出情况以及准确率/耗时实测；FP32应保留为正确性基线。

## 3. LLM C/S 分支现状确认

当前分支为：

```text
agent/llm-cs
```

该版本此前基于 `Bangboo_Rule_Based_Agent` 发展而来，但之后新增了自身功能，包括：

- `ExperienceEngine` 候选动作生成、LLM选择、安全仲裁与确定性回退。
- Qwen3.8-27B OpenAI兼容调用。
- 云端 Agent Server。
- Windows 音频客户端和 WebSocket C/S 链路。
- `remote_http` 音频模式及网页测试功能。

ASR部分已经具备“双阶段 Paraformer”的主体结构：

```text
Silero VAD / 端点检测
  ├── Online Paraformer：流式 partial
  └── SeACo Paraformer：句末 final
        └── BGE-small：意图分类
```

因此本次采用最小范围迁移，没有覆盖 LLM C/S 分支的决策服务、ExperienceEngine、Web Server 或客户端实现。

## 4. ASR 与 BF16 模型更新

### 4.1 模型更新

新增本地模型目录：

```text
Agent/models/seaco-paraformer-hotword-bf16/
```

BF16模型来自已固定版本的 SeACo FP32 snapshot，将其中 1,095 个浮点 tensor 从 FP32 转为 BF16。

| 模型 | 权重大小 | 精度 | 默认设备 |
|---|---:|---|---|
| Online Paraformer | 约 849 MB | FP32 | CPU |
| SeACo hotword（旧） | 约 944 MB | FP32 | 未作为新默认模型 |
| SeACo hotword（新） | 约 473 MB | BF16 | CUDA |
| BGE-small | 约 184 MB | FP32 | CPU |

新模型 `model.pt` SHA-256：

```text
7f94d08fd9bd67c2630e65da0e26343003251a150fcaf51b246fd305fd518525
```

模型来源与转换信息已记录到 `Agent/models/MODEL_SOURCES.md`，大权重由 Git LFS 管理。

### 4.2 运行配置

`Agent/config/agent.toml` 更新为：

```toml
asr_hotword_model = "models/seaco-paraformer-hotword-bf16"

# 兼容旧配置的统一回退设备
asr_device = "cpu"

# 新增的分模型配置
asr_online_device = "cpu"
asr_hotword_device = "cuda"
asr_intent_device = "cpu"
asr_hotword_precision = "bf16"

asr_pre_roll_ms = 500
```

分模型设备配置避免把两套 Large Paraformer 和 BGE 全部挤入 GPU。当前策略让流式模型和意图模型使用 CPU，只让句末 SeACo BF16 使用 GPU。

原有默认启动行为保持不变：

```toml
backend = "remote_http"
asr_enabled = false
```

因此 LLM C/S 默认模式不会自动加载本地 ASR；只有切换为本地音频后端并启用 ASR 时，才会加载上述 BF16 链路。

### 4.3 代码适配

`AsyncParaformerASR` 新增：

- Online、SeACo和BGE的独立设备选择。
- `fp32` / `bf16` 精度配置校验。
- CUDA可用性和GPU BF16能力检查。
- SeACo BF16加载参数。
- 对浮点模块输入进行dtype对齐，处理真实FunASR推理中间张量与BF16权重可能发生的类型冲突。
- 在状态接口中公开各模型设备和SeACo精度。

音频状态新增：

```text
asr_online_device
asr_hotword_device
asr_intent_device
asr_hotword_precision
asr_rtf
```

`asr_rtf` 计算方式为：

```text
RTF = 句末识别耗时 / 音频时长
```

每次新语句开始时会清除旧延迟和RTF，避免指标残留。

## 5. 测试与性能结果

### 5.1 测试环境

```text
GPU：NVIDIA GeForce RTX 5090，32 GB
Torch：2.13.0+cu130
FunASR：1.3.14
CUDA可用：是
GPU BF16支持：是
```

### 5.2 自动化测试

完成以下验证：

- Python语法检查。
- 500 ms pre-roll测试。
- Online partial与SeACo final职责分离测试。
- 热词归一化测试。
- 本地模型完整性和独立目录测试。
- ExperienceEngine回归测试。
- Agent完整测试集。

结果：全部通过。

项目环境原先未安装测试运行器，今日只补装了项目 `pyproject.toml` 已声明的测试依赖：

```text
pytest 8.4.2
```

没有升级或替换Torch、FunASR等共享推理依赖。

### 5.3 真实 BF16 推理

使用新模型目录自带的16 kHz单声道测试音频，通过正式 `AsyncParaformerASR` 加载以下完整链路：

```text
Online Paraformer：CPU
SeACo BF16：CUDA
BGE-small：CPU
```

结果：

| 指标 | 结果 |
|---|---:|
| 音频时长 | 7.925 s |
| SeACo终稿与意图处理耗时 | 0.771 s |
| RTF | 约 0.097 |
| 最终状态 | ready |
| dtype错误 | 无 |
| ASR错误 | 无 |

识别文本：

```text
国务院发展研究中心市场经济研究所副所长邓玉松认为
```

本次测试证明新BF16权重不只是能够加载，也能经过当前分支的正式异步ASR接口完成真实推理。

## 6. Git提交与远程状态

本次改动已提交并推送：

```text
remote branch: origin/agent/llm-cs
commit: ad49d7bb5457b5171c543117ff59acd9bd8aa310
message: feat(agent): upgrade ASR with BF16 SeACo
```

495 MB BF16权重已完成Git LFS上传，远程分支与本地提交一致。

以下原有工作区内容没有纳入本次ASR提交，也没有被覆盖：

```text
Agent/models/legacy_vision/face_landmarker.task
Agent/models/legacy_vision/pose_landmarker_lite.task
Agent/docs/video_audio_llm_selection_test_2026-08-24.md
Agent/test_data/
```

## 7. 当前结论

1. `agent/llm-cs` 已获得规则版本后续的ASR关键能力：500 ms pre-roll、双阶段识别和SeACo BF16终稿模型。
2. LLM C/S版本独有的ExperienceEngine、Qwen选择、远程音频、Web Server和Windows Client没有被消弭。
3. 当前BF16方案适用于具备CUDA BF16能力的云端GPU，是PyTorch/FunASR后端。
4. 当前配置仍默认使用远程音频和关闭本地ASR，因此不会改变现有云端C/S启动流程。
5. 新BF16模型已经通过真实音频推理和完整回归测试，可以作为后续客户端联调版本。

## 8. 后续工作

### 8.1 客户端恢复后

- 启动Agent Server和Windows Client进行端到端测试。
- 记录麦克风输入、VAD、Online partial、SeACo final、BGE意图和LLM动作选择各阶段耗时。
- 采集空闲、模型加载、流式识别和句末终稿阶段的显存峰值。
- 使用同一PCM对FP32与BF16做准确率、耗时和显存A/B测试。

### 8.2 Orin / TensorRT

- 收集具体Orin型号、JetPack版本、TensorRT版本和可用内存。
- 确认FunASR模型能否稳定导出到ONNX，以及流式cache和SeACo热词输入的导出边界。
- 先完成固定音频的PyTorch FP32/FP16基线，再构建TensorRT engine。
- 为TensorRT后端定义与当前 `AsyncParaformerASR` 一致的接口，使上层VAD、WebSocket和决策代码无需重写。
- 保留PyTorch后端作为开发、正确性对照和TensorRT不可用时的回退路径。
