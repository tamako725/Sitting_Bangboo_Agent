# 2026-08-21 Agent 工作总结

> 项目：`Sitting_Bangboo_Agent`
> 分支：`agent/llm-experience-cs-20260821`（基于 `MrMytheo_agent`）
> 工作范围：仅 `Agent/` 及其测试工具；未修改 ROS、硬件和动作资产代码

## 1. 今日目标

- 理解当前仓库及 Agent 的 ASR 链路。
- 准备 Qwen3-VL-4B 和 Qwen3.8-27B 模型部署环境。
- 明确漫展交互方案中 Agent 的职责边界。
- 开始将旧规则决策迁移为“候选过滤 + 大模型选择 + 安全仲裁”。
- 建立云机 Server 与 Windows Client 的 C/S 测试链路。
- 调研旧规则版本 Windows Client，并迁移其使用方式。
- 讨论 Orin 视觉与 ASR 争抢 GPU 后的部署方案。

## 2. 模型与环境工作

### 2.1 模型准备

模型统一放在：

```text
/root/autodl-tmp/models/Qwen/
```

已准备：

- Qwen3-VL-4B。
- Qwen3.8-27B NVFP4。

Qwen3.8-27B 使用独立环境：

```text
/root/autodl-tmp/envs/qwen38_vllm
```

该环境与需要保留给其他工作区使用的 vLLM 0.11 环境隔离。

### 2.2 Qwen 27B 服务

Qwen3.8-27B 已通过 vLLM OpenAI 兼容接口运行并完成文本推理测试：

```text
model name: qwen3.8-27b
endpoint: http://127.0.0.1:8001/v1
quantization: NVFP4 / modelopt
KV cache: FP8
```

用于动作选择的一次实测耗时约为：

```text
1.482 秒
```

因此 Agent 模型调用默认超时从 1.2 秒调整为 2.5 秒。

当前状态：Qwen 27B 共享服务仍在运行，Agent 测试 Server 已按要求停止。

## 3. 当前 ASR 链路结论

仓库的目标本地 ASR 是双阶段 Paraformer：

```text
Silero VAD / 端点检测
  ├── Online Paraformer：流式临时字幕
  └── SeACo hotword Paraformer：句末最终文本
        └── BGE-small：语义意图分类
```

模型目录实际大小：

| 组件 | 大小 |
|---|---:|
| Online Paraformer | 约 849 MB |
| SeACo hotword Paraformer | 约 953 MB |
| BGE-small-zh-v1.5 | 约 184 MB |
| 合计 | 约 1.99 GB |

ASR 运行时还需要 PyTorch、FunASR、流式 cache、中间激活和 workspace，实际内存占用高于模型目录体积。

当前 `agent.toml` 原始配置为：

```text
audio backend = remote_http
asr_enabled = false
```

同时发现旧 `remote_audio_client.py` 仍使用 SenseVoice 时代的 `submit()/poll()` 接口，与当前 `AsyncParaformerASR.start/feed/finish/poll_all()` 不兼容。

## 4. Agent 工作文档

### 4.1 漫展交互实施文档

创建：

```text
Agent/docs/agent_work_plan.md
```

文档内容包括：

- Agent 职责和非职责边界。
- 临时访客会话状态机。
- 流式语义与正式语义分层。
- 动作卡片、动作池和候选过滤。
- Qwen 动作选择接口。
- 安全仲裁与确定性回退。
- 影子模式、测试计划和验收指标。
- 云端 Server 与 Windows Client 架构。
- 音频、视频、状态三通道规划。
- Client 与云机算力和业务职责分配。

### 4.2 Orin ASR 部署文档

创建：

```text
Agent/docs/orin_asr_deployment.md
```

文档明确：

- 准确率问题和延迟问题必须分开诊断。
- 旧版更准可能来自底噪校准、动态门槛、500 ms pre-roll 和更好的麦克风输入。
- Orin CPU 延迟主要来自两套 Large Paraformer 的重复推理。
- 推荐使用视觉动态降频和 ASR 事件驱动共享 GPU。
- GPU 只能容纳一个 ASR 模型时，优先让 SeACo 终稿使用 GPU。
- 云端 ASR、TensorRT 和小型模型作为备选方案。
- 给出了固定 PCM A/B 测试、Orin 基准测试和硬件信息清单。

## 5. 新 Agent 决策核心

新增：

```text
Agent/src/bangboo_agent/experience.py
```

已实现第一阶段共享核心：

- `VisitorSession`：临时访客会话和阶段状态。
- `ActionCard`：动作结构化元数据。
- `CandidateBuilder`：合法候选生成。
- `OpenAICompatibleSelector`：Qwen OpenAI 兼容调用。
- `ExperienceEngine`：感知标准化、候选、模型选择、仲裁和回退。

当前硬约束包括：

- 无触摸时禁止 M3。
- 无负面证据时禁止边界动作。
- 缺失 BVH 的 `M1U1I1E1` 不可播放。
- 安全停止不等待大模型。
- 同一动作禁止连续提交。
- 强害羞每位访客最多一次。
- 高强度动作每位访客最多两次。
- 非法模型动作退回确定性动作。
- 相同流式状态限制为约 2–4 次模型调用/秒。

Qwen3.8 推理输出存在 reasoning 字段，已通过 `enable_thinking=false` 获取稳定 JSON 终稿，并对空 `content` 增加显式错误处理。

## 6. 正式链路影子接入

修改：

```text
Agent/src/bangboo_agent/decision_service.py
Agent/config/agent.toml
```

新增 `[experience]` 配置，当前为：

```toml
mode = "shadow"
commit_actions = false
llm_enabled = false
llm_endpoint = "http://127.0.0.1:8001/v1"
llm_model = "qwen3.8-27b"
llm_timeout_seconds = 2.5
```

影子模式行为：

- 原规则 `action_code` 仍是正式输出。
- 新核心读取同一份 B/C/D 感知快照。
- 新结果写入 `experience_snapshot.json`。
- 新结果同时进入 `decision["experience"]`。
- 只有显式切换 `mode="active"` 才替换旧动作输出。

该方式保证现阶段不会意外改变真机响应。

## 7. C/S 测试架构

### 7.1 云端 Server

新增：

```text
Agent/server.py
Agent/src/bangboo_agent/web_server.py
Agent/src/bangboo_agent/web_audio.py
```

接口：

```text
GET  /
GET  /healthz
GET  /api/v1/test/state
POST /api/v1/test/simulate
WS   /ws/audio
WS   /ws/state
```

职责：

- `/ws/audio` 接收 Windows float32 PCM 音频。
- 云机执行 Silero VAD、Online Paraformer、SeACo 和 BGE。
- 返回 meter、partial、result 和 Agent 动作状态。
- `/ws/state` 接收网页模拟的视觉、触摸和安全输入。
- 网页和 Windows Client 均调用正式 `ExperienceEngine`。

### 7.2 Windows Client

参考旧仓库最新 `origin/main` 中已验证可运行的 `windows_client`，在当前仓库创建：

```text
Agent/windows_client/
├── bombu_windows_client.py
├── client_config.json
├── install.bat
├── run.bat
├── requirements-windows.txt
└── README_WINDOWS.md
```

保留的使用习惯：

- 双击 `install.bat` 建立 Windows 虚拟环境。
- 双击 `run.bat` 启动 Tkinter 客户端。
- 本机选择麦克风并采集 16 kHz float32 音频。
- 显示云端 RMS、VAD、partial 和终稿。

新增：

- 显示共享 Agent Core 的动作结果。
- 一键打开网页测试面板。
- 默认通过 SSH 隧道访问：

```text
ws://127.0.0.1:18879/ws/audio
http://127.0.0.1:18879/
```

### 7.3 职责边界

Windows 只负责：

- 设备采集。
- 音频格式和传输。
- 断线重连、限长队列和丢旧保新。
- UI 与效果展示。

云机负责：

- VAD、ASR和视觉模型。
- 增量语义和大模型。
- 来客会话、动作候选、安全仲裁和回退。
- 最终 `action_code`。

开发测试和正式交付只替换采集适配器，不分叉 Agent Core。

## 8. 今日验证结果

已通过：

- 新增 Python 文件语法检查。
- `git diff --check`。
- ExperienceEngine 候选过滤冒烟测试。
- 无触摸不产生 M3。
- 安全停止绕过模型。
- 非法模型动作回退。
- 模型调用节流。
- HTTP 模拟接口往返。
- `/ws/state` WebSocket 往返。
- `/ws/audio` 接收旧 Client float32 帧。
- 合成静音帧返回云端 RMS 和 VAD。
- Online Paraformer、SeACo 和 BGE 加载到 ready。
- Qwen 27B 动作选择 JSON 返回。
- Server 网页入口可访问。

当前系统 Python 没有安装 pytest，因此未运行完整 pytest 套件；使用语法检查和针对性断言完成了本轮验证。

## 9. 当前进程状态

- Agent C/S 测试 Server：已停止。
- Server 退出后，Online Paraformer、SeACo、BGE 和 Silero 随进程释放。
- Qwen3.8-27B vLLM 共享服务：仍在运行。
- 未启动完整 Bangboo Agent 真机进程。

## 10. 未完成与后续事项

### 10.1 Agent 决策

- 完善动作卡片的真实时长、冷却和资产可用状态。
- 实现完整访客状态机和多人主来客锁定。
- 加入增量语义稳定度、完整度和取消机制。
- 运行大模型影子模式对照测试。
- 未经实体测试前不切换 `mode="active"`。

### 10.2 ASR

- 修复或替换旧 `remote_audio_client.py` 的 SenseVoice 接口。
- 将旧版底噪校准、动态门槛和 500 ms pre-roll 做正式 A/B 测试。
- 使用真实麦克风完成 partial 和 SeACo 终稿端到端测试。
- 保存一组真机 PCM，比较旧版、云机当前版和 Orin。
- 获取 Orin 型号、内存、功耗模式和视觉 GPU 数据。
- 评估视觉动态降频与 SeACo GPU 高优先级窗口。

### 10.3 C/S

- 在用户 Windows 机器上验证新 `windows_client`。
- 增加连接会话 ID、严格序号、TTL 和断线重连协议。
- 后续增加独立 `/ws/video`，但不与音频共用拥塞通道。
- 补充鉴权，当前服务只允许通过回环地址和 SSH 隧道访问。
- 整理 `client_example` 与 `windows_client`，最终只保留一套正式测试入口。

### 10.4 工程环境

- `pyproject.toml` 已声明 `aiohttp`，但当前环境没有 `uv`，尚未重新生成 `uv.lock`。
- 项目本地 `.venv` 当前不存在；完整依赖环境仍需正式创建或复用已确认环境。
- 今日所有代码改动尚未提交 Git。

## 11. 风险提示

- Orin 统一内存中 CPU 和 GPU 会共享物理内存及带宽，把 ASR放到 CPU 不等于完全释放视觉侧压力。
- 当前双 Paraformer 模型文件接近 1.8 GB，运行时内存会更高。
- 网络云端 ASR 带宽较低，但不能忽略断线、抖动和隐私。
- 机器人自声、风扇和电机会影响准确率，不能仅靠更换推理设备解决。
- 网页和 Tk 客户端不能同时独立抢占麦克风，应由一个采集进程统一发送。
- 当前新决策仅为第一阶段结构，尚不能直接替代经过真机验证的旧规则输出。

## 12. 下一次建议起点

1. 用户在 Windows 拉取 `Agent/windows_client` 并建立 SSH 隧道。
2. 云机重新启动：

   ```bash
   cd /root/autodl-tmp/Sitting_Bangboo_Agent
   python Agent/server.py --llm
   ```

3. 用真实麦克风验证：VAD、partial、SeACo 终稿、BGE 意图和 Qwen 动作。
4. 记录每阶段耗时和识别结果。
5. 再决定优先优化 Windows/云机联调，还是开始 Orin 固定 PCM 基准测试。
