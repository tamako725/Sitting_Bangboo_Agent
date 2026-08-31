# 4B Prompt、候选动作与人格融合说明

## 1. 文档目的

本文说明 SBA 当前决策链中的三个关键问题：

1. Qwen3-VL-4B 实际接收什么输入、输出什么结果；
2. user prompt 中的候选动作是如何生成的；
3. 01／伊埃斯、06、18 如何利用同一份 4B 结果得到不同的最终动作。

当前实现遵循人格特化 v0.3 原则：人格描述、人格 traits、动态人格状态和历史不得直接进入 4B prompt。4B 只负责场景语义适配，本地算法负责人格选择。

## 2. 完整决策数据流

```text
Windows 摄像头、麦克风
          │
          ▼
云端视觉、VAD、ASR、意图、触觉状态
          │
          ▼
标准化 perception + 当前交互 phase
          │
          ├──────────────┬──────────────┐
          ▼              ▼              ▼
    01 候选生成      06 候选生成      18 候选生成
          │              │              │
          └──────────────┴──────────────┘
                         │
                         ▼
                 候选并集与适用人格标记
                         │
                         ▼
          原图 + 结构化场景 + 候选动作列表
                         │
                         ▼
                  一次 Qwen3-VL-4B
                         │
                         ▼
              共享动作语义排序与场景理由
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
      01 本地融合     06 本地融合     18 本地融合
          │              │              │
          ▼              ▼              ▼
       01 最终动作      06 最终动作      18 最终动作
```

## 3. 4B 输入

一次 4B 请求包含两条 message：

```text
messages
├── system：任务边界、输出格式、评分与覆盖约束
└── user
    ├── 一张完整摄像头画面
    └── 一段紧凑结构化 JSON
```

### 3.1 图像

- 使用客户端完整原始帧，不使用 YOLO 人物裁剪图；
- 保持宽高比；
- 最大宽度 448；
- JPEG 质量 65；
- Base64 后通过 `image_url` 发送；
- 只在内存中使用，不在服务端落盘；
- 每次真实调用 4B 时最多附带一张。

配置：

```toml
[experience]
multimodal_image_enabled = true
multimodal_image_max_width = 448
multimodal_image_jpeg_quality = 65
```

### 3.2 结构化 user prompt

实际文本是无缩进紧凑 JSON，逻辑结构如下：

```json
{
  "phase": "engaging",
  "perception": {
    "face_present": true,
    "eye_contact": true,
    "gesture": "Open_Palm",
    "speech_detected": false,
    "speech_text": "",
    "speech_final": false,
    "asr_stage": "idle",
    "intent": "unknown",
    "intent_confidence": 0.0,
    "keyword": "none",
    "touch_active": false,
    "touch_area": "none",
    "rough_touch": false,
    "touch_force": 0.0,
    "being_moved": false,
    "shake_detected": false,
    "body_posture": "unknown",
    "physical_state": "neutral",
    "fall_detected": false,
    "abuse_level": 0,
    "safety_stop": false
  },
  "actions": [
    ["M1U0I0E0", "待机", "ambient", 0.4, ["eous", "06", "18"]]
  ]
}
```

`phase` 表示当前交互阶段，例如：

- `greeting`：问候；
- `listening`：正在听用户说话；
- `responding`：已有 ASR 内容，准备回应；
- `engaging`：持续互动；
- `touching`：触摸互动；
- `boundary`：边界或安全反应；
- `farewell`：用户离开；
- `waiting`：无人等待。

### 3.3 perception 字段

视觉：

- `face_present`：主用户或人脸是否存在；
- `eye_contact`：是否对视；
- `gesture`：手势或遮挡类型。

语音：

- `speech_detected`：VAD 是否检测到说话；
- `speech_text`：ASR 流式字幕或完整句；
- `speech_final`：是否为完整句；
- `asr_stage`：`idle/listening/streaming/recognizing/final`；
- `intent`：语义意图；
- `intent_confidence`：意图置信度；
- `keyword`：关键词。

触觉、物理和安全预留：

- `touch_active`、`touch_area`、`rough_touch`、`touch_force`；
- `being_moved`、`shake_detected`、`body_posture`、`physical_state`；
- `fall_detected`、`abuse_level`、`safety_stop`。

### 3.4 actions 字段

`actions` 不是模型生成的，而是本地候选生成器预先筛选出来的合法动作并集。

每项固定为：

```json
[
  "动作码",
  "中文动作名",
  "动作池",
  "动作强度",
  ["适用人格"]
]
```

例如：

```json
["M4U1I1E0", "慌张害羞", "response", 0.8, ["eous", "18"]]
```

适用人格列表只表示该动作在哪些人格的合法候选中，不包含人格性格描述。

## 4. System Prompt 拆解

### 4.1 任务边界

```text
你只评估当前场景中合法动作的语义适合度，不扮演角色。
```

4B 不负责人格扮演、人格状态更新、历史惩罚、动作节奏或最终选择。

### 4.2 输出协议

```text
只输出单行紧凑JSON：
{"r":[[动作序号,整数分]],"w":"场景依据"}
```

- `r`：动作排名和语义分；
- `w`：共享场景依据。

### 4.3 索引和分数

- 动作序号是 `actions` 中从 0 开始的下标；
- 分数必须为 5～9 的整数；
- 服务端随后将 9 转为 0.9、8 转为 0.8；
- 按分数降序；
- 正常返回 3 项，候选不足 3 项时除外。

### 4.4 三人格覆盖

前三名组合必须让 eous、06、18 每个人格至少有一项合法动作，优先选择可同时用于多个人格的动作。

这只保证共享语义排序对三个人格都有可用信息，不要求三个邦布选择相同动作。

### 4.5 理由约束

- `w` 最多 6 个汉字；
- 只能描述图像、语音或触觉依据；
- 不得写人格覆盖、格式说明或动作码；
- 不得输出 `actions` 之外的动作。

## 5. API 推理参数

```json
{
  "model": "qwen3-vl-4b-instruct",
  "temperature": 0.3,
  "max_tokens": 56,
  "response_format": {"type": "json_object"},
  "chat_template_kwargs": {"enable_thinking": false}
}
```

- `temperature=0.3`：减少随机性；
- `max_tokens=56`：限制输出长度和 decode 耗时；
- `json_object`：约束 JSON；
- `enable_thinking=false`：关闭思考输出。

## 6. 候选动作如何生成

### 6.1 初始动作库

候选来自本地 `ActionCard` 动作库。每张动作卡包含：

- 动作码和中文名称；
- 动作池；
- 动作强度；
- 允许阶段；
- 是否依赖触觉；
- 冷却时间；
- 是否已有可播放资源；
- 主动性、能量、互动性、害羞、警觉、温暖、玩耍、触摸倾向、边界强度等风格特征。

完整动作库不会直接发给 4B，必须先经过过滤。

### 6.2 公共硬规则

三个邦布都需要经过：

1. `playable=false` 的动作排除；
2. 当前 phase 不在动作允许阶段中则排除；
3. 没有触觉时排除 `requires_touch` 动作；
4. 没有粗暴触摸、辱骂或安全证据时排除边界动作；
5. 空闲时间不足时排除 rest 动作；
6. 已经检测到用户时排除特定寻找用户动作；
7. 上一个动作与当前动作相同则排除，避免立即重复；
8. 动作仍在冷却期则排除；
9. 安全停止或明确停止命令直接覆盖普通候选。

### 6.3 每个人格的独立过滤

候选生成器随后读取该人格自己的参数：

#### candidate bias

```text
candidate_bias <= -1.0
```

该人格直接禁用此动作。较温和的偏置会影响候选顺序和冷却时间。

#### 害羞动作

需要同时满足：

- 人格 `shyness >= 0.15`；
- 本会话害羞动作次数未超过预算；
- 不在害羞动作冷却期。

#### 高强度动作

需要同时满足：

- 人格 `expressiveness >= 0.25`；
- 本会话高强度动作次数未超过预算；
- 不在高强度动作冷却期。

#### 主动问候动作

问候阶段会按 `candidate_bias` 排序主动动作，再根据：

- `initiative`；
- `max_initiative_actions`；
- 当前合法动作；

限制最终保留数量。主动性越低，保留的主动问候动作越少。

### 6.4 空候选保护

普通过滤后没有动作时，至少保留安全待机动作。若发生安全停止或明确停止命令，则直接使用安全覆盖动作，不再调用 4B 决定。

## 7. 三人格候选是否相同

不一定相同。公共安全规则一致，但三个角色拥有不同的：

- candidate bias；
- traits；
- 动作预算；
- 阶段阈值；
- 冷却参数；
- 当前会话历史。

因此可能得到：

```text
01候选：[A, B, C]
06候选：[A, D, E]
18候选：[B, E, F]
```

服务端按 eous、06、18 的顺序合并并去重：

```text
候选并集：[A, B, C, D, E, F]
```

同时记录动作适用范围：

```text
A → [eous, 06]
B → [eous, 18]
F → [18]
```

候选并集才会写入 user prompt。

## 8. 4B 原始输出与服务端解析

4B 正常输出示例：

```json
{"r":[[3,9],[0,8],[5,6]],"w":"用户挥手靠近"}
```

服务端根据 `actions` 下标恢复动作码并归一化分数：

```json
{
  "ranked_actions": [
    {"action_code": "M4U1I1E0", "semantic_fit": 0.9},
    {"action_code": "M1U0I0E0", "semantic_fit": 0.8},
    {"action_code": "M2U1I1E1", "semantic_fit": 0.6}
  ],
  "reason": "用户挥手靠近",
  "compact_output": true,
  "latency_ms": 350.0,
  "image_attached": true,
  "finish_reason": "stop",
  "prompt_tokens": 675,
  "completion_tokens": 24
}
```

4B 不输出人格分、动态状态分、上下文分、历史惩罚、切换惩罚或最终动作。

## 9. 三人格如何使用共享 4B 结果

假设 4B 返回：

```text
A：0.9
E：0.8
F：0.7
```

而候选分别为：

```text
01：[A, B, C]
06：[A, D, E]
18：[B, E, F]
```

那么：

- 01 只使用 A 的 4B 分数，不能执行 E 或 F；
- 06 可以比较 A 和 E；
- 18 可以比较 E 和 F；
- 没被 4B 选入前三名的合法动作，语义分为 0，但仍保留本地评分记录；
- 若没有任何达到该人格响应阈值的合法语义评分，则进入人格规则回退。

每个人格对自己的合法候选计算：

```text
最终分 =
  semantic_weight × 4B语义分
+ personality_weight × 人格适配分
+ dynamic_state_weight × 动态状态分
+ context_weight × 上下文分
- history_weight × 历史重复惩罚
- transition_weight × 动作切换惩罚
```

然后选取 `final_score` 最高的动作。

## 10. “共享4B场景理由”与“本人格选择依据”

### 共享 4B 场景理由

来自 4B 输出的 `w`：

```text
用户挥手靠近
```

它只解释场景中有什么证据，不解释某个人格为何最终选择某动作。

### 本人格选择依据

来自本地融合算法，不是 4B 生成。当前 UI 显示最终获胜动作的分数摘要：

```text
本地融合：语义0.90，人格0.72，动态0.61，上下文0.85，综合0.78
```

服务端实际会为该人格所有合法候选计算完整分数，但 UI 目前只显示最终获胜候选的摘要。历史惩罚和切换惩罚显示在该人格面板的详细指标中。

规则回退时显示：

```text
规则回退：具体错误或无可用语义评分
```

## 11. 设计边界

当前架构刻意保证：

- 4B 不能输出动作库之外的动作；
- 4B 不能让某人格执行其本地候选之外的动作；
- 安全规则优先于模型；
- 人格不通过自然语言 prompt 注入；
- 三人格只共享场景语义，不共享人格状态和历史；
- 三人格对比只调用一次 4B；
- 最终动作始终由可审计的本地融合公式决定。

一句话概括：

> 本地候选生成器决定“允许选什么”，4B 决定“场景上哪些更合适”，本地人格融合决定“这个人格最终选哪个”。
