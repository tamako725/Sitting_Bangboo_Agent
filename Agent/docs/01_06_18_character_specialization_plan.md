# Random Play 01／06／18 Agent 人格特化工作规划

> 状态：v0.3参数化人格工程实现完成，待现场体验持续校准
> 文档版本：v0.3
> 初版日期：2026-08-26
> 最近更新：2026-09-03
> 工作分支：`agent/llm-cs`
> 修改范围：`Sitting_Bangboo_Agent/Agent`
> 上游文档：`docs/guide.md`、`docs/agent_work_plan.md`

> v0.3路线说明：第13至23节是对v0.2“完整persona进入Prompt、4B单独直选”方案的修订；若前文与后文冲突，以v0.3参数化方案为准。
> 2026-09-03动作层变更：4B ExperienceEngine 已用64个事件动作码完全替换原32个 `M*U*I*E*` 候选；本文中所有“32动作/旧动作码进入4B”的描述仅保留为历史设计记录，不再作为实现依据。人格仍只参与本地参数化融合，禁止进入Prompt；BVH适配暂缓。当前动作目录以 `docs/4b_event_action_layer_v0.3.md` 为准。

## 1. 已确认的产品形态

最终形态是三台实体分别固定一个角色：01／伊埃斯一台、06 一台、18 一台。

Agent 使用同一套代码基座。首次打开启动 UI 时选择当前实例的角色，之后以该角色运行。当前阶段不考虑运行过程中切换人格，也不设计一台实体在三个角色之间动态切换。

本轮工作的本质是：在当前 `agent/llm-cs` Agent 基座上增加三套人格，让不同人格在相同感知与上下文下，对现有动作产生不同的选择倾向。

## 2. 工作边界

本轮只修改：

```text
autodl-tmp/Sitting_Bangboo_Agent/Agent
```

本轮负责：

1. 启动 UI 中的角色选择。
2. 当前角色的配置加载与运行时标识。
3. 01、06、18 三套人格提示词。
4. 三个人格对现有 32 种逻辑动作的描述、偏好和必要限制。
5. 将当前角色信息传入大模型动作选择上下文。
6. 大模型异常时按当前人格执行确定性 fallback。
7. 角色选择、人格加载和动作选择差异的测试。

本轮不负责：

- BVH、Lottie、音频、音色、语音生成或角色外观的制作与拆分。
- 三台机器人的硬件部署、统一音频路由或同时收音仲裁。
- 多机之间的对话协调。
- 人脸身份是否共享，以及独立关系成长、用户档案迁移等设计。
- 根据围巾编号或外观自动识别当前角色。
- 运行期间热切换人格。
- 修改 `Agent` 目录以外的固件、资源库或其他项目。

资源与硬件仍沿用当前系统能够提供的内容。Agent 不对三角色是否拥有独立资源作假设，也不为此新增资源抽象。

## 3. 决策原则

`agent/llm-cs`继续使用大模型理解图片、语音和场景语义，但v0.3不再把完整人格文本的临场解释作为人格差异的主要来源。

目标链路为：

```text
启动 UI 选择 01／06／18
  -> 加载对应人格配置和提示词
  -> 使用当前共享感知、会话与事件上下文
  -> 程序生成安全且可执行的 allowed_actions
  -> 大模型从现有 32 种逻辑动作中直接选择 action_code
  -> 校验结果并交给现有动作执行链路
```

v0.2中的“大模型直选动作”保留为过渡实现。v0.3目标是由4B评估合法动作的语义适合度，再由本地人格参数融合选择现有`action_code`；仍不引入新的`behavior_id`或语义行为目录。

大模型仍然不能：

- 选择不在 `allowed_actions` 中的动作。
- 绕过停止、跌倒、触摸前提或其他安全约束。
- 直接生成电机角度、BVH 路径、ROS2 指令或系统命令。
- 在输出非法、超时或不可用时阻塞安全链路。

当前共有 32 种逻辑动作；实际不可播放的动作仍按现有代码和资产可用性从候选集中排除。本轮不补动作资源。

## 4. 旧规则处理原则

旧 `E/U/I` 与 `M1-M4` 规则不是新的人格决策来源。

处理原则统一为：

- 若旧代码、字段或测试不影响大模型主决策，则原样保留。
- 不为本轮人格功能专门删除旧实现。
- 不把旧规则重新接回人格主决策链路。
- 现有 `M*U*I*E*` 字符串继续作为 32 种动作的稳定 `action_code` 使用；其编码形式不代表仍由旧 E/U/I 与 M 规则决定最终动作。
- 只有安全过滤、动作可播放性和执行兼容所必需的现有逻辑可以继续参与候选约束。

## 5. 三人格基线

三套人格直接从当前伊埃斯 Agent 基座衍生。差异必须体现在提示词和动作选择倾向上，而不只是替换名字。

| 维度 | 01／伊埃斯 | 06 | 18 |
|---|---|---|---|
| 核心印象 | 好奇、机灵、亲近 | 安静、可靠、克制 | 热情、勤快、有接待感 |
| 主动程度 | 中高 | 低到中 | 高 |
| 面对陌生人 | 友善观察并尝试互动 | 先确认、后回应 | 主动欢迎并维持互动 |
| 回应风格 | 灵动、有探索感 | 简短、稳重 | 礼貌、积极 |
| 高强度动作 | 适量 | 较少 | 适量，偏积极而非害羞 |
| 害羞倾向 | 保留但避免重复 | 很低 | 很低，优先表现忙碌或慌张 |
| 空闲倾向 | 观察、寻找互动 | 安静值守 | 主动招呼、展示存在感 |
| 负面输入 | 克制表达边界 | 快速警觉并缩短回应 | 礼貌制止并结束接待 |

第一版人格属于项目设定，不宣称补全 06、18 的官方性格。具体提示词和动作偏好应以现场体验测试继续校准。

## 6. 建议实现结构

角色配置保持轻量，不创建资源副本：

```text
characters/
├── eous/
│   ├── character.toml
│   └── persona.md
├── 06/
│   ├── character.toml
│   └── persona.md
└── 18/
    ├── character.toml
    └── persona.md
```

内部角色 ID 固定为：

- `eous`：UI 显示“01／伊埃斯”。
- `06`：UI 显示“06”。
- `18`：UI 显示“18”。

`character.toml` 只保存 Agent 决策需要的元数据和参数，例如：

```toml
schema_version = 1
id = "18"
display_name = "18号"
revision = "0.1.0"

[selection]
initiative = 0.85
shyness = 0.10
response_energy = 0.75
repeat_window = 4
```

`persona.md` 至少描述：

- 角色身份与核心性格。
- 说话及非语言回应风格。
- 面对新来客、对视、夸奖、触摸、负面输入和告别时的倾向。
- 哪类现有动作应偏好、降低权重或避免连续使用。
- 禁止表达和不可突破的安全边界。

参数用于辅助组织提示词、候选排序或 fallback，不建立新的行为通道。

## 7. 模块改造范围

### 7.1 配置与角色加载

- 增加合法角色 ID 校验：`eous|06|18`。
- 提供统一的角色 profile loader。
- 默认角色保持 `eous`，保证未显式选择时兼容当前行为。
- 当前角色写入运行时状态和必要日志，方便确认实例身份。
- 角色配置缺失或非法时明确报错，不静默加载其他人格。

### 7.2 启动 UI

- 首次打开时展示 01／伊埃斯、06、18 三个选项。
- 选择结果用于本次 Agent 启动或保存为该实例的启动配置。
- 启动后不提供热切换入口。
- 若以后更换该实体角色，按“修改启动选择并重启 Agent”处理。

### 7.3 `experience.py` 与 LLM 选择

- 将当前固定的伊埃斯式 system prompt 拆为共享约束加角色人格提示词。
- 继续使用现有 32 个 `action_code` 及动作卡片。
- `allowed_actions` 继续由程序根据安全、传感器前提和可播放性生成。
- 将角色身份、人格原则和动作偏好加入模型输入。
- 模型直接返回 `action_code`、置信度与原因。
- 非法输出、超时和空响应使用当前角色的确定性 fallback。
- 不新增 `behavior_id`、`BehaviorCandidateBuilder`、`PersonalityPolicy` 或 `CharacterActionResolver`。

### 7.4 `decision_service.py`、API 与快照

- 初始化时加载当前角色 profile。
- 将角色传给 `ExperienceEngine`。
- 决策快照至少记录 `character_id`、角色 revision、`allowed_actions`、模型选择和最终 `action_code`。
- API 和调试页面显示当前角色，便于检查三台实例是否配置正确。
- 保持现有动作提交与输出协议不变。

### 7.5 不改动的区域

除非实现角色选择所必需，本轮不改：

- BVH/Lottie/音频资源映射与播放实现。
- ASR 音频路由和多机称呼消歧。
- 人脸识别与用户关系数据结构。
- ROS2、GPIO、运动插值和关节限位协议。
- 旧规则模块的内部结构。

## 8. 安全不变量

三人格共享同一套安全约束：

1. `SAFETY_OVERRIDE`、跌倒和急停优先于大模型。
2. `COMMAND_STOP` 不等待大模型选择。
3. 无真实触摸事实时禁止需要触摸前提的动作。
4. 无明确负面证据时禁止不适当的边界或攻击性反应。
5. 最终动作必须属于本次 `allowed_actions`。
6. 不可播放或缺少资源的动作不得进入最终执行。
7. 电机目标继续经过现有共享限位、速度和插值检查。
8. 模型故障不影响感知、停止和安全输出线程。
9. 人格参数只能改变合法动作中的偏好，不能放宽安全条件。

## 9. 实施阶段

### 阶段 1：角色配置与启动选择

- 建立三个轻量角色包。
- 增加角色 profile loader 和配置校验。
- 在启动 UI 增加三角色选择。
- 将当前角色写入运行时状态。

验收：三个角色都能从同一 Agent 启动；选择结果正确进入后端；运行中不会意外切换。

### 阶段 2：三套人格接入 LLM

- 抽离共享 system prompt。
- 编写三份人格提示词与动作偏好。
- 在 LLM 请求中加入当前角色上下文。
- 保持模型直接从 `allowed_actions` 返回现有动作码。

验收：相同输入下三人格能产生符合设定的不同选择，且结果始终属于合法候选集。

### 阶段 3：角色 fallback 与可观测性

- 为三人格定义简单、确定性的 fallback 顺序或权重。
- 在快照、日志和调试 UI 中显示角色及选择原因。
- 确认模型不可用时仍能安全运行。

验收：非法输出和超时不会回退成固定伊埃斯人格，也不会绕过安全约束。

### 阶段 4：回放测试与参数校准

- 使用相同输入回放三个角色。
- 调整主动性、害羞频率、动作重复和强度倾向。
- 检查伊埃斯基线没有明显倒退。

验收：角色差异稳定可辨，安全测试结果一致，现有执行链路不受影响。

## 10. 测试计划

### 10.1 配置与启动

- 三个合法角色均能加载。
- 非法角色 ID、缺失配置或 schema 不兼容时明确失败。
- 未选择时默认 `eous`。
- UI 选择与后端实际角色一致。
- 重启后按已选择的角色运行。

### 10.2 LLM 动作选择

- 模型只能返回 `allowed_actions` 中的现有动作码。
- 三人格使用不同 persona prompt，但共享安全提示和输出 schema。
- 非法 JSON、未知动作、超时和空响应均进入对应人格 fallback。
- prompt injection 不能扩展候选集或生成系统指令。
- 缺少资源的动作不会因人格偏好重新进入候选集。

### 10.3 人格差异

至少使用以下相同场景对三个角色进行回放：

- 无人待机。
- 新来客出现。
- 持续对视。
- 问候、夸奖、普通请求和告别。
- 用户说话但语义尚未完整。
- 轻触、持续触摸和粗暴触摸。
- 辱骂、不明确负面语言和停止命令。
- 摄像头、麦克风或大模型失效。

检查目标：共同安全条件一致，动作选择倾向不同，且不会连续机械重复同一高辨识度动作。

### 10.4 回归

- `eous` 保持当前伊埃斯体验基线。
- 原有 32 动作加载与执行测试继续通过。
- 现有动作快照、API 和输出服务兼容。
- 旧 E/U/I 与 M 规则的保留代码不干扰 LLM 最终选择。

## 11. 验收标准

功能验收：

- 同一套 Agent 可在启动时选择 `eous`、`06` 或 `18`。
- 当前实例只运行已选人格，改变人格需要重启。
- 三人格均由大模型直接从现有合法动作中选择最终 `action_code`。
- 所有最终动作都能追溯到角色提示词、输入上下文、候选集和模型结果。

安全验收：

- 非法动作执行率为 0。
- 无触摸事实时，触摸前提动作执行率为 0。
- 停止和安全响应不依赖 LLM 成功返回。
- 三人格不会改变关节、运动或硬件安全限制。

体验验收：

- 01 保持好奇、机灵、亲近和低频害羞。
- 06 表现安静可靠，低主动但不会显得完全无响应。
- 18 表现积极热情，面对新来客更倾向主动互动。
- 同一批典型场景中，三人格的动作分布和行为节奏存在稳定、可解释的差异。

范围验收：

- 没有新增语义行为中间层。
- 没有为三角色拆分或制作 BVH、Lottie、音频和外观资源。
- 没有修改人脸关系、多机音频路由或硬件协议。
- 所有代码修改均位于 `Sitting_Bangboo_Agent/Agent`。

## 12. 首轮任务清单

- [x] Windows首次启动角色选择、配置保存、6006/6008及正式Agent启动参数。
- [x] 最小角色profile schema与loader。
- [x] `eous`、`06`、`18`三套人格文件。
- [x] 共享安全约束与三套persona文件分离。
- [x] 候选过滤、排序、次数预算和人格fallback。
- [x] 从在线Prompt移除完整persona并建立本地参数策略。
- [x] 快照、API和Windows UI显示当前角色、revision及融合分数。
- [x] 角色异常测试和每场景30次确定性回放；现场体验参数继续迭代。

## 13. 2026-08-28 当前实现审计

本节记录v0.2计划已经完成和未完成的内容，避免继续按照“待实施”状态重复建设。

### 13.1 已完成

1. 已建立`characters/eous`、`characters/06`、`characters/18`三套角色包。
2. 已实现合法角色ID、schema、配置ID、动作码、bias范围和fallback字段校验。
3. 默认角色为`eous`，修改`[character].id`并重启后可以加载06或18。
4. ExperienceEngine已接收角色profile。
5. `candidate_bias`已经参与候选禁用、候选排序和冷却缩放。
6. `max_shy_actions`和`max_high_intensity_actions`已经参与候选限制。
7. 三角色已经具有不同的确定性fallback顺序。
8. 决策快照、Experience快照、单实例状态和健康API已经记录角色ID、显示名和revision。
9. 已有三人格加载、基础fallback差异、无触摸禁止M3、安全绕过模型和低害羞角色候选限制测试。

### 13.2 部分完成

1. `persona.md`已与共享安全提示分离，但当前仍把全文注入每次4B请求。
2. `candidate_bias`只覆盖部分动作，没有形成32动作统一风格模型。
3. `initiative`、`shyness`和`response_energy`能够加载，但没有系统性影响状态阈值、评分、节奏或恢复。
4. 偏好通过候选过滤和排序间接影响模型；模型输入没有按现有测试预期包含明确的`action_bias`。
5. API和快照可观察角色，但Windows调试UI没有醒目显示当前人格和revision。
6. 已有基础单元测试，但缺少配置损坏、模型超时、空响应、非法JSON、Prompt注入和完整场景回放。

### 13.3 未完成

1. 首次启动角色选择UI及实例级持久化。
2. `--character eous|06|18`启动参数。
3. 32动作统一风格特征。
4. 本地人格融合评分器。
5. 人格动态状态和恢复过程。
6. 三人格固定场景回放、动作分布统计和现场参数校准。
7. 人格参数对MotionPlayer节奏及未来Acting Gene连续EUI的影响。

按完整计划估算，当前总完成度约60%至65%；只看角色加载、LLM接入和fallback等后端基础，完成度约75%至80%。

## 14. v0.3人格实现原则

### 14.1 不再依赖完整persona在线解释

完整人格文本直接进入Prompt存在以下问题：

- 每次推理都消耗额外上下文和注意力。
- 4B需要同时理解图片、语音、候选动作和长人格描述，容易相互干扰。
- 同一人格原则可能被模型每次解释为不同动作。
- 人格差异依赖Prompt措辞，难以定量校准。
- 很难从日志中解释某个动作由哪个人格参数导致。

`persona.md`继续保留，但改为产品设定、参数依据、体验目标和人工审阅文档，不再每次完整注入4B。

### 14.2 模型负责理解，人格参数负责风格

目标结构：

```text
安全层产生hard_allowed_actions
  -> 4B评估场景与动作的semantic_fit
  -> 本地人格策略计算personality_fit
  -> 上下文策略计算context_fit
  -> 历史层计算重复、冷却和饱和惩罚
  -> 过渡层计算动作切换成本
  -> 融合评分并选择现有action_code
```

`SAFETY_OVERRIDE`和`COMMAND_STOP`继续绕过评分与LLM。

## 15. 32动作统一风格特征

不建议手工维护“三人格×32动作”的96套独立权重。应为每个动作只标注一次统一风格特征，再用人格向量计算匹配度。

每个ActionCard建议增加：

```toml
[style_features]
initiative = 0.0
energy = 0.0
interaction = 0.0
shyness = 0.0
vigilance = 0.0
warmth = 0.0
playfulness = 0.0
touch_affinity = 0.0
boundary_strength = 0.0
```

| 动作特征 | 含义 | 主要影响 |
|---|---|---|
| `initiative` | 主动发起程度 | 新来客、空闲主动动作 |
| `energy` | 能量与表现强度 | 高强度预算、动作节奏 |
| `interaction` | 接近和维持互动倾向 | 邀请、回应、陪伴 |
| `shyness` | 害羞、偷看和迟疑 | 害羞预算和冷却 |
| `vigilance` | 警觉、观察和防备 | 不确定或负面输入 |
| `warmth` | 温和、友善和安抚 | 正常回应和触摸 |
| `playfulness` | 玩耍、探索和灵动 | 伊埃斯探索式差异 |
| `touch_affinity` | 对触摸和贴近的接受度 | 仅在真实D线事实下生效 |
| `boundary_strength` | 制止、回避和收缩强度 | boundary状态 |

例如`M1U0I1E1（主动邀请关注）`初始标注可以是：

```text
initiative=0.90, energy=0.70, interaction=0.90,
shyness=0.10, vigilance=0.10, warmth=0.80,
playfulness=0.70, touch_affinity=0.00, boundary_strength=0.00
```

所有数值必须通过固定场景回放校准，不能只凭名称一次性确定。

## 16. 稳定人格参数

每个角色增加稳定traits：

```toml
[traits]
initiative = 0.50
expressiveness = 0.50
sociability = 0.50
shyness = 0.50
vigilance = 0.50
warmth = 0.50
playfulness = 0.50
touch_affinity = 0.50
boundary_strength = 0.50
novelty_preference = 0.50
```

三人格第一轮工程基线：

| 参数 | 伊埃斯 | 06 | 18 |
|---|---:|---:|---:|
| initiative | 0.72 | 0.35 | 0.90 |
| expressiveness | 0.70 | 0.35 | 0.82 |
| sociability | 0.78 | 0.55 | 0.95 |
| shyness | 0.45 | 0.08 | 0.06 |
| vigilance | 0.45 | 0.65 | 0.35 |
| warmth | 0.78 | 0.62 | 0.90 |
| playfulness | 0.85 | 0.25 | 0.62 |
| touch_affinity | 0.65 | 0.42 | 0.55 |
| boundary_strength | 0.55 | 0.78 | 0.65 |
| novelty_preference | 0.82 | 0.35 | 0.55 |

这些值不宣称是官方设定，必须通过回放和现场体验调整。

## 17. 参数影响规划

人格参数不能只影响候选排序，应覆盖以下六个环节。

### 17.1 状态触发阈值

```toml
[thresholds]
greeting_delay_seconds = 0.40
response_confidence = 0.50
boundary_evidence = 0.70
touch_reaction_seconds = 0.10
farewell_absence_seconds = 2.00
idle_action_seconds = 10.00
```

- 18更快主动问候，但不能跳过人物稳定确认。
- 06观察时间更长，但必须给出“已经注意到”的低强度反馈。
- 伊埃斯处于两者之间，并更容易选择探索式动作。

### 17.2 候选组成

- `initiative`影响主动M1动作进入候选的门槛。
- `shyness`和害羞预算共同决定害羞动作是否进入候选。
- `vigilance`和`boundary_strength`只在存在负面证据时调节边界候选。
- `touch_affinity`只能在`touch_active=true`后影响M3内部选择，不能放宽触摸前提。
- `expressiveness`影响高强度动作预算，不改变动作可播放性。

### 17.3 动作评分

```text
personality_fit(action)
  = dot(character_traits, action_style_features)
```

计算前必须统一归一化并处理互斥维度。例如高`shyness`不能自动提高所有高`unease`边界动作。

### 17.4 动作历史与重复

```toml
[history]
repeat_window = 5
repeat_penalty = 0.70
high_intensity_cooldown_seconds = 20.0
shy_cooldown_seconds = 60.0
interaction_saturation = 0.85
```

- 伊埃斯新奇度高，重复惩罚较强。
- 06允许稳定低强度确认重复，但减少频繁切换。
- 18可以持续互动，但不能机械重复同一欢迎动作。

### 17.5 动作节奏

```toml
[rhythm]
action_tempo_scale = 1.00
response_hold_scale = 1.00
transition_patience = 0.50
idle_motion_interval_scale = 1.00
```

- 06动作稍慢、停顿更完整、切换更少。
- 18反应更快、衔接更积极。
- 伊埃斯保留短观察、探索和灵动变化。

第一阶段只将节奏参数写入决策快照，不直接改MotionPlayer；完成动作回归后再逐项启用。

### 17.6 状态恢复

```toml
[recovery]
unease_half_life_seconds = 15.0
engagement_half_life_seconds = 20.0
boundary_hold_seconds = 5.0
social_recovery_rate = 0.70
```

粗暴触摸后：06快速收缩并维持较久警觉；18礼貌制止后较快恢复接待；伊埃斯先回避，再试探性恢复互动。

## 18. 稳定人格与动态状态分离

稳定人格在启动后不变化：

```text
initiative, expressiveness, sociability, shyness,
vigilance, warmth, playfulness, touch_affinity,
boundary_strength, novelty_preference
```

动态状态随交互变化：

```text
activation, unease, engagement, trust,
fatigue, boundary_activation, interaction_saturation
```

更新链：

```text
感知事件
  -> 按人格traits更新动态状态
  -> 按recovery参数衰减
  -> 动态状态参与当前动作评分
```

建议新增`CharacterRuntimeState`。它只维护人格相关连续状态，不创建新的动作或行为ID。

## 19. 4B输入与融合评分

4B只接收当前B/C/D、门控后的完整图片、phase和经过硬安全过滤的动作卡片，不再接收完整persona正文。

过渡版本继续返回单一动作和语义置信度；目标版本返回Top-K：

```json
{
  "ranked_actions": [
    {"action_code": "M1U0I1E1", "semantic_fit": 0.90},
    {"action_code": "M1U0I0E1", "semantic_fit": 0.78},
    {"action_code": "M1U0I1E0", "semantic_fit": 0.61}
  ]
}
```

第一轮融合公式：

```text
final_score(action)
  = 0.45 * semantic_fit
  + 0.25 * personality_fit
  + 0.20 * context_fit
  + 0.10 * dynamic_state_fit
  - 0.07 * history_penalty
  - 0.03 * transition_penalty
```

权重必须配置化并通过回放校准。日志至少记录五项分数和最终分数，使动作可以解释为由场景、人设、历史还是切换成本推动。

## 20. 建议角色配置v2

```toml
schema_version = 2
id = "18"
display_name = "18号"
revision = "0.2.0"

[traits]
initiative = 0.90
expressiveness = 0.82
sociability = 0.95
shyness = 0.06
vigilance = 0.35
warmth = 0.90
playfulness = 0.62
touch_affinity = 0.55
boundary_strength = 0.65
novelty_preference = 0.55

[thresholds]
greeting_delay_seconds = 0.20
response_confidence = 0.40
boundary_evidence = 0.65
farewell_absence_seconds = 2.50
idle_action_seconds = 8.00

[budgets]
high_intensity_actions = 2
shy_actions = 0
initiative_actions = 3
interaction_saturation = 0.85

[history]
repeat_window = 4
repeat_penalty = 0.65
high_intensity_cooldown_seconds = 20.0
shy_cooldown_seconds = 90.0

[rhythm]
action_tempo_scale = 1.08
response_hold_scale = 0.90
transition_patience = 0.35

[recovery]
unease_half_life_seconds = 10.0
engagement_half_life_seconds = 18.0
boundary_hold_seconds = 4.0
social_recovery_rate = 0.80
```

迁移期保留`candidate_bias`和fallback。完成32动作风格标注和融合评分后，稀疏bias只用于少数角色特例。

## 21. 参数化人格实施顺序

### 阶段A：修正当前实现

1. 从4B Prompt中移除完整persona正文。
2. 修复现有测试对`action_bias`字段的预期与实现不一致。
3. 增加`--character`参数和UI当前人格显示。
4. 保留现有fallback和候选安全过滤。

### 阶段B：动作特征与稳定人格

1. 为32动作标注统一`style_features`。
2. 将三角色配置升级到schema v2。
3. 实现`PersonalityScorer`。
4. 日志公开personality_fit和每个维度贡献。

### 阶段C：4B语义评分融合

1. 先让4B单选并输出semantic confidence。
2. 再迁移到Top-K semantic_fit。
3. 本地融合人格、上下文、历史与过渡成本。
4. 非法或超时继续使用人格fallback。

### 阶段D：动态状态与节奏

1. 增加`CharacterRuntimeState`。
2. 实现人格化刺激响应和半衰期恢复。
3. 先只观察动态状态，不修改MotionPlayer。
4. 回归稳定后逐步启用tempo、hold和transition参数。

### 阶段E：后续独立工作（不属于本轮人格特化）

其他动作生成项目的接入是独立任务。本轮不读取、不依赖、不修改其他项目；人格特化只在SBA内部公开`traits`、`dynamic_state`、`rhythm`和最终动作快照。

## 22. 新增测试与验收指标

### 22.1 参数单元测试

- 所有traits和阈值范围合法。
- 三角色参数加载后数值不同。
- 动作风格特征完整覆盖32动作。
- 触摸亲和不能让无触摸场景进入M3。
- 边界强度不能在无负面证据时生成boundary动作。
- 节奏参数不能绕过MotionPlayer安全限制。

### 22.2 同场景回放

每个固定场景至少运行30次，记录：动作分布、首次响应时间、高强度动作比例、害羞比例、重复率、boundary误触发率、fallback率和三角色动作分布距离。

### 22.3 体验目标

- 伊埃斯：动作变化更丰富，探索和轻度害羞可见但不重复。
- 06：首次反馈略慢但稳定，低强度和警觉确认更突出。
- 18：主动响应更快，欢迎和维持互动动作占比更高。
- 三角色在停止、急停、跌落、无触摸和非法模型输出上的结果完全一致。

## 23. v0.3完成定义

1. 完整persona不再进入每次4B请求。
2. 32动作具有统一、可审阅的风格特征。
3. 三人格稳定参数影响触发、候选、评分、历史、节奏和恢复，而不只影响排序。
4. 每次动作可以输出语义、人设、上下文、历史和切换成本的分项解释。
5. 三人格在同一场景集上呈现稳定、统计可辨的差异。
6. 共同安全约束和硬件限制没有因人格参数而改变。
7. 人格动态状态与节奏参数已在SBA决策快照中独立公开，不依赖其他项目。

## 24. v0.3实施结果（2026-08-28）

已完成：

1. 6006、6008和正式Agent均支持`--character eous|06|18`，人格只在启动时确定。
2. Windows首次运行选择人格并写入本机`client_config.json`；连接后显示云端实际人格和revision，不一致时提示使用对应启动参数重启服务。
3. 完整persona不进入4B；4B只返回合法动作Top-K语义分，本地完成安全校验和人格融合。
4. 32个动作均具有9维`style_features`，三角色配置均升级为schema v2。
5. traits、thresholds、budgets、history、rhythm、recovery和fusion权重均完成加载校验；问候、触摸、离场、空闲、边界证据、候选预算、重复冷却和响应置信度已进入决策。
6. `CharacterRuntimeState`维护activation、unease、engagement、trust、fatigue、boundary activation和interaction saturation；状态恢复及`dynamic_state_fit`参与最终评分。
7. 决策快照公开语义、人设、上下文、动态状态、历史、切换成本和最终分数，以及各trait贡献。
8. 人格专项pytest通过；固定场景每人格每项30次回放通过。安全停止结果一致，01、06、18在新来客场景分别稳定选择主动发现、温和找人和主动邀请关注。

按第17.5节约定，`action_tempo_scale`、`response_hold_scale`和`idle_motion_interval_scale`当前只随决策快照输出，不直接修改MotionPlayer；这属于硬件动作回归后的后续启用项，不是本轮未接线缺陷。

现场体验校准是持续工作：schema v2数值和少量`candidate_bias`是首轮工程基线，应根据真实摄像头、语音、触觉和动作资源表现继续调整。
