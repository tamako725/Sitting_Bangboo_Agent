# 4B事件动作层 v0.3

更新时间：2026-09-03
适用分支：`agent/llm-cs`

## 1. 结论

4B决策层已停止使用原有32个 `M*U*I*E*` 组合码，改为64个三段式事件动作码。新动作码表达“发生了什么、采用哪类回应、回应目的”，不再把M/E/U/I或人格编码进动作ID。

本次只迁移云端4B ExperienceEngine链路；传统规则引擎及其BVH/Lottie执行链仍保留旧码。当前没有为64个新动作建立BVH映射，UI可以显示决策，但不承诺实体动画可播放。

## 2. 决策链

`B/C/D结构化感知 -> 粗粒度事件提取 -> 安全/传感器门控 -> 合法候选 -> 4B语义评分 -> 本地人格融合 -> 最终事件动作`

- 事件提取覆盖人物出现/离开、对视、手势、距离趋势、触摸开始/持续/结束、粗暴触摸、VAD/ASR阶段和停止命令。
- 4B只看到公共感知、事件、会话阶段和合法动作卡，不接收角色ID、persona文本或人格参数。
- 01、06、18共用同一批事件动作和同一次4B语义评分；差异来自本地人格向量、动态状态、候选偏置、节奏与fallback。
- 安全停止、停止命令、触摸和边界动作在送入4B前硬门控。`TOUCH.END.RELEASE`只在触摸True到False的真实下降沿开放。
- 三人格对比仍是一次4B调用，不是三路模型并发。

## 3. 64个动作的实际决策过程

64个动作是完整动作库，不是每次请求都同时交给4B。每一帧决策先由本地程序缩小合法候选，再由4B只做场景语义评分，最后由本地人格融合选择一个动作。

### 3.1 标准化B/C/D输入

`normalize_perception()`先把三条感知线整理成统一事实：

- B线：人物、主用户、对视、手势、距离和距离趋势；
- C线：VAD、ASR文本、是否终句、ASR阶段、语义意图和关键词；
- D线：是否触摸、触摸位置/力度、粗暴触摸、移动/摇晃/跌倒和紧急停止。

原始跟踪元数据和人格配置不会交给4B。

### 3.2 从连续状态提取事件

系统比较当前事实和上一帧事实，生成本轮`events`。例如：

- 无人到有人：`user_appeared`；持续有人：`user_present`、`interaction_open`；
- 有人到无人：`user_departed`、`interaction_closing`；
- VAD上升沿：`speech_started`；持续讲话：`speech_streaming`；完整ASR文本：`speech_finished`；
- 触摸上升沿：`touch_started`；持续触摸：`touch_held`；下降沿：`touch_ended`；
- 靠近、远离、近距离、手势、对视、粗暴触摸和停止命令分别形成对应事件。

这里的事件是客观交互事实，不含“01会怎么做”之类的人格结论。

### 3.3 更新会话阶段

`VisitorSession`将连续输入归入一个阶段：`waiting`、`discovered`、`greeting`、`listening`、`responding`、`touching`、`boundary`、`farewell`或`resetting`。阶段先决定可以查看哪些动作域：

| 阶段 | 主要候选域 |
|---|---|
| waiting/resetting | IDLE、TRANSITION |
| discovered/greeting | SOCIAL、GESTURE、PROXIMITY、TRANSITION |
| listening | SPEECH.LISTEN |
| responding | SPEECH.RESPOND、GESTURE、TRANSITION |
| touching | TOUCH；真实触摸结束时可加入`TOUCH.END.RELEASE` |
| boundary | BOUNDARY/安全动作 |
| farewell | PROXIMITY、TRANSITION |

角色参数会影响阶段切换时间，例如01、06、18的问候延迟分别为0.40、0.65、0.20秒，触摸反应延迟分别为0.10、0.18、0.08秒。

### 3.4 本地硬门控生成合法候选

在64个动作上依次应用以下规则：

1. 紧急停止直接只保留`BOUNDARY.INTERRUPT.EMERGENCY`；停止命令直接只保留`BOUNDARY.INTERRUPT.COMMAND`，两者不调用4B竞争。
2. 去掉不属于当前会话阶段的动作。
3. 没有触摸时去掉普通TOUCH动作；没有真实触摸下降沿时去掉`TOUCH.END.RELEASE`。
4. 边界证据未达到角色阈值时去掉BOUNDARY动作。
5. 有人在场时去掉IDLE；没有有效手势时去掉GESTURE。
6. PROXIMITY按距离和趋势过滤：只有`approaching`才开放靠近回应，只有`retreating`才开放远离回应，`near`才开放近距离互动。
7. 去掉与上一动作完全相同的动作，并应用重复历史、冷却时间、高强度预算、害羞预算和显式负偏置。
8. greeting阶段再按人格的主动性预算限制SOCIAL候选数量：01最多2个、06最多1个、18最多3个。
9. 如果全部被过滤，至少保留`IDLE.OBSERVE.SCAN`作为确定性兜底。

动作卡中的`trigger_events`既用于告诉4B每个动作在语义上回应什么，也用于少数必须严格验证的本地门控。目前并非64个动作都按`trigger_events`逐字求交集：例如“这是提问、请求、好消息还是需要安慰”必须结合ASR文本和画面由4B判断，而触摸、手势、安全和距离等可验证条件由本地硬门控负责。

### 3.5 4B只做候选的语义评分

4B输入由以下部分组成：

- 当前会话阶段；
- 公共结构化感知和本轮`events`；
- 经过门控的候选动作卡，每张卡包含动作码、中文目的、动作域、强度和相关触发事件；
- 默认附带一张未经YOLO裁剪的完整画面。

输入中没有角色ID、persona文本、人格向量、候选偏置或人格fallback。4B也不直接决定最终动作，而是从当前合法候选中返回最多6项语义排序。最初使用Top-3，但三人格候选存在少量差异，Top-3可能无法覆盖某个角色；Top-6在保持短输出的同时，为三套本地融合保留足够的合法候选：

```json
{"r":[[2,9],[0,8],[4,7],[1,7],[5,6],[3,5]],"w":"用户正在提问"}
```

动作使用候选数组下标表示，整数分5至9在本地换算为0.5至0.9。低于当前角色`response_confidence`阈值的语义分会被丢弃；01、06、18阈值分别为0.50、0.58、0.40。例外是某个人格仅剩一个合法候选且4B明确将其排入结果：此时保留该语义分，因为共享排序是相对于三人格候选并集，不能用其他人格的高分选项把该人格唯一合法项误判为无效。

服务端不会让摄像头每一帧都无条件触发一次4B。它会为“阶段、ASR文本/终句、意图、触摸、粗暴/辱骂、当前事件、合法候选”生成推理签名；会话阶段或任一人格的合法候选变化时立即重新推理。模型调用失败后每秒重试一次。间隔内可以复用上一轮4B结果，但只有旧结果在当前候选集中仍合法时才采用，否则使用当前规则fallback，避免旧语义跨事件污染新动作。

### 3.6 本地人格融合产生最终动作

对每个仍有有效语义分的候选，本地计算六部分：

- `semantic_fit`：4B给出的场景语义分；
- `personality_fit`：角色9维人格向量与动作9维`style_features`的匹配均值，再叠加少量动作偏置和新奇偏好；
- `context_fit`：该动作域与当前触摸、语音、手势、距离、人物状态的匹配；
- `dynamic_state_fit`：激活度、参与度、信任、不安、边界激活、互动饱和度和疲劳与动作风格的动态匹配；
- `history_penalty`：最近窗口内重复该动作的惩罚；
- `transition_penalty`：从上一动作域切换到新动作域的节奏惩罚。

最终公式为：

```text
final_score =
    semantic_weight × semantic_fit
  + personality_weight × personality_fit
  + context_weight × context_fit
  + dynamic_state_weight × dynamic_state_fit
  - history_weight × history_penalty
  - transition_weight × transition_penalty
```

当前三角色的融合主权重相同：语义0.45、人格0.25、上下文0.20、动态状态0.10、历史惩罚0.07、切换惩罚0.03；人格向量、动作偏置、阶段阈值、预算、冷却和fallback不同。因此4B对同一场景只需评估一次，三个角色仍能选出不同动作。

本地取`final_score`最高者作为最终动作。UI中的“本人格选择依据”就是该最终候选的语义分、人格分、动态分、上下文分和综合分，而不是4B理由本身。

### 3.7 异常和规则回退

以下情况不采用模型选择：4B超时、JSON无法恢复、没有合法语义项、模型返回候选外动作，或所有语义分低于角色阈值。此时按当前角色配置依次检查：粗暴触摸、普通触摸、正在讲话、完整文本、人物在场、待机，选择列表中第一个仍合法的动作。UI会标记`selection_source=fallback`和具体错误/拒绝原因。

为避免“正常场景也频繁回退”，候选层还执行两项约束：TRANSITION动作必须命中真实边沿事件，离场动作必须处于farewell阶段或出现`user_departed`；三人格共用评分返回Top-6，而不是容易漏掉某个人格合法项的Top-3。服务端日志中的`[decision]`会逐人格打印`选择来源:动作码:错误或拒绝原因`，便于区分模型失败、阈值拒绝和候选不覆盖。

### 3.8 三人格同输入对比示例

以“新用户进入画面、尚未讲话和触摸”为例：

1. B线产生人物存在、对视、距离等事实，事件层产生`user_appeared`和`user_present`。
2. 会话从waiting进入discovered，随后按各角色问候延迟进入greeting。
3. 本地只保留SOCIAL及满足距离条件的少量候选，并按主动性预算裁剪。
4. 4B对三个人格候选并集只进行一次公共语义评分。
5. 三套本地融合分别计算，当前回放结果为：01选择`SOCIAL.NOTICE.ORIENT`，06选择`SOCIAL.NOTICE.ACKNOWLEDGE`，18选择`SOCIAL.ENGAGE.APPROACH`。
6. 三个结果分别显示在UI；不会启动三条4B推理线程。

因此最终动作不是“事件直接查表”，也不是“4B看见64个动作后拍脑袋直选”，而是“事件和规则先保证合法，4B判断场景语义，人格与历史在本地决定同一语义下的角色化表达”。

## 4. 动作目录

共64个动作：

### SOCIAL（8）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `SOCIAL.NOTICE.ORIENT` | 发现并转向用户 | user_appeared |
| `SOCIAL.NOTICE.ACKNOWLEDGE` | 确认用户存在 | user_present |
| `SOCIAL.ENGAGE.INVITE` | 主动邀请互动 | interaction_open |
| `SOCIAL.ENGAGE.APPROACH` | 积极拉近互动 | interaction_open |
| `SOCIAL.ENGAGE.MAINTAIN` | 维持当前互动 | user_present |
| `SOCIAL.ATTENTION.RETURN` | 重新吸引注意 | attention_lost |
| `SOCIAL.ATTENTION.SHARE` | 建立共同关注 | eye_contact |
| `SOCIAL.TRANSITION.WELCOME` | 欢迎进入互动 | user_approached |

### SPEECH（12）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `SPEECH.LISTEN.ATTEND` | 认真聆听 | speech_started |
| `SPEECH.LISTEN.BACKCHANNEL` | 讲话中给予反馈 | speech_streaming |
| `SPEECH.LISTEN.ENCOURAGE` | 鼓励继续讲话 | speech_paused |
| `SPEECH.RESPOND.ACKNOWLEDGE` | 表示听到和理解 | speech_finished |
| `SPEECH.RESPOND.ANSWER` | 回应问题 | question_or_request |
| `SPEECH.RESPOND.ACCEPT` | 接受用户请求 | request |
| `SPEECH.RESPOND.DECLINE` | 拒绝用户请求 | request |
| `SPEECH.RESPOND.CLARIFY` | 请求用户澄清 | speech_unclear |
| `SPEECH.RESPOND.CELEBRATE` | 积极回应好消息 | positive_news |
| `SPEECH.RESPOND.COMFORT` | 安慰和陪伴用户 | distress_disclosed |
| `SPEECH.RESPOND.PLAY_ALONG` | 配合用户玩笑 | playful_speech |
| `SPEECH.TURN.YIELD` | 把表达机会留给用户 | turn_transition |

### GESTURE（5）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `GESTURE.RESPOND.ACKNOWLEDGE` | 确认看见手势 | gesture_detected |
| `GESTURE.RESPOND.MIRROR` | 模仿或呼应手势 | gesture_detected |
| `GESTURE.RESPOND.RECIPROCATE` | 回以对应互动 | gesture_detected |
| `GESTURE.RESPOND.PLAY` | 把手势转为游戏 | gesture_detected |
| `GESTURE.RESPOND.UNCERTAIN` | 对手势表示疑惑 | gesture_unclear |

### PROXIMITY（7）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `PROXIMITY.APPROACH.WELCOME` | 欢迎用户靠近 | user_approaching |
| `PROXIMITY.APPROACH.OBSERVE` | 谨慎观察靠近 | user_approaching |
| `PROXIMITY.NEAR.ENGAGE` | 增强近距离互动 | user_near |
| `PROXIMITY.RETREAT.FOLLOW` | 关注正在离开的用户 | user_retreating |
| `PROXIMITY.RETREAT.RETAIN` | 尝试挽留用户 | user_retreating |
| `PROXIMITY.DEPARTURE.FAREWELL` | 回应用户离开 | user_departed |
| `PROXIMITY.SPACE.REQUEST` | 请求保持距离 | too_close |

### TOUCH（8）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `TOUCH.RESPOND.ACKNOWLEDGE` | 确认触摸 | touch_started |
| `TOUCH.RESPOND.ENJOY` | 享受温和触摸 | gentle_touch |
| `TOUCH.RESPOND.RECIPROCATE` | 积极回应触摸 | gentle_touch |
| `TOUCH.SUSTAIN.RELAX` | 持续触摸时放松 | touch_held |
| `TOUCH.SUSTAIN.PLAY` | 持续触摸中互动 | touch_held |
| `TOUCH.END.RELEASE` | 触摸结束后恢复 | touch_ended |
| `TOUCH.REJECT.WITHDRAW` | 躲避不适触摸 | rough_touch |
| `TOUCH.REJECT.PROTEST` | 抗议粗暴触摸 | rough_touch |

### BOUNDARY（7）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `BOUNDARY.DISCOMFORT.SIGNAL` | 表达不适 | boundary_violation |
| `BOUNDARY.WARNING.SOFT` | 温和警告 | boundary_violation |
| `BOUNDARY.WARNING.STRONG` | 强烈警告 | threat |
| `BOUNDARY.REJECT.ACTION` | 明确拒绝 | boundary_violation |
| `BOUNDARY.INTERRUPT.EMERGENCY` | 紧急停止 | safety_stop |
| `BOUNDARY.INTERRUPT.COMMAND` | 响应停止命令 | command_stop |
| `BOUNDARY.RECOVER.CAUTIOUS` | 警戒后谨慎恢复 | threat_cleared |

### IDLE（11）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `IDLE.OBSERVE.SCAN` | 待机观察周围 | no_active_event |
| `IDLE.SELF_PLAY.SMALL` | 轻微自娱 | idle |
| `IDLE.SELF_PLAY.ACTIVE` | 活跃自娱 | idle |
| `IDLE.CURIOSITY.INVESTIGATE` | 好奇探索 | ambient_change |
| `IDLE.BOREDOM.FIDGET` | 无聊小动作 | idle_long |
| `IDLE.ATTENTION.SEEK` | 吸引附近用户 | idle_long |
| `IDLE.REST.SETTLE` | 逐渐安静 | rest_ready |
| `IDLE.REST.DOZE` | 打瞌睡 | rest_ready |
| `IDLE.REST.SLEEP` | 进入睡眠 | idle_very_long |
| `IDLE.WAKE.ORIENT` | 醒来观察 | wake_event |
| `IDLE.WAKE.ENGAGE` | 醒来恢复互动 | wake_event |

### TRANSITION（6）

| 动作码 | 中文含义 | 触发事件 |
|---|---|---|
| `TRANSITION.INTERACTION.CLOSE` | 自然结束本轮互动 | interaction_closing |
| `TRANSITION.INTERACTION.REOPEN` | 重新开始互动 | interaction_reopened |
| `TRANSITION.EMOTION.SETTLE` | 从强烈反应恢复 | reaction_finished |
| `TRANSITION.ATTENTION.RELEASE` | 结束持续关注 | attention_ended |
| `TRANSITION.CONFUSION.RECOVER` | 从疑惑中恢复 | uncertainty_resolved |
| `TRANSITION.FAILURE.RECOVER` | 识别或执行失败后恢复 | processing_failed |

## 5. 人格边界

人格不是动作层。动作目录不包含“Eous版/06版/18版”，也不添加人格后缀；同一事件动作可以被三个角色选择。人格只在本地融合阶段改变候选排序和最终分数，因此不会增加4B prompt压力，也不会让模型学习三套角色说明。

## 6. 兼容与后续

- Windows UI读取 `selected_action` 与 `selected_action_name`，无需依赖旧码正则。
- 新目录schema为3、角色revision为0.3.0。
- BVH映射明确暂缓。动画资源就绪后，应另建“事件动作码 -> 可播放资源/变体”的适配层，不要把旧32码重新塞回4B候选。
- 在动画映射完成前，传统实体输出链继续使用原规则动作码；不要把两条链的动作字段混用。
