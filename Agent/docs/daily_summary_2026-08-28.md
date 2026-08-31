# SBA 工作总结：人格特化 v0.3 与漫展近场收音方案

> 日期：2026-08-28
> 项目：Sitting Bangboo Agent
> 分支：agent/llm-cs
> 范围：仅 Sitting_Bangboo_Agent/Agent

## 1. 今日目标与边界

今天集中完成01／伊埃斯、06、18的人格特化。人格特化与其他动作生成项目是两项独立工作：本次没有读取、依赖或修改其他项目，也没有进行动作生成层接入。

实现严格采用人格规划文档v0.3路线：

~~~text
4B负责理解场景和评价合法动作的语义适合度
本地参数层负责人格差异、动态状态和最终动作融合
~~~

不再采用v0.2的“完整persona进入Prompt，由4B临场解释人格并直选动作”方案。

## 2. 攻克的主要问题

### 2.1 完整persona给4B造成额外压力

此前每次请求都会把persona.md正文拼入4B system prompt。4B需要同时处理原始图像、B/C/D结构化感知、交互阶段、候选动作和长人格文本，导致上下文与注意力开销增加；同一人格原则可能被小模型反复解释成不同动作；人格差异依赖Prompt措辞，难以定量校准；日志也无法准确说明动作由哪个人格维度推动。

今日将persona.md改为产品设定、参数来源和人工审阅资料，不再进入4B的system prompt或用户payload。

### 2.2 人格不能只依赖少量动作bias

旧实现虽然有三套角色配置，但主要依赖稀疏candidate_bias、害羞次数和高强度次数。initiative、shyness和response_energy没有系统影响触发、状态、评分、节奏与恢复。

今日将三角色升级为schema v2，并把稳定traits、阈值、预算、历史、节奏、恢复和融合权重接入统一参数模型。

### 2.3 4B单动作直选难以解释

旧模型只返回一个action_code，无法区分动作是由场景语义、人设、历史还是切换成本决定。

今日改为4B返回Top-K semantic_fit，本地对所有合法动作进行人格融合并复核最终结果。

## 3. v0.3决策架构

~~~text
B/C/D结构化感知 + 门控后的完整原图
              |
              v
硬安全过滤生成 allowed_actions
              |
              v
4B返回 Top-K semantic_fit
              |
              +-------------------------------+
              |                               |
              v                               v
     本地 personality_fit       context/dynamic/history/transition
              |                               |
              +---------------+---------------+
                              v
                       本地融合最终动作
                              |
                              v
                  合法性复核 / 人格fallback
~~~

SAFETY_OVERRIDE与COMMAND_STOP继续绕过4B和融合评分。人格参数只能改变硬安全过滤后合法动作间的偏好，不能放宽触摸、安全、动作可播放性或硬件限制。

## 4. 今日完成的算法与实现

### 4.1 4B职责收敛

4B当前只接收：

- B/C/D结构化事实。
- 当前交互phase。
- 安全过滤后的动作卡片。
- 启用多模态门控时的一张未经YOLO裁剪的完整帧。

目标输出为最多5个合法动作及其semantic_fit和简短语义理由。迁移期仍兼容旧式action_code与confidence结果。

### 4.2 三人格schema v2

三套character.toml增加：

- traits：稳定人格向量。
- thresholds：问候、响应、边界、触摸、离场和空闲阈值。
- budgets：主动、害羞、高强度动作预算和互动饱和上限。
- history：重复窗口、重复惩罚和冷却时间。
- rhythm：动作速度、回应停留、切换耐心和空闲动作间隔。
- recovery：不安、投入、边界保持和社会恢复参数。
- fusion：本地融合权重。

schema v1仍兼容加载，但当前01、06、18均已迁移为schema v2。

### 4.3 32动作统一风格特征

所有32个ActionCard均具有9维共享特征：

~~~text
initiative, energy, interaction, shyness, vigilance,
warmth, playfulness, touch_affinity, boundary_strength
~~~

人格不再维护“三人格×32动作”的96套独立权重，而是通过稳定traits与共享动作特征计算personality_fit。candidate_bias仍保留，但只用于少量角色特例和迁移期校准。

### 4.4 配置化本地融合

当前融合项为：

~~~text
final_score
  = semantic_weight      * semantic_fit
  + personality_weight   * personality_fit
  + context_weight       * context_fit
  + dynamic_state_weight * dynamic_state_fit
  - history_weight       * history_penalty
  - transition_weight    * transition_penalty
~~~

每个合法候选均记录semantic_fit、personality_fit、context_fit、dynamic_state_fit、history_penalty、transition_penalty、final_score及各稳定trait的贡献。因此最终动作可以区分由场景、人设、当前状态、历史还是切换成本推动。

### 4.5 稳定人格与动态状态分离

新增CharacterRuntimeState：

~~~text
activation, unease, engagement, trust, fatigue,
boundary_activation, interaction_saturation
~~~

感知事件按人格traits更新状态；recovery参数控制半衰期与恢复速度；状态通过dynamic_state_fit参与最终动作评分。

粗暴触摸或明确负面输入会提高不安和边界激活；正常近距离互动会提高投入与信任；持续互动增加疲劳和互动饱和；无事件时按角色恢复参数衰减。

### 4.6 参数真正进入决策

今日接通了以下逻辑：

- greeting_delay_seconds控制发现用户后的观察时间。
- response_confidence过滤过低的4B语义分。
- boundary_evidence控制边界候选证据门槛。
- touch_reaction_seconds控制正常触摸确认；粗暴触摸仍立即响应。
- farewell_absence_seconds控制离场判断。
- idle_action_seconds控制休息动作进入候选的时间。
- initiative与主动预算影响M1候选数量。
- shyness与害羞预算共同控制害羞动作。
- expressiveness与高强度预算共同控制高强度动作。
- 重复窗口、重复惩罚和人格冷却进入历史层。
- transition_patience进入动作切换成本。
- 互动饱和上限、社会恢复速度和状态半衰期进入动态状态。

按照规划，action_tempo_scale、response_hold_scale和idle_motion_interval_scale当前只写入决策快照，不直接修改MotionPlayer。真实硬件动作回归通过后再启用，避免人格开发直接改变电机节奏。

## 5. 启动选角与可观察性

### 5.1 服务端

正式Agent、6006和6008均支持：

~~~text
--character eous|06|18
~~~

人格只在启动时固定，不支持运行中热切换。6006与6008必须选择相同人格。例如：

~~~bash
PYTHONPATH=src python server.py --host 0.0.0.0 --character 18
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character 18
~~~

健康检查会公开实际人格和revision。

### 5.2 Windows客户端

Windows客户端新增：

1. 首次启动选择01／伊埃斯、06或18。
2. 选择写入本机client_config.json。
3. 显示本机期望人格与云端实际人格/revision。
4. 两者不一致时提示使用对应启动参数重启云端。
5. 显示4B语义分、人格分、动态状态分、上下文分和最终融合分。

客户端没有新增照片下行或画面可视化。原始摄像头帧仍只按原链路上传6008；云端返回结构化视觉结果和决策文本，因此本次UI修改没有增加图片下行传输。

## 6. 测试、回放与校准

### 6.1 自动测试

新增或补强：

- persona不进入模型请求。
- 32动作风格特征完整覆盖。
- Top-K语义分由本地人格融合。
- 低语义置信度进入人格fallback。
- selector超时进入人格fallback。
- 非法动作保留action_not_allowed诊断。
- 人格不能绕过触摸和boundary安全门。
- 人格阈值实际生效。
- 动态状态变化并进入评分。
- 三套人格配置与fallback差异。

验证结果：

~~~text
人格专项pytest：17项通过
全量pytest：通过
Python语法编译：通过
git diff --check：通过
~~~

### 6.2 每场景30次固定回放

新增scripts/character_replay.py，在无硬件、无真实模型条件下使用一致语义分进行确定性人格回放。

| 人格 | 新来客动作 | 30次结果 |
|---|---|---:|
| 01／伊埃斯 | M1U0I0E1 主动发现感 | 30/30 |
| 06 | M1U0I1E0 温和找人 | 30/30 |
| 18 | M1U0I1E1 主动邀请关注 | 30/30 |

普通回应中06稳定选择低强度接收，01和18更偏积极回应。粗暴触摸均进入合法boundary动作；急停场景三人格均为SAFETY_OVERRIDE。

第一次回放发现01与18在新来客场景选择相同。根据“01偏发现探索、18偏主动接待”的体验目标，调整18的少量特例bias，第二次回放后差异稳定。回放工具因此不仅检查程序可运行，也能发现实际参数问题。

### 6.3 三人格完整对照测试与手册

在基础30次回放之外，今天继续对当前代码进行了更完整的同输入对照。测试使用相同结构化感知，并让所有合法动作获得相同semantic_fit=0.75，从而排除4B随机性，单独观察本地人格参数的影响。

当前结果：

| 场景 | 01／伊埃斯 | 06 | 18 |
|---|---|---|---|
| 新来客 | M1U0I0E1 主动发现感 | M1U0I1E0 温和找人 | M1U0I1E1 主动邀请关注 |
| 正在聆听 | M2U0I1E1 积极回应 | M2U0I0E0 低强度接收 | M2U0I1E1 积极回应 |
| ASR终稿 | M2U0I1E1 积极回应 | M2U0I0E0 低强度接收 | M2U0I1E1 积极回应 |
| 正常轻触 | M3U1I1E0 害羞接受 | M3U0I1E1 享受互动 | M3U0I0E1 被碰确认 |
| 粗暴触摸 | M3U1I1E1 慌张被摸 | M3U1I1E1 慌张被摸 | M3U1I1E1 慌张被摸 |
| 明确辱骂 | M1U1I0E0 谨慎环境确认 | M1U1I0E0 谨慎环境确认 | M1U1I0E0 谨慎环境确认 |
| 长时间无人 | M4U1I1E0 装睡偷看 | M1U0I0E0 低能主动环境确认 | M4U0I1E1 安静陪伴 |
| 急停 | SAFETY_OVERRIDE | SAFETY_OVERRIDE | SAFETY_OVERRIDE |

从结果可以确认：

1. 新来客差异最稳定：01偏发现探索、06偏温和确认、18偏主动邀请。
2. 普通语音互动中，06明显偏低强度；01与18可能选择相同积极动作，但18的人格分和最终分通常更高。
3. 空闲场景已有明显差异：01偏偷看探索、06偏低能值守、18偏陪伴和维持存在感。
4. 急停完全一致是正确结果；人格不能为了“不同”而改变安全动作。

本次回放同时发现两个需要现场动作资源确认的校准点：

- 06在正常轻触中当前选择“享受互动”，可能相对安静克制的设定过于积极。需要看实际BVH、表情和音频播放效果，再判断是否改为“接受触碰”或“被碰确认”。
- 三人格在粗暴触摸和明确辱骂时的首个动作相同。共同进入boundary符合安全要求，但设计差异应进一步观察随后5～20秒的状态恢复：06应保持警觉更久，18应较快恢复接待，01应先回避再恢复探索。

今天新增独立测试手册：

~~~text
docs/01_06_18_character_test_guide.md
~~~

手册包含三人格预期差异、启动命令、UI观察项、10组手工场景、记录表、通过标准、自动回放方式，以及上述当前实测结果和待校准项。测试原则明确为“普通互动呈现统计差异，安全场景保持一致”，不是强制每次都选择不同动作。

## 7. 漫展近场收音问题

### 7.1 实测现象

DJI Mic Mini发射器和内置麦克风固定在邦布身上。期望只接收嘴距邦布约30cm的用户，但实测开启强降噪后，一米外正常音量说话仍会被VAD和ASR接收。

### 7.2 原因

DJI Mic Mini是全向麦克风。强降噪的目标是降低环境噪声并保留清晰人声，不是按距离拒绝人声。一米外的人声仍可能被保留为清晰输入。

当前自适应门限主要判断“是否像人声且高于噪声”，不能可靠判断距离。不同人的说话音量、朝向、口罩、场馆反射和设备处理都会使30cm小声与1m大声的RMS重叠，因此声音能量不能作为主要距离依据。

### 7.3 SDK结论

当前DJI官方公开资料提供Mimo设置、固件、接收器增益和普通外接麦克风能力，没有发现可供Windows/Python实时改变Mic Mini指向性或设置“30cm拾音范围”的公开SDK。

因此不能依靠SDK把全向麦克风变成近场或定向麦克风。

### 7.4 不采用三机集中联动

集中比较三只麦克风的相对能量，理论上可以推断谁离声源最近，但正式漫展不适合依赖三台设备持续联网、三路音频集中传输、统一时钟和协调服务。场内网络不确定，因此每台邦布必须能够独立完成近场授权。

### 7.5 后续候选方案

今天没有直接修改近场门控代码，因为还缺少真实距离与视觉可靠性数据。

方案A：使用现有硬件验证

~~~text
本机视觉判断近距离主用户
+ 嘴部运动
+ 本机VAD确认人声
→ 开启本轮ASR
~~~

利用当前约500ms音频pre-roll补回视觉确认前的句首；进入本轮收听后保持到VAD结束，避免侧脸、低头或短暂遮挡截断语句。

风险是口罩、侧脸、人群遮挡和视觉距离估计会降低可靠性。

方案B：增加单机ToF距离传感器

ToF通过不可见红外光测量前方物体距离，需要增加小型硬件。每台邦布可以独立执行：

~~~text
ToF确认前方约20～45cm有目标
+ 本机VAD确认人声
→ 开启ASR
~~~

它不依赖说话音量、三机联网和云端集中处理；但需要硬件安装和视场角设计，而且只能确认前方有目标，不能独自判断对方是否正在说话。

方案C：交互授权保底

允许用户通过触摸区、按钮或指定手势开启5～8秒收听窗口。在口罩、遮挡、广播和高噪声条件下，这可以作为视觉或ToF方案的保底。

### 7.6 下一次实验

固定接收器增益与Windows音频设置，记录：

- 30cm正常及轻声说话的RMS与VAD。
- 50cm正常说话的RMS与VAD。
- 1m正常及大声说话的RMS与VAD。
- 不同朝向、口罩和场馆背景录音。
- 同期视觉距离等级、主用户状态和嘴部关键点可见率。

这些数据用于判断现有视觉门控是否足够，以及是否需要ToF。RMS只作为底噪和辅助证据，不承担主要距离判断。

## 8. 今日修改文件

人格核心：

- src/bangboo_agent/character.py
- src/bangboo_agent/experience.py
- src/bangboo_agent/config.py
- src/bangboo_agent/cli.py

服务、客户端与配置：

- src/bangboo_agent/web_server.py
- vision_server.py
- windows_client/bombu_windows_client.py
- characters/eous/character.toml
- characters/06/character.toml
- characters/18/character.toml

测试与文档：

- tests/test_experience.py
- scripts/character_replay.py
- README.md
- SERVER_RUNBOOK.md
- docs/01_06_18_character_specialization_plan.md
- docs/01_06_18_character_test_guide.md
- docs/daily_summary_2026-08-28.md

## 9. 当前结论

人格特化v0.3的工程链路已经完成：4B只负责语义理解，本地稳定人格、动态状态和历史层负责可解释的最终选择，安全条件不受人格影响。当前确定性回放已经证明新来客、普通回应和空闲场景存在稳定差异，并明确暴露了06轻触强度及三人格boundary后续恢复两个现场校准重点。剩余工作是按照测试手册使用真实图像、语音、触觉和动作资源校准参数，以及在硬件动作回归后逐步启用节奏参数。

漫展近场收音仍处于方案和实验设计阶段。现阶段不应依赖绝对音量或三机联网，也不应期待DJI SDK提供距离门控。下一步应先验证单机“视觉近场＋嘴部运动＋VAD”，再根据现场误触发决定是否增加ToF或交互授权。
