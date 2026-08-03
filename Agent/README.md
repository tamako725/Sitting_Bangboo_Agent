# Bangboo Agent

本目录是 Bangboo 的独立运行 Agent，当前版本为 `0.3.0`。它负责B/C/D感知采集、2026-07规则决策、可选用户身份/友好度/熟悉度、动作资源解析、7电机目标、动态表情、音频命令、ROS2发布和只读状态服务。

工程运行时不会导入或访问旧 `Bangboo_Rule_Based_Agent-Head_with_sim`。识别源码、模型、Python环境、CUDA运行库、ffmpeg和XLA `libdevice` 均位于当前 `Agent` 内。相邻的 `../动作集` 是唯一的动作资源来源，并始终按只读方式访问；Agent不会在动作集内创建缓存、快照、日志或临时文件。

## 1. 系统边界

Agent负责：

- B线：摄像头、人体/主用户、人脸、HSEmotion表情、对视、按人脸面积估算距离、静态手势和遮挡识别。
- C线：麦克风、VAD、近场语音、ASR、语音情绪、关键词、语义意图、巨响和节拍事件。
- D线：生产配置默认禁用；网页联调时可显式启用ROS2仿真触摸输入。
- Coordinator：只采集和标记B/C/D新鲜度，不做决策。
- User profile：可选的SFace身份识别、30秒+M2自动注册门槛、友好度与熟悉度；私有生物特征只在专用进程和目录中流转。
- Decision：使用0.3.0规则引擎产生M、E/U/I、判定原因、刺激事件和动作码。
- Output：读取动作包，播放BVH/表情/音频时间线，产生7电机目标；可选发布真实ROS2命令。
- State API：向网页仿真提供只读JSON和B线JPEG。

Agent不负责：

- 网页中的动作选择，以及任意或生产传感器数据注入；仅支持显式开启的、固定协议的ROS2网页触摸仿真。
- 绕过决策直接执行任意动作的HTTP控制接口。
- 修改、补全或自动迁移动作集资源。
- D线硬件识别；必须另行实现适配器后才能启用。
- 真实电机驱动、CAN协议或ESP32串口协议本身；当前输出是ROS2 `std_msgs/msg/String` 话题。

## 2. 当前处理链

```text
笔记本摄像头
  -> B线：YOLO + FaceLandmarker + GestureRecognizer + HSEmotion
  -> 私有SFace特征队列 -> User profile service -> 脱敏身份结果 --┐
                                                               |
默认麦克风 -> C线：VAD + SenseVoice + BGE -------------|-> Coordinator
                                                        |      |
D线（默认disabled / 可选ROS2网页触摸） ------------------┘      v
                                                   perception_snapshot.json
                                                               |
                                                               v
                                              RuleBasedDecisionEngine 0.3.0
                                                          |
                                 fired_stimuli/M/互动时长 -> User profile service
                                                               |
                                                     decision_snapshot.json
                                                               |
                                                               v
../动作集（只读） -> BVH/EMOTE/MUSIC -> MotionPlayer -> 7轴/表情/音频
                                                               |
                                      output_snapshot.json + 可选ROS2发布
                                                               |
                                  只读HTTP API -> ../仿真 网页显示
```

感知、视频、身份观察和档案结果使用单槽“只保留最新值”队列。决策到档案服务的关系事件队列容量为256，避免短时忙碌时丢掉友好度边沿事件；满队列不会阻塞决策循环，并在决策快照中累计丢弃数。

## 3. 进程组成与故障恢复

`Supervisor` 使用 Python `multiprocessing` 的 `spawn` 上下文启动以下进程：

| 进程名 | 职责 |
|---|---|
| `user-profile-service` | 用户库唯一写入者；匹配、注册、评分、原子持久化，只返回脱敏摘要 |
| `line-b-camera` | 摄像头、Face/Gesture/HSEmotion、异步YOLO、可选SFace和标注JPEG |
| `line-c-audio` | 麦克风采集、VAD、ASR、情绪、关键词和语义意图 |
| `line-d-physical` | 默认发布D线禁用状态；仿真模式校验并接收ROS2网页触摸包 |
| `perception-coordinator` | 汇总B/C/D并写感知快照 |
| `decision-service` | 独占0.3.0规则引擎、写决策快照并发送关系事件 |
| `physical-output` | 预载动作资源、生成软件输出；按安全门决定是否发布ROS2 |
| `state-api` | 提供只读状态和最新B线JPEG，可用 `--no-api` 关闭 |

B线内部还会启动独立的 `yolo_process_worker.py`。它只加载Ultralytics/PyTorch，不加载Agent业务模块；请求队列容量为1，YOLO较慢时不会阻塞摄像头主循环。

任一受监管进程异常退出后，Supervisor按 `0.5s -> 1s -> 2s ...` 指数退避重启，最大8秒。`Ctrl+C` 只由Supervisor处理，子进程忽略终端SIGINT并通过共享停止事件退出，避免在信号处理器中重复操作多进程信号量。

## 4. B线视觉识别

视觉算法位于 `src/bangboo_agent/legacy_vision.py`，运行适配器位于 `src/bangboo_agent/adapters/camera.py`。

识别内容：

1. YOLOv8n `person` 检测。
2. 以候选人脸占画面比例选择主用户，保留IoU追踪、丢失容忍和切换迟滞。
3. 人脸面积趋势推断 `approaching/leaving/stable` 和远近档位。
4. MediaPipe FaceLandmarker提取人脸关键点。
5. Agent本地HSEmotion ONNX输出 `angry/happy/sad/neutral/fear/disgust/surprise/unknown`。
6. `solvePnP` 头部yaw/pitch近似判断对视。
7. MediaPipe GestureRecognizer检测点赞、倒赞、胜利、握拳、张掌、指向和爱你手势；图像统计检测 `cover_camera`。运行链已移除Pose动态手势。
8. 可选SFace身份识别；汇总为统一VisionState并生成网页JPEG。

当前执行方式已按旧 `bombu_live_demo.py` 对齐：

- YOLO在独立CPU子进程异步运行，主循环提交当前帧并消费最近完成结果。
- ROS摄像头按严格递增帧序号消费新帧，只保留最新帧；采集、预览和状态推理默认分别为设备原速、15 Hz和10 Hz。
- `rotation_degrees=0`、`mirror_horizontal=true`：画面只做左右镜像，不上下倒置。
- 调试绘制只作用于 `cropped_display` 副本；HSEmotion、SFace和静态手势始终读取未画点的干净裁剪。
- YOLO默认8 Hz、候选人脸5 Hz、静态手势5 Hz、情绪2 Hz、身份1 Hz；主用户人脸关键点随10 Hz状态循环维护。
- 网页画面中主用户为红色粗框，其他人物为绿色细框；人脸有浅色框和中心点。
- 顶部状态栏还显示静态手势、脱敏身份以及采集/预览/推理FPS和源帧年龄；完整指标位于 `meta.performance`。
- 预览线程直接读取最新ROS帧并复用最近识别框；框超过 `overlay_ttl_seconds` 后自动隐藏，慢推理不会拖慢原始画面。
- 单帧异常只丢弃当前帧；ROS超时只重建订阅，YOLO故障只重启YOLO子进程，连续异常达到阈值才重载整条B线。

B线主要输出字段：

| 字段 | 含义 |
|---|---|
| `person_present` | YOLO是否检测到至少一人 |
| `primary_user_detected` | 是否选出主用户 |
| `primary_user_track_id` | 帧间内部编号，不是真实身份识别 |
| `face_emotion` | 平滑后的七类表情或 `unknown` |
| `eye_contact` | 基于头部朝向的近似对视结果 |
| `gesture` | `none/cover_camera`（旧 `wave/reach` 只在决策适配层保留兼容） |
| `hand_gesture` | `none/fist/open_palm/pointing_up/thumbs_down/thumbs_up/victory/love_you` |
| `hand_gesture_score` | 静态手势置信度 |
| `distance_trend` | `approaching/leaving/stable/unknown` |
| `distance_level` | `too_close/near/mid/far/unknown` |
| `confidence` | 当前主用户YOLO置信度 |
| `target_horizontal` | 人脸中心相对画面中心的归一化水平位置 |
| `recognizer` | 当前识别链标识 |
| `identity` | 仅含状态、`knownNN`、友好度、熟悉度、注册状态、修订号和会话路由键；不含embedding/照片/内部user_id |

注意事项：

- 异步YOLO框可能相对当前画面存在少量帧延迟，这是旧实时结构的正常特征。
- `cover_camera` 综合亮度、模糊度、肤色比例和连续未检测到人物；镜头只拍到墙面或天花板时可能误触发。
- MediaPipe的TFLite子模型仍使用CPU/XNNPACK；日志出现该提示不代表TensorFlow CUDA失效。

## 5. C线语音识别

C线核心算法位于 `legacy_audio.py`，输入适配与状态发布位于 `adapters/audio.py`，异步ASR封装位于 `asr.py`。

当前链路包括：

- ALSA `arecord`，默认设备 `default`，16 kHz单声道、20 ms块。
- Silero VAD与近场RMS门槛。
- 约96 ms语音起点确认、200 ms预卷、约900 ms结束静音。
- 有效语音最短0.35秒、最长10秒。
- SenseVoiceSmall本地ASR和语音情绪。
- 旧关键词变体、巨响和librosa节拍检测。
- BGE-small-zh-v1.5中文向量语义分类。
- ASR结果默认保留5秒，队列繁忙时统计丢弃语句数。

主要状态字段包括：`speech_detected`、`asr_text`、`speech_emotion`、`keyword`、`beat_detected`、`semantic_intent`、`semantic_intent_confidence`、`asr_status`、`rms`、`vad_probability`和`clipping_ratio`。

一次性事件使用单调计数器传递，避免Coordinator采样时错过单帧脉冲：

- `loud_noise`
- `keyword_just_detected`
- `command_stop_just_detected`
- `environmental_play_just_detected`

`speech_directed_to_robot` 在旧算法中仍是未完成占位语义，当前不伪造可靠的机器人指向判断。

当前 `asr_device="cpu"`、ASR线程4、VAD线程1。检测到声音但无文本通常表示尚未形成满足起止条件的完整语句，或语句短于0.35秒；应先查看 `asr_status`、`asr_error`、`asr_audio_seconds`、VAD和RMS字段。

## 6. D线状态

D线协议已保留以下结构：

- `touch_state`：触摸存在、类型、区域、持续时间、力度及力度是否可用。
- `physical_state`：移动、晃动、姿态、跌落、物理状态及六轴IMU。
- `safety_state.is_triggered`：规则决策的最高优先级安全输入。

生产配置保持 `physical_input.enabled=false`、`backend="disabled"`。不能仅把配置改为 `true`。网页联调时可用 `--physical-simulation` 临时启用 `ros2_simulation` 后端，订阅 `/bangboo/simulation/physical_input`；该覆盖不改写配置文件。仿真支持左右侧脸、头顶、左右后脑勺、肚子、左右屁股和左右手共10个触摸点，六轴IMU固定为零并带0.5秒输入超时。仅肚子额外提供0–1归一化力度；其他区域的非零力度会被拒绝。超时、非零IMU、未知区域或无效JSON都不会进入决策。接入真实外设时仍应新增独立适配器并保持上述输出契约。

## 7. Coordinator与状态时效

Coordinator只负责采集，不导入规则，也不写决策文件。默认10 Hz汇总B/C/D：

- B线TTL：1秒。
- C线TTL：1秒。
- D线TTL：2秒。
- 每条线路提供 `available`、`stale`、`age_seconds` 和 `data`。

快照使用同目录临时文件、`fsync`和 `os.replace` 原子替换；读取方不会看到只写了一半的JSON。内容没有变化时会按心跳间隔节流写盘。

## 8. 决策引擎与用户档案

`src/bangboo_agent/decision_engine.py` 是独立项目0.3.0的新版规则内核；`decision.py` 负责B/C/D快照适配、脱敏友好度注入、旧手势兼容、`audio_id`兼容和M3动作分支选择，`decision_service.py` 是唯一的决策快照写入者。

新版内核包含：

- `EUIEngine`：E/U/I连续值、事件跳变、回落和离散迟滞。
- `MResolver`：M1/M2/M3/M4线路判定。
- `SemanticTransitionGuard`：睡眠唤醒和入睡降温桥接。
- `M4IdleCycler`：保留的M4空闲循环逻辑。
- `ActionSelector`：优先级、动作时长、候选确认和立即打断。

决策输出包括：`M`、`m_reason`、`E/U/I`、三个位、`eui_reasons`、`fired_stimuli`、`action_code`、`action_name`、`audio_id`、候选动作、输入序号和 `input_stale`。触觉输入还会输出 `touch_area`、`touch_type`、`touch_force` 与 `motion_variant`。识别到的用户友好度会调制事件层刺激响应；未知、禁用或过期身份一律按中立3.0处理。

当前服务固定10 Hz调用新版引擎。Coordinator快照超过1.5秒时，决策服务向引擎提供空线路数据并标记 `input_stale=true`。

用户库默认开启。已知用户可即时匹配；未知用户只有连续成为主用户至少30秒且期间进入过M2、同时人脸质量达标时才会注册。默认不保存照片。用户库最多20人，满库按最近互动淘汰；友好度事件即时持久化，普通10 Hz互动心跳约每秒批量落盘。档案目录和文件权限分别收紧为0700/0600。

默认配置如下：

```toml
[user_library]
enabled = true
store_photos = false  # 只有取得明确同意后才建议改为true
```

```bash
# 先停止运行中的 Agent
PYTHONPATH=src python run_agent.py profiles list
PYTHONPATH=src python run_agent.py profiles remove known01
PYTHONPATH=src python run_agent.py profiles remove known01 --yes
```

## 9. 动作集契约

动作根目录默认为 `../动作集`，目录名必须匹配 `M[1-4]U[01]I[01]E[01]`：

```text
../动作集/
├── lottie-expression-mapping.json
└── MxUyIzEw/
    ├── MOTION/*.bvh
    ├── EMOTE/*.json
    └── MUSIC/*.mp3

../邦布面部表情Lottie动画/
└── 1. 常态 … 7. 晕/*.json
```

解析规则：

- `MOTION/*.bvh` 按文件名中的帧范围起点排序。
- 1段BVH视为 `once`。
- 2段BVH通常视为 `entry + loop`；`M3U0I0E0` 例外，它通过 `clip_phases` 将两段绑定为互斥的 `front/back` 变体。
- 3段及以上视为 `entry + loop... + exit`。
- 切换带退出段的动作时，先播放当前动作exit，再激活待切换动作。
- `M1U0I1E0`、`M1U0I1E1`、`M2U0I1E0`、`M2U1I1E0`、`M2U1I1E1`、`M3U1I1E0`、`M3U1I1E1`、`M4U0I0E0`、`M4U0I0E1`、`M4U0I1E0` 使用各自动作目录内的专用 Lottie。
- 动作专用 Lottie 按 BVH 文件名中的全局帧起点逐帧锁定；超过 Lottie `[ip, op)` 后保持最后一个合法帧。
- 其余每个可播放动作都必须存在于 `lottie-expression-mapping.json`；缺少专用 Lottie 或共享 profile 会使动作库校验失败，不会回退到旧 PNG。
- profile 按 BVH phase/局部帧区间选择共享源码片段：`hold` 固定片段首帧，`source_time` 按 `source_fps / bvh_fps` 采样并循环，`fit` 将过渡首尾压配到动作区间。
- `once` 与配置中的 `single` 互为别名；`clip_phases` 用于按 BVH 文件名绑定特殊阶段。
- Lottie 必须是有效、自包含的 JSON，具有 `fr/ip/op/w/h/layers` 且不引用外部图片。协议使用绝对 Lottie 帧 `[ip, op)`，播放器不得 autoplay。
- 音频使用同一动作标签 `MUSIC/` 下排序后的首个MP3。
- BVH 与音乐不跨动作标签；共享表情只能引用动作集同级的 `邦布面部表情Lottie动画` 白名单目录。
- `M4U0I0E1` 必须至少包含一个BVH，作为全部动作的全局静息参考姿态。

资源缺失处理：

- 动作标签没有BVH：7轴输出零位，`phase="unavailable"`。
- 共享 Lottie catalog、源码、片段或动作阶段无效：启动即失败并报告具体资源错误。
- 没有MP3：不输出音频；若上个动作有音频，发布 `stop`。
- `SAFETY_OVERRIDE` 和 `COMMAND_STOP`：进入软件安全零位。

当前验证库存（2026-07-27）：31个实际动作目录、55个BVH、17个共享 Lottie profile、10个动作专用 Lottie、7个共享源码。

## 10. BVH到7轴输出

BVH读取器只提取机器人所需旋转，并相对 `M4U0I0E1` 首帧静息姿态转换为7轴：

```text
pitch_link, roll_link, yaw_link,
leftear_pitch_link, leftear_roll_link,
rightear_pitch_link, rightear_roll_link
```

BVH解析阶段会裁剪到软件关节限制；实际ROS2下发前还会进行机械方向换算和硬件限制裁剪。动作切换默认使用0.35秒平滑混合。

运行时会在BVH原生帧率上检测7轴最大角速度：连续至少0.5秒不超过5°/s时进入静止段，超过8°/s时退出（迟滞避免临界抖动）。非循环动作播完后持续保持末帧，也按零速度终态处理：保持0.5秒后开始混入待机。静止段内按0.2秒 smoothstep 边界渐变，最终姿态最多为 `原动作 × 0.5 + M4U0I0E1待机循环 × 0.5`。待机循环使用连续全局相位并对循环接缝交叉淡化；`M4U0I0E1` 自身、缺失动作、`SAFETY_OVERRIDE` 和 `COMMAND_STOP` 不混合。该逻辑只存在于Agent输出路径，不改写任何BVH。

M1在20秒互动窗口内保持M1，不因单次动作结束而提前切换到M4。带`loop`段的M1会持续重复自身循环段；只有一次性BVH的M1播放结束后保持末帧，并按上一段规则混入最多50%的`M4U0I0E1`待机循环。M2/M3持续期间会刷新窗口；达到20秒后立即进入M4，持续存在的同一M1信号不会立刻重新触发。发生M2/M3、人物离开后重新出现，或锁定后出现一次新的目光对视上升沿（`eye_contact: false → true`）时解除锁定并重新计时；锁定前已经持续为True的对视不会立即解锁。没有BVH的M1没有可保持的末帧或循环段，输出快照会明确标记为`unavailable`。

### 实际ROS2发布格式

所有话题类型均为 `std_msgs/msg/String`。

| 输出 | 默认topic | `String.data` | 频率/触发 |
|---|---|---|---|
| 身体3电机 | `/body_control/target` | `yaw roll pitch`，弧度 | 100 Hz |
| 双耳4电机 | `/ear_servo/target` | `left_roll left_pitch right_roll right_pitch duration`，角度 | 10 Hz |
| 表情屏 | `/esp32/display_command` | `image <PNG绝对路径>`、`lottie <JSON绝对路径> <帧号>` 或 `clear` | 变化时，最高30 Hz |
| 扬声器 | `/esp32/speaker_command` | `play <MP3绝对路径>` 或 `stop` | 动作变化或退出时 |

PNG命令仅保留协议兼容；当前27个可播放动作均输出 Lottie。Lottie命令每当解析出的源码帧变化时发送，接收端应加载JSON并将动画直接定位到给定绝对帧；路径可能包含中文，帧号是最后一个空格后的十进制整数。

共享普通 Lottie 是25 FPS，现有BVH均为约23.9998 FPS。`source_time` 通过动作帧时间计算源码帧，`fit` 通过动作区间计算过渡帧；两者始终由 BVH 主动 seek，并不让25 FPS时钟自行播放。真实ESP32或其主机桥接节点需另行适配该命令，本轮未修改ESP32工程。

动作专用 Lottie 均为25 FPS，现有BVH约为24 FPS；运行时不按两个时钟换算，而是使用动作全局帧号直接 seek。单段 BVH 的全局起点为0；分段 BVH 从文件名中的范围起点继续，例如 `M3U1I1E0` 从0、108、168帧继续，`M3U1I1E1` 从0、122、182帧继续，`M4U0I0E0` 从0、22、208帧继续，`M4U0I1E0` 从0、110、287帧继续。这样既避免循环段跳回表情第0帧，也保证睡眠唤醒直接从半梦半醒渐出表情第287帧开始。超过 Lottie 最后一个合法帧时保持末帧。`output_snapshot.json` 的 `display` 会记录 `motion_frame`、`motion_start_frame`、`action_frame`、源码帧率、实际驱动帧率和末帧策略。

身体方向换算：

```text
body.yaw   = -yaw_link
body.roll  = -roll_link
body.pitch = -pitch_link
```

耳朵方向换算：

```text
left_roll  =  0.09 + degrees(leftear_roll_link)
left_pitch = -3.31 - degrees(leftear_pitch_link)
right_roll =  4.74 + degrees(rightear_roll_link)
right_pitch= -5.80 + degrees(rightear_pitch_link)
```

硬件输出限制：

| 轴 | 最小 | 最大 |
|---|---:|---:|
| body yaw | -0.70 rad | 0.70 rad |
| body roll | -0.54 rad | 0.54 rad |
| body pitch | -0.40 rad | 0.50 rad |
| left roll | -13.23° | 25.09° |
| left pitch | -45.00° | 29.02° |
| right roll | -20.26° | 11.22° |
| right pitch | -44.91° | 29.22° |

四轴动画值均作为相对实测中立位的增量，再裁剪到HLS3606的5°有效安全范围。实机方向为：左roll增加向外、左pitch增加向前、右roll增加向内、右pitch增加向前。ROS字段顺序固定为 `left_roll left_pitch right_roll right_pitch duration`。

如果决策快照超过2秒，输出服务把请求动作切换为 `COMMAND_STOP`。注意：终止Agent时只保证发送扬声器 `stop` 并关闭ROS上下文，不应把软件退出当作物理急停；真实系统仍必须有独立急停和下游超时归零机制。

## 11. 硬件安全门

默认：

```bash
./start.sh
```

- 运行完整B/C/D、决策、动作解析和软件输出。
- 写入全部runtime快照。
- 提供HTTP API和视觉JPEG。
- **不创建ROS2发布器，不向7电机、表情屏或扬声器发布。**

真实发布：

```bash
./start.sh --enable-hardware
```

该参数只把 `output.enabled` 在本次运行中覆盖为 `true`，不会修改配置文件。启用前必须检查：

- 机器人周围机械空间和零位。
- 身体3电机及双耳4电机方向。
- CAN/串口接收节点和topic名称。
- 耳朵机械限位，尤其是右耳roll正方向。
- ESP32表情、扬声器节点。
- 独立急停和接收端命令超时保护。

网页仿真也订阅相同四个ROS2话题。若实体接收节点同时运行，两者都会收到命令。

## 12. 本地模型、CUDA和媒体环境

本次0.3.0视觉运行模型均在当前目录，运行时不会自动下载：

- `models/legacy_vision/yolov8n.pt`
- `models/legacy_vision/face_landmarker.task`
- `models/legacy_vision/gesture_recognizer.task`
- `models/legacy_vision/enet_b2_7.onnx`
- `models/deepface/.deepface/weights/face_recognition_sface_2021dec.onnx`
- `models/deepface/.deepface/weights/centerface.onnx`
- `models/SenseVoiceSmall/model.pt`
- `models/bge-small-zh-v1.5/model.safetensors`

环境说明：

- Python环境：`.venv`，Python 3.12；`.venv-lite-backup` 是之前的轻量备份。
- ffmpeg 6.1.1：项目内部署在 `.local/ffmpeg`，由 `start.sh` 加入PATH和动态库路径。
- CUDA/cuDNN：运行库位于 `.venv/lib/python3.12/site-packages/nvidia`。
- XLA `libdevice`：位于 `.local/cuda/nvvm/libdevice/libdevice.10.bc`。
- Matplotlib Axes3D：虚拟环境通过本地 `mpl_toolkits` 优先级修复系统包冲突。
- TensorFlow/DeepFace可使用RTX 3070 Ti和cuDNN。
- YOLO使用旧版独立CPU worker；SenseVoice当前也配置为CPU。
- MediaPipe TFLite使用CPU/XNNPACK。
- PyTorch仍是CPU构建，以保持旧识别环境兼容性。

直接在普通终端执行 `ffmpeg` 可能找不到命令，因为它是Agent局部部署；通过 `./start.sh` 启动时会自动可用。

## 13. 配置文件

唯一主要配置入口是 `config/agent.toml`。相对路径以Agent根目录解析。

| 配置段 | 当前作用 |
|---|---|
| `[paths]` | 动作库只读路径、runtime写入目录和私有用户库目录 |
| `[camera]` | 启用、设备、镜像/旋转、模型、JPEG质量和重连退避 |
| `[audio_input]` | ALSA设备、采样、VAD/ASR、模型、线程和语句时长 |
| `[user_library]` | 身份功能开关、是否存照片、容量、匹配/注册门槛、SFace节流和结果TTL |
| `[physical_input]` | D线生产默认、仿真topic、发布频率和0.5秒输入超时 |
| `[coordinator]` | 汇总频率、B/C/D TTL与快照心跳 |
| `[decision]` | 决策调用频率和输入TTL；其余字段为保留项 |
| `[output]` | 硬件门、播放/发布频率、静止段待机混合、滤波、限制前过渡和topic |
| `[api]` | 只读HTTP监听地址和端口 |
| `[supervisor]` | 子进程重启退避和关停超时 |

摄像头选择示例：

```toml
[camera]
device = "auto"                  # 自动枚举 /dev/video*
# device = 0                     # 固定设备号
# device = "/dev/v4l/by-id/..." # 推荐的稳定设备路径
rotation_degrees = 0
mirror_horizontal = true
```

麦克风选择示例：

```bash
arecord -l
arecord -L
```

然后设置：

```toml
[audio_input]
device = "default"  # 或 plughw:CARD=...,DEV=...
```

## 14. 启动、检查与调试

### 首次准备

```bash
cd Agent
uv sync --extra test
git lfs pull  # 仓库中的SenseVoice/BGE等大模型若仍是约130字节指针，必须先拉取
```

`uv.lock` 已锁定 Python 3.12 依赖和 `onnxruntime==1.27.0`。本次新增的YOLO、GestureRecognizer、HSEmotion、SFace和CenterFace模型均已放入 `models/`；运行适配器发现模型缺失时会明确报错并重连，不会在运行过程中静默下载到用户主目录。

### 标准软件运行

```bash
cd Agent
./start.sh
```

### 实际ROS2发布

```bash
./start.sh --enable-hardware
```

### 网页抚摸联调

```bash
ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation
```

仿真进程需使用相同的 `ROS_DOMAIN_ID`。独立Domain可避免实体硬件订阅到测试动作。

### 关闭部分输入/接口

```bash
./start.sh --no-camera
./start.sh --no-audio
./start.sh --no-api
./start.sh --no-camera --no-audio
```

### 动作与资源检查

```bash
./test.sh
PYTHONPATH=src python run_agent.py check
PYTHONPATH=src python run_agent.py check --json
PYTHONPATH=src python run_agent.py assets
PYTHONPATH=src python run_agent.py assets --deep
```

`check` 会解析全部BVH、验证7轴矩阵、数值有限性、关节范围、专用 Lottie、catalog完整覆盖、共享源码路径、片段边界及phase规则，不会修改动作集。`check --json` 的 `lottie_timing` 会列出每个动作使用的源码、源码帧率、末帧策略或 `hold/source_time/fit` 模式；`lottie_catalog` 汇总17个 profile 和7个共享源码。25/约24 FPS不相等属于显式诊断，实际显示仍由BVH帧权威驱动。

### ROS2检查

先在已加载ROS Jazzy的终端执行：

```bash
ros2 topic list
ros2 topic info /body_control/target
ros2 topic echo /body_control/target
ros2 topic echo /ear_servo/target
ros2 topic echo /esp32/display_command
ros2 topic echo /esp32/speaker_command
ros2 topic echo /bangboo/simulation/physical_input
```

未使用 `--enable-hardware` 时看不到Agent发布器属于正常行为。

## 15. 运行快照与HTTP API

运行状态只写入 `runtime/`：

| 文件 | 唯一写入者 | 内容 |
|---|---|---|
| `perception_snapshot.json` | Coordinator | B/C/D数据、可用性、新鲜度和序号 |
| `decision_snapshot.json` | Decision service | M、E/U/I、动作、事件和输入时效 |
| `output_snapshot.json` | Output service | 软件/硬件模式、BVH阶段、7轴目标、结构化 `display` 表情状态和音频；PNG继续提供兼容字段 `expression_path` |

只读HTTP服务默认监听 `127.0.0.1:8878`：

| 方法与路径 | 内容 |
|---|---|
| `GET /healthz` | output快照是否存在且小于2秒 |
| `GET /api/v1/perception` | 感知快照 |
| `GET /api/v1/decision` | 决策快照 |
| `GET /api/v1/output` | 输出快照 |
| `GET /api/v1/actions` | 32个动作标签的只读资源摘要 |
| `GET /api/v1/vision-frame` | 最新B线 `image/jpeg` |

示例：

```bash
curl -s http://127.0.0.1:8878/healthz
curl -s http://127.0.0.1:8878/api/v1/perception | python3 -m json.tool
curl -s http://127.0.0.1:8878/api/v1/decision | python3 -m json.tool
curl -s http://127.0.0.1:8878/api/v1/output | python3 -m json.tool
```

Agent API没有POST控制接口，不能通过它选择动作、写入决策或绕过硬件安全门。D线联调输入只经由显式启用的ROS2仿真后端。

## 16. 与网页仿真联调

终端一：

```bash
cd /home/zero/桌面/bangboo_sitting_sp/Agent
ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation
```

终端二：

```bash
cd /home/zero/桌面/bangboo_sitting_sp/仿真
ROS_DOMAIN_ID=77 ./start.sh
```

仿真默认读取Agent的 `127.0.0.1:8878` API，订阅四个ROS2输出topic，并向 `/bangboo/simulation/physical_input` 发布D线触摸心跳。B线视频只在B面板显示；DECISION面板展示判定证据但不重复视频。“结束仿真”会先释放触摸再停止仿真服务，不会停止Agent。

如果只需要检查感知/决策JSON和B线画面，不需要ROS2模型动作，可使用普通 `./start.sh` 启动Agent；此时仿真能看到API数据，但收不到四个ROS2输出topic。

## 17. 可替换接口

视觉、决策和外设由其他负责人替换时，应保持以下最小契约。

### 替换B线

入口为 `adapters/camera.py` 的 `camera_worker(config, output_queue, video_queue, identity_queue, profile_result_queue, stop_event)`：

- `output_queue` 提供带 `meta.line="B"`、`status`、`captured_at`、`monotonic_at` 的VisionState。
- 至少保留决策依赖字段：`person_present`、`primary_user_detected`、`face_emotion`、`eye_contact`、`gesture`、`hand_gesture`、`distance_trend`、`distance_level`和脱敏`identity`。
- `video_queue` 提供 `(captured_at, jpeg_bytes)`。
- 不要在新后端内写决策文件或直接发布动作。

### 替换决策器

推荐保留 `decision_service.py` 的调度与唯一写入者，只替换 `decision.py` 中的后端：

- 输入：Coordinator完整快照和单调时间。
- 输出至少保留 `action_code`、`monotonic_at`；否则实体输出无法工作。
- 为兼容网页，应继续提供 `M`、`E/U/I`、位、名称、事件和输入序号。

Output service实际硬依赖 `action_code` 和 `monotonic_at`，不会导入决策算法。

### 接入D线

实现新的physical adapter，输出现有 `touch_state/physical_state/safety_state/meta` 契约；验证真实数据后再修改 `[physical_input]`。保留 `disabled` 生产默认和未知后端拒绝保护，不要将 `ros2_simulation` 当作真实IMU或安全信号来源。

## 18. 常见日志与故障排查

### TensorFlow/MediaPipe启动日志很多

以下通常是信息或模型能力提示，不是启动失败：

- `oneDNN custom operations are on`
- `Created TensorFlow Lite XNNPACK delegate for CPU`
- `Feedback manager requires a model with a single signature`
- `NORM_RECT without IMAGE_DIMENSIONS`
- `trust_remote_code: False`

成功使用GPU的关键行是：

```text
Created device ... NVIDIA GeForce RTX 3070 Ti Laptop GPU
Loaded cuDNN version 90501
```

### B线画面卡顿或框稍滞后

YOLO按旧结构异步运行且使用CPU，框可能落后少量帧。确认没有其他进程占用摄像头；多浏览器页面不会重复识别，网页仿真共享同一MJPEG缓存。

### B线显示 `cover_camera`

先确保人物进入镜头。墙面、天花板、低纹理或接近肤色的大面积背景可能同时命中旧遮挡规则。

### C线 `degraded`

常见原因是麦克风读取失败、输入削波比例超过 `clipping_ratio_limit` 或设备重连。检查：

```bash
arecord -l
arecord -D default -f S16_LE -r 16000 -c 1 -d 3 /tmp/mic-test.wav
```

### 检测到语音但没有文本

查看 `asr_status/asr_error/asr_audio_seconds`。讲话时间应超过0.35秒，并在结束后留出静音让分段器封口。首次加载SenseVoice需要数秒。

### `Address already in use`

默认8878已被旧Agent占用。查找并停止旧实例，或修改 `[api].port`；网页仿真也要同步指定新的 `--agent-api`。

### `/opt/ros/jazzy/setup.bash: AMENT_TRACE_SETUP_FILES: 未绑定的变量`

当前 `start.sh` 在启用 `set -u` 前加载ROS环境，正常情况下不会再出现。不要把 `set -u` 移到 `source /opt/ros/jazzy/setup.bash` 前面。

### Ctrl+C后ROS publisher context invalid

当前ROS节点关闭由Supervisor统一控制，rclpy禁用子进程信号处理器。若再次出现，检查是否绕过 `start.sh` 单独运行了 `output_service.py`，或是否有重复的旧Agent进程。

### 普通终端提示找不到ffmpeg

ffmpeg是项目局部部署，只由 `start.sh` 注入PATH。Agent运行时可用；若要手动调用：

```bash
./.local/ffmpeg/usr/bin/ffmpeg -version
```

## 19. 关键源码索引

| 文件 | 职责 |
|---|---|
| `run_agent.py` / `cli.py` | 命令入口、运行覆盖和资源检查 |
| `supervisor.py` | 多进程启动、重启和安全关停 |
| `adapters/camera.py` | B线运行适配、网页JPEG和异步YOLO客户端 |
| `adapters/yolo_process_worker.py` | 独立YOLO CPU推理进程 |
| `legacy_vision.py` | B线视觉算法、HSEmotion和SFace特征提取 |
| `adapters/audio.py` / `asr.py` | C线采集、状态和异步ASR |
| `legacy_audio.py` | 旧C线算法与语义锚点 |
| `adapters/physical.py` | D线禁用默认、ROS2仿真包校验、超时和未来真实外设接口 |
| `coordinator.py` | B/C/D汇总和TTL |
| `decision_engine.py` | 0.3.0规则决策内核 |
| `decision.py` / `decision_service.py` | 快照适配、友好度注入、关系事件和唯一决策写入 |
| `user_library.py` / `profile_service.py` | 私有用户库、注册/匹配/评分与唯一写入进程 |
| `motion.py` | 动作库扫描、BVH转换、阶段播放和表情映射 |
| `output_service.py` | 7轴换算、滤波、ROS2/表情/音频输出 |
| `api.py` | 只读HTTP状态和视觉帧 |
| `state_io.py` | 原子JSON与变化感知写入 |
| `config/agent.toml` | 当前运行配置 |
| `tests/test_agent.py` | 资源、决策、安全、输出和接口回归测试 |

## 20. 修改纪律

- 不在 `../动作集` 中写入任何运行文件。
- 不从旧工程路径导入、软链接或运行识别代码。
- 新模型必须复制到当前 `models/`，不能依赖运行时自动下载；大文件使用Git LFS。
- embedding、原始人脸照片和内部user_id不得进入Coordinator、决策快照或HTTP API。
- Coordinator保持只采集、不决策。
- 决策快照只能由Decision service写入。
- 输出服务只消费决策结果和动作集，不反向影响感知/决策。
- 修改B/C/D、决策或输出契约后，应先运行 `./test.sh` 和 `run_agent.py check`。
- 启用真实硬件前，先在软件模式和网页仿真中验证动作、表情、音频及限位。
