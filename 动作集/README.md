# 邦布坐姿动作集说明

本文档说明本目录的资产结构、当前状态与测试仿真，供动作、音频和屏幕表情审阅使用。

> 状态快照：2026-08-03。表格按当前实际文件生成；后续增删资产时应同步更新本文档。

## 1. 标签与目录结构

动作标签采用 `M*U*I*E*` 格式：`M` 当前取值为 1–4，`U`、`I`、`E` 取值为 0 或 1，共预建 32 种组合。各字母的业务语义以项目的动作分类定义为准；本文档只描述文件组织和当前可用状态。

每个标签目录固定包含三类子目录：

```text
动作集/
├── README.md
├── lottie-expression-mapping.json
├── MxUyIzEw/
│   ├── MOTION/
│   │   └── *.bvh
│   ├── MUSIC/
│   │   └── *.mp3
│   └── EMOTE/
│       ├── 唯一一个顶层 Lottie *.json（动作专用）
│       └── expression_mapping.json + source_frames/*.png（旧资产，仅兼容）
├── ../邦布面部表情Lottie动画/
│   └── 1. 常态 … 7. 晕/*.json
└── 网页仿真/
    ├── public/model/
    ├── src/
    ├── lib/
    └── scripts/
```

- `MOTION`：机器人骨骼动作，使用 BVH。一个标签可能只有单段动作，也可能按渐入、循环、渐出拆成多个 BVH。
- `MUSIC`：与标签关联的 MP3 音频。文件名为音频编号，不代表动作标签。
  - 当前27段音频统一为44.1 kHz、双声道、192 kbps MP3。
  - 2026-08-03 使用 FFmpeg 双遍 `loudnorm` 统一到目标综合响度 `-16 LUFS`、真峰值上限 `-1.5 dBTP`、`LRA 7 LU`；MP3解码复测容差为±0.35 LU。
  - 同内容音频保持字节一致；替换音频时必须保留动作目录和文件名，避免破坏动作与起声帧绑定。
- `EMOTE`：可随动作下发的动态屏幕表情。
  - 10个可播放动作使用目录内的专用 Lottie JSON：`M1U0I1E0`、`M1U0I1E1`、`M2U0I1E0`、`M2U1I1E0`、`M2U1I1E1`、`M3U1I1E0`、`M3U1I1E1`、`M4U0I0E0`、`M4U0I0E1`、`M4U0I1E0`。
  - 其余22个可播放动作由根目录 `lottie-expression-mapping.json` 配置；规则按 BVH phase 和局部帧区间，从七类共享 Lottie 源码中选择片段。
  - `expression_mapping.json` 与 `source_frames/*.png` 仅作为旧资产保留；当前运行时不会再读取这些 PNG。
  - Lottie 表情以 `fr`、`ip`、`op`、`w`、`h` 和非空 `layers` 作为基本结构校验，直接由网页 Canvas 渲染，不预转换为 PNG。
  - BVH phase和局部帧区间负责选择片段；`hold` 固定首帧，`source_time` 按Lottie原生帧率循环，`fit` 按原生帧率播放一次并保持末帧。Agent主动执行 `goToAndStop`，不启用浏览器autoplay。

空目录是为了保持 32 种标签的统一结构，不表示文件读取失败。审阅时应以目录中的实际文件为准。

`网页仿真` 是动作集内部的测试工具目录，不属于动作标签，也不计入 32 种标签统计。

## 2. 当前资产汇总

| 项目 | 当前数量 |
|---|---:|
| 动作标签 | 32 |
| 含 MOTION 的标签 | 32 |
| BVH 文件 | 62 |
| 含 MUSIC 的标签 / MP3 文件 | 27 / 27 |
| 网页仿真可播放音频的标签 | 27 |
| 含 EMOTE 的标签 | 32 |
| 当前运行时 Lottie 配置 | 22 套共享片段配置 + 10 套动作专用配置 |
| 当前运行时共享 Lottie 源 | 7 个 JSON（纯矢量源码） |
| 兼容保留的旧 PNG 资产 | 16 个映射 / 539 张 PNG（运行时不引用） |
| MOTION、MUSIC、EMOTE 均为空的标签 | 0 |

## 3. 各标签当前状态

`—` 表示对应目录当前没有文件。“三类齐备”仅表示三类文件均存在，不代表已经完成最终内容验收。

| 标签 | MOTION | MUSIC | EMOTE | 当前组成 |
|---|---:|---:|---:|---|
| `M1U0I0E0` | 1 BVH | — | 1 共享 profile | MOTION + EMOTE |
| `M1U0I0E1` | 1 BVH | 1 MP3 | 1 共享 profile | 三类齐备 |
| `M1U0I1E0` | 1 BVH | 1 MP3 | 1 Lottie（141 帧） | 三类齐备 |
| `M1U0I1E1` | 1 BVH | 1 MP3 | 1 Lottie（120 帧） | 三类齐备 |
| `M1U1I0E0` | 1 BVH | 1 MP3 | 1 共享 profile | 三类齐备 |
| `M1U1I0E1` | 3 BVH | 1 MP3 | 1 共享 profile | 三类齐备 |
| `M1U1I1E0` | 1 BVH | 1 MP3 | 1 共享 profile | 三类齐备 |
| `M1U1I1E1` | 1 BVH | — | 1 共享 profile | MOTION + EMOTE（静音） |
| `M2U0I0E0` | 1 BVH | — | 1 映射 + 16 PNG | MOTION + EMOTE |
| `M2U0I0E1` | 1 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M2U0I1E0` | 1 BVH | 1 MP3 | 1 Lottie（195 帧） | 三类齐备 |
| `M2U0I1E1` | 3 BVH | 1 MP3 | 1 映射 + 19 PNG | 三类齐备 |
| `M2U1I0E0` | 1 BVH | — | 1 映射 + 23 PNG | MOTION + EMOTE |
| `M2U1I0E1` | 3 BVH | 1 MP3 | 1 映射 + 32 PNG | 三类齐备 |
| `M2U1I1E0` | 3 BVH | — | 1 Lottie（203 帧） | MOTION + EMOTE |
| `M2U1I1E1` | 1 BVH | 1 MP3 | 1 Lottie（137 帧） | 三类齐备 |
| `M3U0I0E0` | 2 BVH | 1 MP3 | 1 映射 + 32 PNG | 三类齐备 |
| `M3U0I0E1` | 1 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M3U0I1E0` | 2 BVH | 1 MP3 | 1 映射 + 24 PNG | 三类齐备 |
| `M3U0I1E1` | 3 BVH | 1 MP3 | 1 映射 + 26 PNG | 三类齐备 |
| `M3U1I0E0` | 3 BVH | 1 MP3 | 1 映射 + 17 PNG | 三类齐备 |
| `M3U1I0E1` | 1 BVH | 1 MP3 | 1 映射 + 18 PNG | 三类齐备 |
| `M3U1I1E0` | 3 BVH | 1 MP3 | 1 Lottie（193 帧） | 三类齐备 |
| `M3U1I1E1` | 3 BVH | 1 MP3 | 1 Lottie（271 帧） | 三类齐备 |
| `M4U0I0E0` | 3 BVH | 1 MP3 | 1 Lottie（240 帧） | 三类齐备 |
| `M4U0I0E1` | 3 BVH | 1 MP3 | 1 Lottie（122 帧） | 三类齐备 |
| `M4U0I1E0` | 3 BVH | 1 MP3 | 1 Lottie（354 帧） | 三类齐备 |
| `M4U0I1E1` | 3 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M4U1I0E0` | 3 BVH | 1 MP3 | 1 映射 + 23 PNG | 三类齐备 |
| `M4U1I0E1` | 1 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M4U1I1E0` | 1 BVH | 1 MP3 | 1 映射 + 30 PNG | 三类齐备 |
| `M4U1I1E1` | 3 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |

## 4. EMOTE 审阅说明

当前32个可播放动作全部由 Lottie 源码驱动：10个动作使用自身专用源码，其余22个动作使用 `lottie-expression-mapping.json`。共享配置会在动作内部按语义切换常态、认真、委屈、犯困/睡觉、开心或激动片段；“晕”的叉叉眼源已经登记，但没有机械套给紧张、害羞动作。

所有共享普通 JSON 都是 25 FPS。BVH负责phase和规则边界，Agent进入片段后按阶段实际经过时间采样25 FPS源帧，不再跟随耳朵轨迹的安全降速。浏览器播放器仍禁用自动播放。`委屈眨眼2次.json` 只使用0–85的安全范围，且第24帧的眼睛图层切换已修正，不再只剩黑底。

## 5. 审阅与维护建议

1. 新增或替换 BVH 后，先核对帧数、帧率、分段含义和动作码，再复用已有 EMOTE。
2. 共享表情源或片段边界变更后，必须验证 `lottie-expression-mapping.json` 中的每个 `source`、`clip` 和帧范围。
3. `fit` 区间用于一次性过渡，`source_time` 用于稳定循环，`hold` 用于固定姿态；不要循环包含“进入—退出”的完整过渡动画。
4. 动作专用 Lottie 不得再被共享片段 profile 覆盖。
5. 修改任何资产后，应重新运行 Agent、动作审阅器和实际输出网页仿真的验证。

## 6. 网页测试仿真

`网页仿真` 专门用于验证新加入或替换的动作包与表情包。它运行时只读扫描本目录下符合 `M*U*I*E*` 格式、且包含 `MOTION/*.bvh` 的标签，不会向动作标签写入缓存、配置或其他仿真文件。

当前功能包括：

- 选择动作标签，播放完整多段动作或指定 BVH 片段；
- 播放、暂停、重新开始、进度拖动、循环和倍速；
- 将 BVH 转换到本地 URDF 模型的 7 个关节，并检查关节限位；
- 共享 Lottie 表情按 phase、BVH 局部帧和片段播放模式同步模型面屏；动作专用 Lottie 按 BVH 文件名中的全局帧起点 seek；
- 自动读取动作目录中的 `MUSIC/*.mp3`，通过电脑系统默认音频设备与动作同步播放；
- 新动作或表情加入后，无需改动网页清单，重启仿真即可重新扫描；
- 不接入决策系统、传感器、摄像头、视觉识别或目标输入输出。

`M3U0I0E0` 的两个BVH不是渐入/循环分段，而是由 `lottie-expression-mapping.json` 的 `clip_phases` 分别标记为 `front` 和 `back` 的互斥变体。网页可以通过“指定BVH片段”分别审阅；Agent则根据触摸位置选择其中一段。

10个可播放动作专用 Lottie 在每个phase的全局帧起点启动独立25 FPS时钟。分段起点仍来自BVH文件名，例如睡觉为0、22、208，半梦半醒为0、110、287；睡觉唤醒仍从半梦半醒第287帧开始。循环phase在自己的表情范围内循环，非循环phase到末帧后保持，不受BVH安全降速影响。

### 声音起始规定

`网页仿真/audio-timing.json` 保存《坐姿布动画交付文档》声音栏中已明确填写的规定及后续运行时调整。网页播放器和 Agent 输出层都会在规定帧之前保持静音，到达该帧时从 MP3 开头播放。`trigger_action` 表示音频由一个动作拥有、但在切换到另一个动作的指定帧时触发。未填写声音栏但已有 MP3 的动作暂从第 0 帧播放，等文档补全后只需更新此配置。

| 动作 | 文档规定 | 当前音频状态 |
|---|---:|---|
| `M1U0I0E1` | 未填写 | `01.mp3` 已接入，暂从第 0 帧播放 |
| `M1U0I1E0` | 第 63 帧起声 | `05.mp3` 已接入 |
| `M1U0I1E1` | 第 23 帧起声 | `01.mp3` 已接入 |
| `M1U1I0E0` | 未填写 | `11.mp3` 已接入，暂从第 0 帧播放 |
| `M1U1I0E1` | 未填写 | `12.mp3` 已接入，暂从第 0 帧播放 |
| `M1U1I1E0` | 未填写 | `09.mp3` 已接入，暂从第 0 帧播放 |
| `M1U1I1E1` | 无音频 | 静音 |
| `M2U0I0E0` | 无音频 | 静音 |
| `M2U0I0E1` | 第 87 帧起声 | `12.mp3` 已接入 |
| `M2U0I1E0` | 第 69 帧起声 | `01.mp3` 已接入 |
| `M2U0I1E1` | 第 20 帧起声 | `02.mp3` 已接入 |
| `M2U1I0E0` | 无音频 | 静音 |
| `M2U1I0E1` | 第 51 帧起声 | `15.mp3` 已接入 |
| `M2U1I1E0` | 无音频 | 静音 |
| `M2U1I1E1` | 第 88 帧起声 | `09.mp3` 已接入 |
| `M3U1I1E1` | 未填写 | `09.mp3` 已接入，暂从第 0 帧播放 |
| `M4U0I0E0` | 唤醒进入 `M4U0I1E0` 第 287 帧起声 | `14.mp3` 已接入，仅在睡觉唤醒的半梦半醒渐出首帧播放 |
| `M4U0I1E0` | 第 287 帧起声 | `18.mp3` 已接入；普通半梦半醒渐出使用，睡觉唤醒时由 `14.mp3` 替代 |

### BVH 到关节的方向约定

网页仿真与 Agent 都以 `M4U0I0E1` 的第一段 BVH 首帧作为全局静息参考，将动作转换为以下 7 个 URDF 关节：

```text
pitch_link, roll_link, yaw_link,
leftear_pitch_link, leftear_roll_link,
rightear_pitch_link, rightear_roll_link
```

耳朵骨骼与方向必须遵循下列约定：

- `Bone.002` 对应左耳，`Bone.003` 对应右耳。
- 左右耳 ROLL 都取 BVH 骨骼局部 X 旋转的反方向：`ear_roll = -bvh_roll`。
- Agent 将两个耳朵 ROLL 关节以同号角度发布到 `/ear_servo/target`，实际输出仿真也以同号还原。不应在这两处再添加 ROLL 取反。

该约定使网页仿真、Agent 输出和实际输出仿真与效果视频中的双耳 ROLL 旋转方向一致。

首次安装依赖并启动：

```bash
cd /home/zero/桌面/bangboo_sitting_sp/动作集/网页仿真
npm install
npm run dev
```

默认访问地址为 <http://127.0.0.1:5173>。

每次加入或替换动作包、表情包后，运行：

```bash
npm run verify
npm run build
```

`verify` 会检查所有 BVH 的帧数据、7个关节输出、双耳 ROLL 方向、URDF限位、10个动作专用 Lottie 的全局帧和末帧边界、共享 Lottie 源/片段/动作阶段引用、MP3音频文件及声音起始帧。响度、真峰值和编码格式需使用 FFmpeg/ffprobe 复测；`verify` 不替代音频响度验收。没有可播放 BVH 的标签不会强行驱动表情；没有 MUSIC 的动作保持静音。
