# 邦布坐姿动作集说明

本文档说明本目录的资产结构、当前状态与测试仿真，供动作、音频和屏幕表情审阅使用。

> 状态快照：2026-07-21。表格按当前实际文件生成；后续增删资产时应同步更新本文档。

## 1. 标签与目录结构

动作标签采用 `M*U*I*E*` 格式：`M` 当前取值为 1–4，`U`、`I`、`E` 取值为 0 或 1，共预建 32 种组合。各字母的业务语义以项目的动作分类定义为准；本文档只描述文件组织和当前可用状态。

每个标签目录固定包含三类子目录：

```text
动作集/
├── README.md
├── MxUyIzEw/
│   ├── MOTION/
│   │   └── *.bvh
│   ├── MUSIC/
│   │   └── *.mp3
│   └── EMOTE/
│       ├── expression_mapping.json
│       └── source_frames/
│           └── *.png
└── 网页仿真/
    ├── public/model/
    ├── src/
    ├── lib/
    └── scripts/
```

- `MOTION`：机器人骨骼动作，使用 BVH。一个标签可能只有单段动作，也可能按渐入、循环、渐出拆成多个 BVH。
- `MUSIC`：与标签关联的 MP3 音频。文件名为音频编号，不代表动作标签。
- `EMOTE`：可随动作下发的动态屏幕表情。
  - `expression_mapping.json` 记录动作码、播放帧率、BVH phase/局部帧区间、表情序列及 PNG 引用。
  - 同一标签含多个独立动作时，可用 `clip_phases` 按 BVH 文件名绑定各自的表情时间线。
  - `source_frames/*.png` 是映射实际引用的表情原帧。
  - 只有映射存在、动作码正确且所有引用 PNG 完整时，才视为一套可用表情数据。

空目录是为了保持 32 种标签的统一结构，不表示文件读取失败。审阅时应以目录中的实际文件为准。

`网页仿真` 是动作集内部的测试工具目录，不属于动作标签，也不计入 32 种标签统计。

## 2. 当前资产汇总

| 项目 | 当前数量 |
|---|---:|
| 动作标签 | 32 |
| 含 MOTION 的标签 | 24 |
| BVH 文件 | 48 |
| 含 MUSIC 的标签 / MP3 文件 | 21 / 21 |
| 含 EMOTE 的标签 | 24 |
| 表情映射 JSON | 24 |
| 表情 PNG | 535 |
| MOTION、MUSIC、EMOTE 均为空的标签 | 3 |

## 3. 各标签当前状态

`—` 表示对应目录当前没有文件。“三类齐备”仅表示三类文件均存在，不代表已经完成最终内容验收。

| 标签 | MOTION | MUSIC | EMOTE | 当前组成 |
|---|---:|---:|---:|---|
| `M1U0I0E0` | — | — | — | 空 |
| `M1U0I0E1` | — | 1 MP3 | — | 仅 MUSIC |
| `M1U0I1E0` | 1 BVH | 1 MP3 | 1 映射 + 24 PNG | 三类齐备 |
| `M1U0I1E1` | 1 BVH | 1 MP3 | 1 映射 + 20 PNG | 三类齐备 |
| `M1U1I0E0` | — | 1 MP3 | — | 仅 MUSIC |
| `M1U1I0E1` | — | 1 MP3 | — | 仅 MUSIC |
| `M1U1I1E0` | — | 1 MP3 | — | 仅 MUSIC |
| `M1U1I1E1` | — | — | — | 空 |
| `M2U0I0E0` | 1 BVH | — | 1 映射 + 16 PNG | MOTION + EMOTE |
| `M2U0I0E1` | 1 BVH | — | 1 映射 + 16 PNG | MOTION + EMOTE |
| `M2U0I1E0` | 1 BVH | — | 1 映射 + 32 PNG | MOTION + EMOTE |
| `M2U0I1E1` | 3 BVH | — | 1 映射 + 19 PNG | MOTION + EMOTE |
| `M2U1I0E0` | 1 BVH | — | 1 映射 + 23 PNG | MOTION + EMOTE |
| `M2U1I0E1` | 3 BVH | — | 1 映射 + 32 PNG | MOTION + EMOTE |
| `M2U1I1E0` | 3 BVH | — | 1 映射 + 23 PNG | MOTION + EMOTE |
| `M2U1I1E1` | 1 BVH | — | 1 映射 + 35 PNG | MOTION + EMOTE |
| `M3U0I0E0` | 2 BVH | 1 MP3 | 1 映射 + 32 PNG | 三类齐备 |
| `M3U0I0E1` | 1 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M3U0I1E0` | 2 BVH | 1 MP3 | 1 映射 + 24 PNG | 三类齐备 |
| `M3U0I1E1` | 3 BVH | 1 MP3 | 1 映射 + 26 PNG | 三类齐备 |
| `M3U1I0E0` | 3 BVH | 1 MP3 | 1 映射 + 17 PNG | 三类齐备 |
| `M3U1I0E1` | 1 BVH | 1 MP3 | 1 映射 + 18 PNG | 三类齐备 |
| `M3U1I1E0` | — | 1 MP3 | — | 仅 MUSIC |
| `M3U1I1E1` | — | — | — | 空 |
| `M4U0I0E0` | 3 BVH | 1 MP3 | 1 映射 + 15 PNG | 三类齐备 |
| `M4U0I0E1` | 3 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M4U0I1E0` | 3 BVH | 1 MP3 | 1 映射 + 30 PNG | 三类齐备 |
| `M4U0I1E1` | 3 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M4U1I0E0` | 3 BVH | 1 MP3 | 1 映射 + 23 PNG | 三类齐备 |
| `M4U1I0E1` | 1 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |
| `M4U1I1E0` | 1 BVH | 1 MP3 | 1 映射 + 30 PNG | 三类齐备 |
| `M4U1I1E1` | 3 BVH | 1 MP3 | 1 映射 + 16 PNG | 三类齐备 |

## 4. EMOTE 审阅说明

目前 24 套 EMOTE 只包含已核对为可下发且能与对应动作使用的动态表情数据。没有复制网页查看器、仿真代码、旧式根目录帧归档或无 BVH 时间线的静态回退数据。

## 5. 审阅与维护建议

1. 新增或替换 BVH 后，先核对帧数、帧率、分段含义和动作码，再复用已有 EMOTE。
2. 表情映射中的 `action_code` 必须与父目录标签完全一致。
3. `expression_mapping.json` 引用的每个 PNG 都必须存在于同一 `EMOTE/source_frames/` 下。
4. 不要只复制 PNG 而遗漏映射；也不要只复制映射而遗漏其引用帧。
5. 修改任何资产后，应重新统计本表，避免 README 状态与目录实际内容脱节。

## 6. 网页测试仿真

`网页仿真` 专门用于验证新加入或替换的动作包与表情包。它运行时只读扫描本目录下符合 `M*U*I*E*` 格式、且包含 `MOTION/*.bvh` 的标签，不会向动作标签写入缓存、配置或其他仿真文件。

当前功能包括：

- 选择动作标签，播放完整多段动作或指定 BVH 片段；
- 播放、暂停、重新开始、进度拖动、循环和倍速；
- 将 BVH 转换到本地 URDF 模型的 7 个关节，并检查关节限位；
- 对已有 EMOTE 的标签，按 phase、BVH 局部帧和表情帧率同步模型面屏；
- 新动作或表情加入后，无需改动网页清单，重启仿真即可重新扫描；
- 不接入决策系统、传感器、摄像头、视觉识别、目标输入输出或音乐播放。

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

`verify` 会检查所有 BVH 的帧数据、7 个关节输出、双耳 ROLL 方向、URDF 限位、表情动作码、表情映射引用和 PNG 完整性。没有 EMOTE 的动作会保持黑屏并显示提示，不会自动套用其他标签的表情。
