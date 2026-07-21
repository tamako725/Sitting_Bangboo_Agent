# Bangboo 坐姿工作空间

本工作空间包含动作资源、Agent 感知决策系统和实际输出网页仿真。三个顶层目录各自独立，通过只读资源、HTTP API 和 ROS2 话题连接。

## 目录概览

```text
bangboo_sitting_sp/
├── README.md          # 工作空间总览
├── 动作集/            # BVH、表情和音频资源
│   ├── MxUyIzEw/       # 32 个动作标签目录
│   └── 网页仿真/       # 不经过 Agent 的动作审阅器
├── Agent/             # 感知、规则决策和实体输出
└── 仿真/              # 消费 Agent 实际输出的网页监控仿真
```

## 三部分的关系

```text
                         ┌→ 动作集/网页仿真
动作集 BVH/EMOTE/MUSIC ──┤   直接读取资源，用于离线审阅
                         │
                         └→ Agent
                              │ 感知 B/C/D → 规则决策 → 动作码
                              │ 读取动作集，生成 7 轴、表情和音频输出
                              │
                              ├→ HTTP API :8878 ─┐
                              └→ ROS2 输出话题 ──┼→ 仿真 :8890
                                   动作集资源 ───┘
```

- `动作集/网页仿真` 只检查资源和动作效果，不运行感知或决策。
- `Agent` 是唯一的感知、决策和动作选择者，只读访问 `动作集`。
- `仿真` 不选择动作；它显示 Agent 的 API 状态，并订阅 Agent 发布的 ROS2 输出。

## `动作集/`

详细资源清单见 [`动作集/README.md`](./动作集/README.md)。

| 路径 | 内容 |
|---|---|
| `M1...M4.../MOTION/*.bvh` | 机器人骨骼动作，可包含渐入、循环和渐出分段 |
| `M1...M4.../EMOTE/` | `expression_mapping.json` 和动态表情 PNG |
| `M1...M4.../MUSIC/` | 动作关联 MP3 |
| `网页仿真/src/bvh.js` | BVH 解析、静息参考和 7 关节转换 |
| `网页仿真/src/main.js` | Three.js/URDF 动作播放界面 |
| `网页仿真/lib/action-library.js` | 扫描动作目录并向 Vite 提供资源 |
| `网页仿真/scripts/verify.mjs` | 验证 BVH、关节方向/限位、表情映射和模型文件 |
| `网页仿真/public/model/` | 独立 URDF 和 STL 模型 |

动作审阅器：

```bash
cd 动作集/网页仿真
npm install
npm run dev       # http://127.0.0.1:5173
npm run verify
```

## `Agent/`

完整运行、配置和安全说明见 [`Agent/README.md`](./Agent/README.md)。

| 路径 | 内容 |
|---|---|
| `run_agent.py` | Python 命令入口 |
| `start.sh` | 加载 ROS2、本地 Python/CUDA/ffmpeg 环境并启动 Agent |
| `config/agent.toml` | 摄像头、麦克风、D 线、决策、输出和 API 配置 |
| `src/bangboo_agent/adapters/` | B 线视觉、C 线音频和 D 线物理输入适配层 |
| `src/bangboo_agent/supervisor.py` | 启动、监控和重启各子进程 |
| `src/bangboo_agent/coordinator.py` | 汇总 B/C/D 数据并标记 TTL/健康度 |
| `src/bangboo_agent/decision.py` / `legacy_decision.py` | 快照适配和 M/E/U/I 规则决策 |
| `src/bangboo_agent/decision_service.py` | 10 Hz 调用决策并写入决策快照 |
| `src/bangboo_agent/motion.py` | 扫描动作集、解析 BVH 并播放分段 |
| `src/bangboo_agent/output_service.py` | 生成 7 轴目标、表情/音频命令，可选发布 ROS2 |
| `src/bangboo_agent/api.py` | 提供感知、决策、输出和视觉帧的只读 HTTP API |
| `runtime/` | 运行时 JSON 快照，由 Agent 自动生成 |
| `models/` | 视觉、ASR 和语义模型 |
| `.venv/`、`.local/` | 项目本地 Python 环境和运行库 |
| `tests/test_agent.py` / `test.sh` | 资源、决策、安全和输出回归测试 |

D 线触觉/运动输入目前为禁用占位，接入实际硬件前需新增 physical adapter，不能只修改开关。

启动和测试：

```bash
cd Agent
./start.sh                 # 只运行软件链和 API
./start.sh --enable-hardware  # 同时发布 ROS2，使用前确认实体安全
./test.sh
```

## `仿真/`

详细界面和联调说明见 [`仿真/README.md`](./仿真/README.md)。

| 路径 | 内容 |
|---|---|
| `src/simulation_server.py` | 订阅 4 个 ROS2 话题，代理 Agent API，校验表情/音频路径 |
| `src/main.js` | B 线、C 线、DECISION 和 OUTPUT 监控面板 |
| `src/face-display.js` | 模型面屏表情贴图 |
| `public/model/` | 实际输出仿真使用的 URDF/STL |
| `dist/` | Vite 生产构建，`start.sh` 实际提供此目录 |
| `scripts/verify.mjs` / `tests/` | 前端结构、模型、后端映射和资源安全测试 |

完整联调需要两个终端：

```bash
# 终端 1
cd Agent
./start.sh --enable-hardware

# 终端 2
cd 仿真
npm install
npm run build
./start.sh                 # http://127.0.0.1:8890
```

`--enable-hardware` 会使真实 ROS2 订阅者也收到命令。如果只想检查网页，应断开实体执行器或确保机械空间和急停状态安全。

## 维护约定

- 动作资源只放在 `动作集/`；Agent 和两个仿真都不应复制动作包。
- 修改网页源码后应重新执行对应目录的 `npm run build`。
- BVH 关节映射同时存在于动作审阅器和 Agent；修改方向或限位时需保持两者一致。
- `node_modules/`、`dist/`、`runtime/`、`.venv/`和 `.local/` 是依赖、构建或运行产物，不是业务资源。
