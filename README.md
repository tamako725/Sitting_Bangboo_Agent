# Sitting Bangboo Agent｜坐姿邦布整机工作空间

本仓库是坐姿 Bangboo 的树莓派侧统一工程，集成感知结果接入、规则决策、动作资源、
三轴 DM 机身控制、四轴耳朵控制、MAX98357A 音频、GPIO 触觉、ROS 2 驱动、网页仿真、
开机自启和真机诊断。生产感知推理由同一局域网中的 NVIDIA Orin 执行，本仓库负责接收
结构化视觉/语音结果并驱动树莓派侧执行链。

- 当前生产分支：`agent/remote-audio-vision-pipeline`
- 当前 Agent 版本：`0.3.0`
- 默认项目路径：`/home/onana/Desktop/Sitting_Bangboo_Agent`

> [!WARNING]
> `./start_all.sh hardware` 会连接实体 DM 电机和耳朵舵机。启动前必须确保机械活动空间、
> 急停、供电、电机零位、CAN 和串口设备安全。首次联调应先使用不驱动实体执行器的
> `./start_all.sh`。

## 功能概览

| 子系统 | 当前能力 |
|---|---|
| B 线视觉 | 接收 Orin 人脸/人体结果、端到端帧引用、采集时刻姿态插值、人脸目标解算和注视控制 |
| C 线语音 | 接收 Orin VAD/ASR/关键词/语义意图等结构化结果，不在网络上传 PCM |
| D 线触觉 | 安全模式使用网页触摸；真机模式使用树莓派 GPIO6/GPIO27 |
| 决策与动作 | E/U/I 状态、M1–M4 行为通道、32 个动作标签、BVH/Lottie/MP3 同步播放 |
| 机身 | 3 个 DM 电机，CANable/SLCAN 1 Mbps，反馈闭环、启动归中和实时保护 |
| 耳朵 | 4 个 HLS3606M 舵机，USB 串口 1 Mbps，50 Hz 同步读写、电流 PD 与单轴保护 |
| 音频 | MAX98357A 独占播放、I2S DMA 保活和自动恢复 |
| 可视化 | 7 轴 3D 模型、B/C/D/决策/输出面板、独立表情页和远程浏览器访问 |
| 运行保障 | 单实例、进程监管、启动自检、实时线程审计、低写盘事件采集和 systemd 自启 |

## 当前版本重点（2026-08-28）

- 远程视觉使用端到端 `frame_ref`。Pi 将相机 `SensorTimestamp` 映射到 MPEG-TS PTS，
  Orin 原样回传帧引用，Agent 由此恢复真实采集时刻；帧历史仅保存在内存中。
- 人脸跟踪按画面采集时刻插值 DM 三轴实际姿态。会话、时间戳或姿态反馈不可靠时，
  真机模式会拒绝错误视觉更新，不使用推理返回时的头姿替代采集时头姿。
- 真机启动自动开启“采集时刻解算 vs 接收时刻解算”影子分支，影子结果不控制机器人，
  正常停止后一次性落盘 CSV 和摘要，便于量化网络/推理延迟造成的注视误差。
- 实时任务按 CPU0–3 分层：CAN FIFO80/79/75、耳朵 FIFO60、Agent RR40/35、音频 RR18；
  预热、日志、ROS executor、Firefox 和网页保持普通调度。
- 耳朵最终 50 Hz 命令增加 q/v/a 连续性检测。正常样本保持原样，仅在积分残差或大跳变
  触发时进行短时最小加加速度重建，避免把调度停顿压缩成单条突跳命令。
- 真机 DM 参数和保护按采集结果更新；启动器会审计 CPU 亲和性、实时优先级、USB IRQ、
  内存锁定、ROS 节点、机身归中与耳朵归中，任一硬条件失败都会安全退出。
- 42 份实机测试、诊断和分析文档已集中到 [`测试分析数据/`](./测试分析数据/)。

## 阅读导航

| 文档 | 内容 |
|---|---|
| [`Agent/README.md`](./Agent/README.md) | Agent 架构、配置、B/C/D 契约、决策、输出和 API |
| [`ROS/src/bangboo_body/README.md`](./ROS/src/bangboo_body/README.md) | ROS 2 包、消息、节点和构建入口 |
| [`动作集/README.md`](./动作集/README.md) | 32 个动作标签及 BVH、Lottie、MP3 资源规范 |
| [`仿真/README.md`](./仿真/README.md) | 网页服务、3D 模型、触摸输入和前端验证 |
| [`DEPLOY_RASPBERRY_PI.md`](./DEPLOY_RASPBERRY_PI.md) | 树莓派开机自启和现场运行说明 |
| [`MAX98357A_AUDIO.md`](./MAX98357A_AUDIO.md) | MAX98357A 独占播放、DMA 恢复和 systemd 部署 |
| [`Agent/tools/REMOTE_AUDIO.md`](./Agent/tools/REMOTE_AUDIO.md) | Orin 远程语音发送协议 |
| [`Agent/tools/REMOTE_VISION_FRAME_TIMESTAMP.md`](./Agent/tools/REMOTE_VISION_FRAME_TIMESTAMP.md) | 视频帧时钟协议和验证方法 |
| [`docs/实机部署功能与效果总览.md`](./docs/实机部署功能与效果总览.md) | 整机能力、接口和安全边界 |
| [`docs/机身三轴控制数据采集.md`](./docs/机身三轴控制数据采集.md) | 三轴控制数据采集方法 |
| [`docs/真机电机参数采集.md`](./docs/真机电机参数采集.md) | DM 与耳朵电机参数和实测结果 |

## 仓库目录

| 路径 | 用途 |
|---|---|
| [`Agent/`](./Agent/) | 感知结果接入、规则决策、用户状态、动作合成、7 轴输出、API 与测试 |
| [`ROS/src/bangboo_body/`](./ROS/src/bangboo_body/) | DM、耳朵、音频、GPIO及采集工具的 ROS 2 包 |
| [`Firmware/Bangboo_ESP32/`](./Firmware/Bangboo_ESP32/) | ESP32 表情屏固件与表达协议 |
| [`动作集/`](./动作集/) | 32 个动作目录、映射文件和动作审阅页面 |
| [`仿真/`](./仿真/) | 状态服务、表情页、7 轴 Three.js 仿真和 D 线触摸输入 |
| [`deploy/`](./deploy/) | 视频/音频/CAN 服务、实时配置、开机预检和安装脚本 |
| [`docs/`](./docs/) | 当前正式部署与真机采集说明 |
| [`测试分析数据/`](./测试分析数据/) | 42 份测试、复测、诊断、日志分析和验收资料 |
| `runtime/` | 运行时 PID、日志、CSV 和事件窗口；默认不作为源码提交 |
| `start_all.sh` / `stop_all.sh` | 整机安全/真机统一启动和停止入口 |

## 端到端架构

```text
树莓派 CSI 摄像头
  └─ H.264/MPEG-TS/UDP :5000 ───────────────> Orin 视觉推理
                                                   │
                                                   └─ frame_ref + B线结果
                                                      SSH本地转发 :18765 → Pi :8878

Orin 麦克风/VAD/ASR/语义
  └─ C线结构化 HTTP :8879 ──────────────────> Pi Agent

Pi GPIO / 网页触摸 ── D线 ──────────────────> Coordinator
                                                       │
                    B/C/D + 用户状态 ──────────────────┤
                                                       v
                         Decision Engine → Motion Player
                                      │          │
                                      │          ├─ Lottie / gaze / MP3
                                      v
                         机身3轴 + 耳朵4轴目标
                                      │
                  ┌───────────────────┴───────────────────┐
                  v                                       v
        ROS 2 bangboo_body                         网页仿真 :8890
        CAN DM / USB耳朵 / 音频                    状态、3D、表情
```

## 运行环境与硬件基线

当前真机配置以以下环境为基线。更换设备、用户名、路径或 CPU 拓扑时，需要同步检查配置、
systemd 单元和实时审计规则，不能只修改一个设备路径后直接上电。

| 项目 | 当前基线 |
|---|---|
| 树莓派 | Raspberry Pi 5，至少 4 个在线 CPU，项目用户 `onana` |
| 操作系统/ROS | 64 位 Linux，ROS 2 Jazzy 安装于 `/opt/ros/jazzy` |
| Orin | 视觉和语音推理机，直连地址 `192.168.50.1/24` |
| Pi 直连地址 | `192.168.50.2/24`，默认使用 `eth0` |
| 机身总线 | CANable/SLCAN，CAN 1 Mbps，串口 1 Mbps，接口名 `can0` |
| 耳朵总线 | HLS USB 信号板，1 Mbps，四个 HLS3606M 舵机 |
| 音频 | MAX98357A，ALSA 设备默认 `hw:CARD=MAX98357A,DEV=0` |
| 前端 | Node.js/npm 构建的 Vite/Three.js 页面 |
| Python | Agent 要求 Python `>=3.12,<3.13`，依赖由 `uv` 管理 |

需要的基础命令行工具包括 `git-lfs`、`uv`、`ffmpeg`、`can-utils`、`npm`、`curl`、
`iproute2` 和 ROS 2/colcon。模型、动作音频等大文件通过 Git LFS 管理；克隆后必须执行
`git lfs pull`。

### 七轴与设备映射

| 机构 | 轴/ID | 通信 |
|---|---|---|
| 机身 | Yaw ID 3、Roll ID 2、Pitch ID 1 | `can0` |
| 左耳 | Roll ID 3、Pitch ID 2 | HLS USB 串口 |
| 右耳 | Roll ID 0、Pitch ID 1 | HLS USB 串口 |
| 左脸触觉 | BCM GPIO6，内部上拉、低电平有效 | GPIO |
| 右脸触觉 | BCM GPIO27（物理针脚13），内部上拉、低电平有效 | GPIO |

CAN 和耳朵串口必须使用 `/dev/serial/by-id/...` 稳定路径。实际设备值位于
`deploy/bangboo-can0.service` 和
`ROS/src/bangboo_body/config/ear_servo_control.yaml`，不要在生产配置中改用会随枚举顺序变化的
`/dev/ttyUSB*`。

## Orin、树莓派与端口拓扑

生产部署使用 Orin `192.168.50.1/24` 和树莓派 `192.168.50.2/24` 的直连以太网。
视频、视觉结果和语音结果是三条相互独立的链路：

| 方向 | 内容 | 传输与端口 |
|---|---|---|
| 树莓派 → Orin | CSI 原始视频 | H.264/MPEG-TS/UDP，Orin `192.168.50.1:5000` |
| Orin → 树莓派 | B线结构化视觉结果 | Orin本机 `127.0.0.1:18765` 经SSH本地转发到Pi `127.0.0.1:8878` |
| Orin → 树莓派 | C线结构化语音结果 | 直连HTTP，Pi `192.168.50.2:8879`，不走SSH隧道 |
| 树莓派 → Orin | 网页中的Orin推理画面 | Pi访问Orin `http://192.168.50.1:8878/api/v1/vision-stream` |
| 浏览器 → 树莓派 | 状态、表情与仿真页面 | HTTP `http://<树莓派IP>:8890` |

Pi 的 `8878` 只监听回环地址，不能直接暴露给网络；所以视觉POST必须走SSH转发。
Pi 的远程语音接收器单独绑定直连地址 `192.168.50.2:8879`。两条POST链路分别使用
`BANGBOO_VISION_TOKEN` 和 `BANGBOO_AUDIO_TOKEN`，不要复用Token，也不要把Token提交到Git。

## 配置来源与覆盖规则

| 配置位置 | 负责内容 |
|---|---|
| `Agent/config/agent.toml` | 感知TTL、决策、动作、注视、7轴输出、远程输入、API和Agent实时调度 |
| `ROS/src/bangboo_body/config/*.yaml` | DM、耳朵、MAX98357A、设备路径、限位和控制参数 |
| `deploy/*.service*` | systemd依赖、权限、CPU亲和性、重启和启动顺序 |
| `~/.config/bangboo-agent/vision.env` | `BANGBOO_VISION_TOKEN` |
| `~/.config/bangboo/audio.env` | `BANGBOO_AUDIO_TOKEN` |
| `runtime/` | 运行生成的快照、PID、日志和CSV，不作为静态配置来源 |

常用的运行时覆盖变量：

| 环境变量 | 默认值/作用 |
|---|---|
| `BANGBOO_NO_BROWSER=1` | 禁止自动启动 Firefox 表情页 |
| `BANGBOO_VISION_API` | 仿真读取的 Orin 视觉 API，默认 `http://192.168.50.1:8878` |
| `BANGBOO_AUDIO_DEVICE` | ALSA 输出设备，默认 `hw:CARD=MAX98357A,DEV=0` |
| `BANGBOO_*_RT_CPU` | 覆盖 CAN、耳朵、Agent、后台和音频 CPU 分配 |
| `ROS_DOMAIN_ID` | 独立开发联调时隔离 ROS 2 Domain |

真机启动会对配置范围和调度层级执行严格校验。不要在生产环境通过临时环境变量长期隐藏
仓库配置差异；验证稳定后应同步更新 TOML/YAML、部署文档和对应测试记录。

## 首次部署

### 1. 拉取指定分支

在树莓派执行：

```bash
cd /home/onana/Desktop
git clone --branch agent/remote-audio-vision-pipeline \
  git@github.com:OnanaRobotics-MMAgent/Sitting_Bangboo_Agent.git
cd /home/onana/Desktop/Sitting_Bangboo_Agent
git lfs install
git lfs pull
```

已有目录更新时执行：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
git switch agent/remote-audio-vision-pipeline
git pull --ff-only origin agent/remote-audio-vision-pipeline
git lfs pull
```

### 2. 配置直连网卡

下面命令设置的是本次开机的地址；`<ORIN直连网卡>` 替换为Orin实际网卡名。正式部署
应再通过NetworkManager或netplan把地址持久化。

树莓派：

```bash
sudo ip link set eth0 up
sudo ip address replace 192.168.50.2/24 dev eth0
ping -c 3 192.168.50.1
```

Orin：

```bash
ip -br link
sudo ip link set <ORIN直连网卡> up
sudo ip address replace 192.168.50.1/24 dev <ORIN直连网卡>
ping -c 3 192.168.50.2
```

### 3. 创建视觉和语音Token

先在树莓派创建两个独立Token文件：

```bash
install -d -m 700 ~/.config/bangboo-agent ~/.config/bangboo
VISION_TOKEN="$(openssl rand -hex 32)"
AUDIO_TOKEN="$(openssl rand -hex 32)"
printf 'BANGBOO_VISION_TOKEN=%s\n' "$VISION_TOKEN" \
  > ~/.config/bangboo-agent/vision.env
printf 'BANGBOO_AUDIO_TOKEN=%s\n' "$AUDIO_TOKEN" \
  > ~/.config/bangboo/audio.env
chmod 600 ~/.config/bangboo-agent/vision.env ~/.config/bangboo/audio.env
unset VISION_TOKEN AUDIO_TOKEN
```

用安全方式把两个文件复制到Orin相同路径。先在Orin创建目录：

```bash
# 在Orin执行
install -d -m 700 ~/.config/bangboo-agent ~/.config/bangboo
```

再从树莓派复制；`<ORIN用户>`替换为Orin登录用户名：

```bash
# 在树莓派执行
scp ~/.config/bangboo-agent/vision.env \
  <ORIN用户>@192.168.50.1:~/.config/bangboo-agent/vision.env
scp ~/.config/bangboo/audio.env \
  <ORIN用户>@192.168.50.1:~/.config/bangboo/audio.env
```

最后回到Orin确认权限：

```bash
chmod 600 ~/.config/bangboo-agent/vision.env ~/.config/bangboo/audio.env
```

### 4. 准备Agent、ROS和网页

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent/Agent
uv sync --extra test

cd /home/onana/Desktop/Sitting_Bangboo_Agent/ROS
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select bangboo_body

cd /home/onana/Desktop/Sitting_Bangboo_Agent/仿真
npm install
npm run build
```

### 5. 安装真机开机服务（可选）

下面的安装命令会部署并启用 `bangboo-can0.service` 和 `bangboo-autostart.service`，但默认
不会立即驱动实体电机：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo ./deploy/install_boot_autostart.sh
```

安装后需要注销并重新登录，使用户会话获得实时优先级和内存锁定上限。确认机械环境安全后，
可手工启动完整真机服务：

```bash
sudo systemctl start bangboo-autostart.service
systemctl status bangboo-can0.service bangboo-autostart.service --no-pager -l
```

如需安装后立刻启动，也可执行 `sudo ./deploy/install_boot_autostart.sh --start-now`；该选项会
实际连接执行器，只能在现场安全条件满足时使用。

## 建立Orin↔树莓派音视频桥

### 1. Pi到Orin视频UDP桥

树莓派上的 `bangboo-video-stream.service` 独占CSI摄像头，执行链为
`rpicam-vid → 帧时钟记录器 → ffmpeg/libx264 → MPEG-TS/UDP`，参数固定为640×480、20 FPS、
`pkt_size=1316`，目标为 `192.168.50.1:5000`。

帧时钟记录器不修改图像字节。每次视频流启动都会生成新的MPEG-TS service/session ID，
并在编码前记录每帧PTS对应的Pi单调时钟，供Orin回传推理结果后恢复拍摄时头部姿态。
Orin接入协议和严格测试步骤见
`Agent/tools/REMOTE_VISION_FRAME_TIMESTAMP.md`。

首次部署先安装仓库内已验证的脚本和user service：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo apt install ffmpeg
./deploy/install_video_stream_service.sh
```

后续直接使用systemd管理：

```bash
systemctl --user daemon-reload
systemctl --user enable --now bangboo-video-stream.service
systemctl --user status bangboo-video-stream.service --no-pager -l
journalctl --user -u bangboo-video-stream.service -f
```

`start_all.sh` 检测到服务未运行时也会自动启动它。Orin视觉程序必须在UDP 5000端口
接收MPEG-TS/H.264；调试时可先停掉会占用5000端口的视觉程序，再用以下命令验流：

```bash
# 仅在Orin诊断视频，不要与正式视觉接收程序同时运行
ffprobe -v error -show_streams \
  'udp://0.0.0.0:5000?fifo_size=1000000&overrun_nonfatal=1'
```

### 2. Orin到Pi视觉结果SSH桥

先启动Pi Agent或完整项目，使Pi本机 `127.0.0.1:8878` 可用。然后在Orin保持下面的
SSH进程运行：

```bash
ssh -NT \
  -L 127.0.0.1:18765:127.0.0.1:8878 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  onana@192.168.50.2
```

Orin视觉发送端使用：

```text
POST http://127.0.0.1:18765/api/v1/perception/vision
Authorization: Bearer <BANGBOO_VISION_TOKEN>
```

同一Orin视觉服务还应启用API，监听 `0.0.0.0:8878`，供Pi网页读取
`/api/v1/vision-stream`；启动Orin视觉Agent时不能传 `--no-api`。

### 3. Orin到Pi语音结果直连桥

语音在Orin完成16 kHz采集、VAD、ASR、热词和语义分类，网络上只发送结构化结果，
不发送PCM。Orin语音发送端使用：

```text
POST http://192.168.50.2:8879/api/v1/perception/audio
Authorization: Bearer <BANGBOO_AUDIO_TOKEN>
```

此链路不使用 `18766`，也不建立第二条SSH隧道。每次Orin进程启动应生成新的
`session_id`，同一会话内的 `sequence` 必须严格递增。

## 树莓派设置CAN0

当前CAN适配器为CANable/SLCAN，CAN速率 `-s8` 即1 Mbps，串口速率1 Mbps。
先安装工具并用项目脚本自动识别 `/dev/serial/by-id`：

```bash
sudo apt install can-utils
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo /usr/bin/python3 ROS/src/bangboo_body/scripts/bangboo_usb_autoconnect.py \
  --can-interface can0 \
  --slcan-speed=-s8 \
  --uart-speed 1000000 \
  --chmod 666
```

确认CAN0已经UP；真机启动脚本不会替你创建接口：

```bash
ip -details link show can0
candump can0
```

`candump`用于现场诊断，确认有报文后按 `Ctrl+C` 退出，再启动完整项目，避免长时间占用终端。

生产部署会对CAN交付链路做硬性实时保护：

- `dm_can_rx`：SCHED_FIFO 80，项目允许的最高优先级。
- `dm_control`：SCHED_FIFO 79，仅低于CAN接收。
- `slcand`：SCHED_FIFO 75。
- DM SocketCAN套接字使用普通用户无需`CAP_NET_ADMIN`即可设置的最高`SO_PRIORITY=6`；当前`pfifo_fast`下6和7都映射到最高发送band。现有命令ID `0x001–0x003`和反馈ID `0x011–0x013`本身也处于CAN总线高仲裁优先级。
- 树莓派5/RP1上CANable所在xHCI IRQ实际固定在CPU0且拒绝用户迁移；`slcand`及DM收发线程因此跟随到CPU0，Agent、Firefox和普通ROS负载限制在CPU1–3。
- DM进程必须成功执行`mlockall(MCL_CURRENT|MCL_FUTURE)`，两个CAN线程进入FIFO前预触256 KiB栈页。
- DM控制链与ROS/DDS状态发布已经解耦：FIFO79控制线程只读取无等待命令快照并写SocketCAN，FIFO80接收线程只解析反馈并更新双缓冲快照；`/body_motors/state`由普通优先级ROS executor线程发布。DDS发布阻塞不会再暂停下一周期CAN命令。
- DM套接字启用内核接收时间戳和`SO_RXQ_OVFL`，状态消息同时上报控制周期超限、快照丢弃、逐轴真实反馈间隔及内核到用户态处理延迟，用于区分CAN控制链停顿和ROS观测链停顿。

`start_all.sh hardware`会审计优先级、CPU亲和性、USB IRQ亲和性和已锁定内存；任一条件未生效都拒绝继续真机启动。证据保存在`runtime/logs/can-realtime-protection.log`。

## 耳朵舵机通信架构

耳朵四轴与机身三轴 DM 电机是两套独立总线：DM 电机使用 `can0`；耳朵不经过
CAN，也不经过 ESP32。树莓派上的 `ear_servo_control_node` 独占一个 HLS 舵机信号板
提供的 USB 串口，以 1 Mbps 直接管理四个 HLS3606M 电流模式舵机。

```text
Agent / 动作播放器
  └─ ROS 2 /ear_servo/target（四轴角度、速度/过渡信息）
       └─ ear_servo_control_node（50 Hz，FIFO 60，串口唯一所有者）
            └─ USB HLS 信号板，1 Mbps
                 └─ 同一串行总线：ID 3 左滚转、ID 2 左俯仰、ID 0 右滚转、ID 1 右俯仰
```

每个 20 ms 控制周期，节点先用 HLS `SYNC READ` 一次读取四轴的位置、速度、电流和温度，
在树莓派内计算带角度/速度反馈的电流 PD 指令及安全限幅，再用广播 `SYNC WRITE` 一次下发
四轴目标电流。这样不会按单轴依次读写而产生明显的左右耳相位差。ROS 回调只更新无锁命令
邮箱；串口读写始终由控制线程执行，避免状态查询或高频目标消息与实际总线事务竞争。

真机启动使用 `/ear_servo/target`、`/ear_servo/command`、`/ear_servo/status`：

- Agent 和动作播放器向 `/ear_servo/target` 发布四轴目标；`body_control_node` 在机身完成
  启动对齐后向 `/ear_servo/command` 发出同步回中命令。
- 控制节点向 `/ear_servo/status` 发布位置、电流、温度、回中状态和逐轴保护状态，并订阅
  `/body_motors/state` 作为机身在线条件。三轴离线后先统一失能，再以零增益报文观察反馈；
  只有反馈连续稳定至少1秒且实测频率不低于80 Hz，才显式重新使能，并等待三轴新反馈均
  确认`state==1`后重新回中。回中期间任一轴`state!=1`会立即中止并锁定失能保护。
- 独立耳朵测试改用 `/ear_servo/test_target`、`/ear_servo/test_command` 和
  `/ear_servo/test_status`，不会接收 Agent 的正式命令，避免测试时误驱动真机动作链。

串口设备在 `ROS/src/bangboo_body/config/ear_servo_control.yaml` 中通过稳定的
`/dev/serial/by-id/...` 路径配置；部署时不要改成易变化的 `/dev/ttyUSB*`。该节点还会对
每轴执行标定位置限幅、单轴软回退、持续过流限流/故障和 70°C 起的温度降额；这些保护都在
同步写入前生效，正常情况下只限制或释放故障轴，不会直接停止其余三轴。

## 实时调度与 CPU 分层

真机模式要求至少 4 个在线 CPU。默认分层如下；普通 ROS executor、Agent 协调进程、网页、
Firefox 和日志任务不会进入 FIFO/RR 实时调度。

| CPU | 实时任务 | 调度策略/优先级 | 说明 |
|---|---|---|---|
| CPU0 | `dm_can_rx` / `dm_control` / `slcand` | FIFO 80 / 79 / 75 | CAN 接收最高，控制发送其次；普通负载避开 CPU0 |
| CPU1 | `ear_control` | FIFO 60 | 四轴同步读写与电流控制；耳朵 USB IRQ 请求落在 CPU1 |
| CPU2 | `ear-output` / `physical-output` | RR 40 / 35 | Agent 50 Hz 耳朵发布；物理输出完成预热后进入 RR35 |
| CPU3 | `bangboo-audio` | RR 18 | 音频保活与播放；模型预热/影子计算使用普通调度和 nice 10 |

可通过以下环境变量覆盖 CPU，但 CAN、耳朵控制和 Agent 发布 CPU 必须分离，而且所有编号必须
对应在线 CPU：

```bash
BANGBOO_CAN_RT_CPU=0 \
BANGBOO_EAR_RT_CPU=1 \
BANGBOO_AGENT_RT_CPU=2 \
BANGBOO_BACKGROUND_CPU=3 \
BANGBOO_AUDIO_RT_CPU=3 \
./start_all.sh hardware
```

`start_all.sh hardware` 会验证实际线程名、调度类、优先级、CPU 亲和性和 DM 内存锁定，
并记录以下证据：

```text
runtime/logs/thread-priorities.log
runtime/logs/thread-priorities-with-agent.log
runtime/logs/realtime-threads.log
runtime/logs/can-realtime-transport.log
runtime/logs/ear-usb-realtime-transport.log
runtime/logs/can-realtime-protection.log
```

耳朵 Agent 输出的最终连续性保护配置位于 `Agent/config/agent.toml` 的 `[output]`：

- `ear_filter_max_step_seconds` 防止一次调度停顿直接推进多个控制周期。
- `ear_final_continuity_guard_enabled` 控制 q/v/a 连续性守卫。
- `ear_final_*residual*` 和 `ear_final_acceleration_step_deg_s2` 是触发阈值，不是全局动作限速。
- `ear_final_reconstruction_*` 只约束被触发的短时重建段，正常动作样本保持原样。

## 完整启动顺序

### Orin终端

1. 确认 `192.168.50.1` 已配置并能ping通Pi。
2. 启动监听UDP 5000的视觉推理程序，并让它的API监听 `0.0.0.0:8878`。
3. 启动语音识别/发送程序，目标为Pi `192.168.50.2:8879`。
4. 启动并保持前述SSH `18765 → Pi 8878` 隧道。

Orin感知程序属于独立工程，本仓库不包含它的入口脚本；其发送端必须严格使用上面列出的
三个端口和两个Token文件。不要用 `ffprobe`/`ffplay` 与正式视觉程序同时监听UDP 5000。

### 树莓派终端1：打开目录并启动

真机启动前确认机械空间、急停、CAN0和耳朵串口安全：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
ip link show can0
systemctl --user status bangboo-video-stream.service --no-pager
./start_all.sh hardware
```

真机模式会启动DM机身节点、四轴耳朵节点、Agent、GPIO触觉、动作音频、网页仿真与
Firefox表情页；不会启动本地 `camera_node` 或 `esp32_serial_node`。GPIO6映射左脸，
GPIO27（物理针脚13）映射右脸，内部上拉、低电平有效。

只做安全联调、不向实体电机下发动作：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh
```

无桌面环境时禁用Firefox自动启动：

```bash
BANGBOO_NO_BROWSER=1 ./start_all.sh hardware
```

### 树莓派终端2：运行检查

```bash
curl -fsS http://127.0.0.1:8878/healthz | python3 -m json.tool
curl -fsS http://192.168.50.2:8879/healthz | python3 -m json.tool
curl -fsS http://192.168.50.1:8878/healthz | python3 -m json.tool
systemctl --user is-active bangboo-video-stream.service
ss -ltnp | grep -E ':8878|:8879|:8890'
source /opt/ros/jazzy/setup.bash
source /home/onana/Desktop/Sitting_Bangboo_Agent/ROS/install/setup.bash
ros2 node list
```

结构化结果快照和日志：

```bash
python3 -m json.tool Agent/runtime/remote_vision_snapshot.json
python3 -m json.tool Agent/runtime/remote_audio_snapshot.json
tail -f runtime/logs/agent.log runtime/logs/ros.log runtime/logs/simulation.log
```

网页入口：

- 本机总览：<http://127.0.0.1:8890/>
- 本机纯表情：<http://127.0.0.1:8890/expression.html>
- 远程浏览器：`http://<树莓派局域网IP>:8890/`

## 真机数据记录与离线分析

`./start_all.sh hardware` 会为每次真机运行创建统一时间戳，并自动启用三类低干扰记录：

| 记录 | 固定入口 | 用途 |
|---|---|---|
| 耳朵端到端时延 | `runtime/logs/ear-servo-full-latency-latest.csv` | 区分 Agent 发布、ROS、控制器接收和串口执行延迟 |
| 人脸时序对齐影子解算 | `runtime/logs/face-alignment-full-load-latest.csv` | 对比采集时姿态与接收时姿态带来的目标角误差 |
| 硬件事件窗口 | `runtime/logs/hardware-events-latest/` | 保存异常摘要和受控 CAN 事件窗口，避免持续高频写盘 |

影子解算只做旁路比较，不修改生产人脸目标，也不会控制机器人。它记录帧会话、帧号、
采集/接收/应用时刻、实际姿态插值区间、姿态差、目标角差、可达性和计算耗时。记录器在后台
普通优先级线程中计算，并在正常停止时一次性写入 CSV 和 `.summary.json`。

完成真机采集后应使用统一停止入口，让缓冲数据正常落盘：

```bash
./stop_all.sh
Agent/.venv/bin/python Agent/scripts/analyze_face_alignment_csv.py \
  runtime/logs/face-alignment-full-load-latest.csv
```

分析脚本输出样本数、精确采集时间戳比例，以及延迟、姿态差、目标角差等指标的平均值、
P50、P95、P99 和最大值。不要把 `runtime/` 中的短期日志当作长期资料；需要保留的结论应整理
到 [`测试分析数据/`](./测试分析数据/) 或 `docs/`。

### 测试分析数据目录

`测试分析数据/` 当前包含 42 份资料，覆盖：

- Agent 满负荷 Bag、静止 Bag、事件采集和高频 CSV 压力诊断；
- CAN 实时保护、反馈长尾、三工况采集和 CPU/优先级规划；
- 耳朵通信、固定动作隔离、抽搐、q/v/a 连续性、局部重建和真机时延分析；
- 人脸时序对齐影子解算与满负载 CSV；
- 机身三轴控制数据及真机电机参数采集。

这些文档是问题复现、参数来源和验收结论的证据库。修改控制参数前，应先查找同一轴、同一
工况的历史测试，避免仅凭单次主观观感覆盖已有实测结论。

## 关闭顺序

在树莓派另一个终端关闭完整项目：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./stop_all.sh
```

该命令关闭ROS、Agent、网页仿真、Firefox和动作音频，但有意保留 `can0` 与Pi到Orin
视频推流。需要彻底停止通信和CAN时再执行：

```bash
systemctl --user stop bangboo-video-stream.service
sudo ip link set can0 down
sudo pkill -f 'slcand.*can0'
```

最后在Orin停止视觉/语音进程，并对SSH隧道按 `Ctrl+C`。如果隧道以systemd运行，使用
对应服务的 `systemctl --user stop <服务名>`，不要用模糊的全局 `pkill ssh`。

## 独立开发入口

动作审阅：

```bash
cd 动作集/网页仿真
npm install
npm run dev                 # http://127.0.0.1:5173
```

只运行树莓派Agent软件链和API：

```bash
cd Agent
./start.sh --no-camera       # API: http://127.0.0.1:8878
```

完整网页联调需两个终端并使用相同ROS Domain：

```bash
# 终端1
cd Agent
ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation

# 终端2
cd 仿真
npm install
npm run build
ROS_DOMAIN_ID=77 ./start.sh  # http://127.0.0.1:8890
```

`--enable-hardware` 会发布真实ROS2输出topic。联调前请确认实体执行器已断开，或机械空间、
限位和急停状态安全。

## 测试与质量门禁

提交 Agent、ROS、动作或网页变更前，按受影响范围执行以下检查。完整 Agent 测试入口会自动
设置 `PYTHONPATH=Agent/src` 并关闭系统中无关的 pytest 插件自动加载。

```bash
# Agent 单元与回归测试
(cd Agent && ./test.sh)

# ROS 2 构建
(cd ROS && source /opt/ros/jazzy/setup.bash && \
  colcon build --symlink-install --packages-select bangboo_body)

# 网页仿真
(cd 仿真 && npm install && npm run build && npm run verify)

# 动作资源与动作审阅器
(cd 动作集/网页仿真 && npm install && npm run verify && npm run build)

# 关键启动脚本语法
bash -n start_all.sh stop_all.sh deploy/*.sh
```

当前分支最近一次完整验证结果：

```text
Agent: 309 passed
ROS 2: bangboo_body build passed
Python/Shell syntax: passed
```

真机参数、调度、设备路径或安全状态机的修改不能只依赖单元测试；还必须在受控机械环境中
执行对应采集方案，并将测试条件、原始数据位置、结论和回退点写入 `测试分析数据/`。

## 常见故障排查

### `can0` 未处于 UP

```bash
ip -details link show can0
systemctl status bangboo-can0.service --no-pager -l
journalctl -u bangboo-can0.service -b --no-pager
```

检查 CANable 的 `/dev/serial/by-id/...` 是否与 `deploy/bangboo-can0.service` 一致。不要在
`candump can0` 长期占用诊断终端的同时误判项目进程状态。

### ROS 包解析到错误工作空间或二进制过期

启动器会主动清除继承的 overlay，并要求 `bangboo_body` 来自本仓库的 `ROS/install`。
源码比已安装二进制新时也会拒绝真机启动。重新构建：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent/ROS
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select bangboo_body
```

### 实时保护审计失败

先确认已安装 limits/systemd 配置，并重新登录让 `rtprio` 与 `memlock` 生效：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo ./deploy/install_boot_autostart.sh
ulimit -Hr
cat runtime/logs/can-realtime-protection.log
cat runtime/logs/realtime-threads.log
```

如果 USB IRQ 被内核标记为不可迁移，必须以状态文件和实际 CPU 拓扑为准，不要只根据写入
命令的返回值判断亲和性是否生效。

### `8878` 端口被占用或 Agent 重复实例

```bash
ss -ltnp | grep ':8878'
pgrep -af 'bangboo_agent|run_agent.py'
systemctl --user status bangboo-agent.service bangboo-agent-real.service \
  bangboo-agent-session.service --no-pager
```

完整项目只允许 `start_all.sh` 持有 Agent。不要同时运行独立 Agent user service、手工
`Agent/start.sh` 和整机启动器。

### 收不到 Orin 视觉或语音结果

```bash
ping -c 3 192.168.50.1
curl -fsS http://127.0.0.1:8878/healthz | python3 -m json.tool
curl -fsS http://192.168.50.2:8879/healthz | python3 -m json.tool
ss -ltnp | grep -E ':8878|:8879'
systemctl --user status bangboo-video-stream.service --no-pager -l
```

视觉链检查 Orin 上的 SSH `18765 → Pi 8878` 隧道和 `frame_ref` 原样回传；语音链不走 SSH，
直接 POST 到 Pi `192.168.50.2:8879`。两条链路必须分别使用正确 Token。

### 页面可见但 ROS 链不健康

网页可能短暂使用 Agent HTTP 快照兜底，因此“模型仍在动”不等于 ROS topic 正常。检查：

```bash
curl -fsS http://127.0.0.1:8890/healthz
source /opt/ros/jazzy/setup.bash
source ROS/install/setup.bash
ros2 node list
ros2 topic hz /body_motors/state
```

## 安全与凭据

- `BANGBOO_VISION_TOKEN` 和 `BANGBOO_AUDIO_TOKEN` 必须独立生成、分别保存，权限设为 `0600`。
- 不要提交 Token、私钥、原始人脸照片、用户库或 `Agent/private/` 内容。
- Pi 的视觉接收 API `8878` 只监听回环地址；视觉 POST 必须经 SSH 转发，不应直接暴露。
- 语音接收端 `8879` 只应绑定直连地址 `192.168.50.2`，不要开放到不可信网络。
- 仿真以 `0.0.0.0:8890` 启动时，触摸和关闭接口没有鉴权，只能用于可信隔离网络。
- 软件实时保护不能替代电气急停、机械限位、供电保护和现场监护。

详细的资源规范、参数说明和模块级排查请继续阅读各子目录 README；历史实验结论以
[`测试分析数据/`](./测试分析数据/) 中对应工况的文档为准。
