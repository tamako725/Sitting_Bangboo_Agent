# Bangboo 坐姿工作空间

本工作空间包含坐姿动作资源、感知决策 Agent 和 ROS2 网页仿真。Agent 只读动作集，仿真通过 HTTP API 与 ROS2 topic 和 Agent 联调。

MAX98357A 真机音频的独占播放、DMA 自动恢复和 systemd 部署见
[MAX98357A_AUDIO.md](MAX98357A_AUDIO.md)。

DM电机扭矩/估算电流、耳朵舵机反馈电流的真机原始数据及平均值、峰值采集见
[真机电机参数采集](docs/真机电机参数采集.md)。

## 当前分支更新（2026-08-14）

- 远程视觉改为端到端帧引用：Pi记录相机`SensorTimestamp`与MPEG-TS PTS的对应关系，
  Orin随推理结果原样返回`frame_ref`，Agent据此恢复画面真实采集时刻。帧历史通过非阻塞
  Unix数据报只保存在内存中，不再为每一帧重写完整JSON文件。
- 人脸跟踪完成第二阶段延迟补偿：`body_control_node`发布带Pi单调时钟的DM三轴实际姿态，
  Agent保留5秒反馈历史，并在画面采集时刻对相邻反馈插值。真机模式下时间戳、会话或
  实际姿态无法可靠匹配时会拒绝该次视觉更新，避免用推理返回时的错误头姿计算人脸方位。
- 真机DM参数与保护已按测试结果更新：跟踪误差失能阈值为40°；Yaw采用
  `Kp=9.6`、`Kd=0.3`和两个方向各`0.10 N·m`的对称摩擦前馈；Pitch采用
  `Kp=8.0`、`Kd=0.3`，并保留后仰区域重力补偿。
- `motor_sine_test.py`增加固定中心及ABAB对比测试和更完整的命令、反馈、误差与时序日志，
  用于区分小幅卡顿中的控制参数、摩擦、插值和通信因素。
- 视频服务安装支持`--no-restart`，`start_all.sh hardware`会检查并切换旧版帧时钟链路，
  同时收紧重复ROS进程检测，减少旧节点残留造成的重复真机实例误判。

## 目录

| 目录 | 用途 |
|---|---|
| [`动作集/`](./动作集/README.md) | 32 个动作标签的 BVH、动态表情和 MP3，以及独立动作审阅器 |
| [`Agent/`](./Agent/README.md) | B/C/D 感知、0.3.0规则决策、可选用户陪伴/好感度、7轴输出和只读状态 API |
| [`仿真/`](./仿真/README.md) | 显示 Agent 输出，并提供 D 线触摸热点的 ROS2 联调页面 |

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

## 校验

```bash
(cd 动作集/网页仿真 && npm run verify && npm run build)
(cd Agent && ./test.sh)
(cd 仿真 && npm run build && npm run verify)
```

详细的资源规范、配置、安全边界和故障排查请查看各子目录 README。
