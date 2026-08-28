# Bangboo 坐姿工作空间

> **当前版本（`orin` 分支）**：树莓派远程采集并发送视频流，Orin 接收视频后在本地执行视觉推理，再将结构化感知结果通过 SSH 隧道回传给树莓派 Agent。完整启动与联调流程见 [`Orin与树莓派完整启动视频流.md`](./Orin与树莓派完整启动视频流.md)。

Orin 麦克风的 VAD、ASR 和语义推理保持在 Orin 本地，识别结果经独立直连网线 HTTP 通道回传树莓派，见 [`Orin与树莓派独立语音回传.md`](./Orin与树莓派独立语音回传.md)。

本工作空间包含坐姿动作资源、感知决策 Agent 和 ROS2 网页仿真。Agent 只读动作集，仿真通过 HTTP API 与 ROS2 topic 和 Agent 联调。

## 目录

| 目录 | 用途 |
|---|---|
| [`动作集/`](./动作集/README.md) | 32 个动作标签的 BVH、动态表情和 MP3，以及独立动作审阅器 |
| [`Agent/`](./Agent/README.md) | B/C/D 感知、0.3.0规则决策、可选用户陪伴/好感度、7轴输出和只读状态 API |
| [`仿真/`](./仿真/README.md) | 显示 Agent 输出，并提供 D 线触摸热点的 ROS2 联调页面 |
| [`实机部署功能与效果总览`](./docs/实机部署功能与效果总览.md) | 仿真能力、32 动作库存、眼神/触摸效果、实机协议、硬件缺口和上线验收 |

## 快速使用

动作审阅：

```bash
cd 动作集/网页仿真
npm install
npm run dev                 # http://127.0.0.1:5173
```

只运行 Agent 软件链和 API：

```bash
cd Agent
./start.sh                  # API: http://127.0.0.1:8878
```

完整网页联调需两个终端：

```bash
# 终端 1
cd Agent
ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation

# 终端 2
cd 仿真
npm install
npm run build
ROS_DOMAIN_ID=77 ./start.sh  # http://127.0.0.1:8890
```

要看完整网页仿真，需要开两个终端。

  终端一：启动 Agent

  cd /home/onana/ONANA/Sitting_Bangboo_Agent/Agent
  ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation

  终端二：启动网页仿真

  cd /home/onana/ONANA/Sitting_Bangboo_Agent/仿真
  ROS_DOMAIN_ID=77 ./start.sh

  然后浏览器打开：

  http://127.0.0.1:8890 (http://127.0.0.1:8890)

  页面可以看到：

  - 3D 邦布动作与耳朵运动
  - 面部 Lottie 表情
  - 摄像头识别画面
  - B/C/D 感知状态
  - Agent 决策结果
  - 七轴输出
  - 模型触摸点仿真

`--enable-hardware` 会发布真实 ROS2 输出topic。联调前请确认实体执行器已断开，或机械空间与急停状态安全。

使用两个终端启动，保持ROS本机隔离。

  终端1：启动Agent

  cd /home/onana/ONANA/Sitting_Bangboo_Agent/Agent

  ROS_LOCALHOST_ONLY=1 \
  ROS_DOMAIN_ID=77 \
  ./start.sh --enable-hardware --physical-simulation

  终端2：启动网页仿真

  cd /home/onana/ONANA/Sitting_Bangboo_Agent/仿真

  ROS_LOCALHOST_ONLY=1 \
  ROS_DOMAIN_ID=77 \
  ./start.sh --no-host-audio

  然后用Firefox打开：

  http://127.0.0.1:8890

  说明：

  - 两边的 ROS_DOMAIN_ID 必须相同。
  - --physical-simulation 启用网页触摸输入，不连接Body电机。
  - --no-host-audio 避免主机重复播放声音。
  - 停止时分别在两个终端按 Ctrl+C。
  - 如果8890被占用，可以改用：

  ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=77 \
  ./start.sh --no-host-audio --port 8891

  然后打开 http://127.0.0.1:8891。


## 校验

```bash
(cd 动作集/网页仿真 && npm run verify && npm run build)
(cd Agent && ./test.sh)
(cd 仿真 && npm run build && npm run verify)
```

详细的资源规范、配置、安全边界和故障排查请查看各子目录 README。


远程连接树莓派命令

ssh onana@192.168.50.2

工作目录
cd /home/onana/Desktop/Sitting_Bangboo_Agent

ssh-copy-id -i ~/.ssh/id_ed25519.pub onana@192.168.50.1