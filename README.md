# Bangboo 坐姿工作空间

本工作空间包含坐姿动作资源、感知决策 Agent 和 ROS2 网页仿真。Agent 只读动作集，仿真通过 HTTP API 与 ROS2 topic 和 Agent 联调。

MAX98357A 真机音频的独占播放、DMA 自动恢复和 systemd 部署见
[MAX98357A_AUDIO.md](MAX98357A_AUDIO.md)。

## 目录

| 目录 | 用途 |
|---|---|
| [`动作集/`](./动作集/README.md) | 32 个动作标签的 BVH、动态表情和 MP3，以及独立动作审阅器 |
| [`Agent/`](./Agent/README.md) | B/C/D 感知、0.3.0规则决策、可选用户陪伴/好感度、7轴输出和只读状态 API |
| [`仿真/`](./仿真/README.md) | 显示 Agent 输出，并提供 D 线触摸热点的 ROS2 联调页面 |

## 快速使用

默认启动整套项目：

~~~bash
./start_all.sh              # 安全仿真模式
./start_all.sh hardware     # 真机模式
~~~

当前树莓派部署不启动本地 `camera_node` 或 `esp32_serial_node`。CSI摄像头由
`bangboo-video-stream.service` 独占，以H.264/MPEG-TS/UDP、640×480@20 FPS、
`pkt_size=1316`发送到Orin `192.168.50.1:5000`；Agent的B线只读取Orin回传的结构化结果。
无参数的安全模式启动远程B/C线接收、D线网页触摸、Agent决策、软件输出和网页服务，
但不启动实体电机。真机机身和耳朵只在显式传入 `hardware` 时启用。

启动脚本从 `~/.config/bangboo-agent/vision.env` 加载 `BANGBOO_VISION_TOKEN`，并在视频
推流未运行时自动启动对应user service。Agent API仅监听 `127.0.0.1:8878`，Orin应通过
SSH隧道访问。真机启动完成前会确认DM、耳朵、机身和Agent输出节点存在，并确认camera与
ESP32节点不存在；检查失败会自动停止本次启动链。

总启动脚本会在表情服务就绪后，使用独立 Firefox 窗口以 kiosk 全屏模式打开
<http://127.0.0.1:8890/expression.html>。执行 ./stop_all.sh 会同时关闭该窗口；
无图形界面运行时可设置 BANGBOO_NO_BROWSER=1 禁用自动打开。

同一局域网的远程浏览器可访问 `http://<树莓派IP>:8890/`，纯表情页为
`http://<树莓派IP>:8890/expression.html`。停止整套项目：

```bash
./stop_all.sh
```

Orin发送端保持使用经SSH转发的地址：

```text
http://127.0.0.1:18765/api/v1/perception/vision
```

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

`--enable-hardware` 会发布真实 ROS2 输出topic。联调前请确认实体执行器已断开，或机械空间与急停状态安全。

## 校验

```bash
(cd 动作集/网页仿真 && npm run verify && npm run build)
(cd Agent && ./test.sh)
(cd 仿真 && npm run build && npm run verify)
```

详细的资源规范、配置、安全边界和故障排查请查看各子目录 README。
