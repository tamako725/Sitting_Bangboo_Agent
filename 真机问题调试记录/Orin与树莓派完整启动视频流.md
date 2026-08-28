# Orin 与树莓派完整启动视频流

## 1. 当前拓扑

```text
树莓派 IMX219
  -> rpicam-vid 640x480@20
  -> FFmpeg H.264/MPEG-TS/UDP
  -> 192.168.50.1:5000（Orin）
  -> bangboo_udp_camera_bridge
  -> ROS2 /camera/image_raw
  -> Orin Agent TensorRT视觉推理
  -> HTTP 127.0.0.1:18765
  -> SSH隧道
  -> 树莓派 127.0.0.1:8878/api/v1/perception/vision
  -> 树莓派 Agent决策、头部追脸、瞳孔注视
```

固定地址：

- Orin有线地址：`192.168.50.1`
- 树莓派有线地址：`192.168.50.2`
- UDP视频端口：`5000`
- Orin Agent API：`0.0.0.0:8878`
- Orin隧道入口：`127.0.0.1:18765`
- 树莓派Agent API：`127.0.0.1:8878`

Token只保存在两端权限0600的环境文件中，不应写入命令历史、仓库或日志。

## 2. 启动前检查

在Orin执行：

```bash
ping -c 3 192.168.50.2
ssh -o BatchMode=yes onana@192.168.50.2 hostname
ip address show enP8p1s0
```

正常条件：

- `enP8p1s0`具有`192.168.50.1/24`。
- 可以使用SSH密钥登录树莓派，不再要求密码。
- 树莓派相机没有被其他程序占用。

检查两端Token环境文件存在但不显示内容：

```bash
stat -c '%a %n' /home/onana/.config/bangboo/agent.env
ssh onana@192.168.50.2 \
  "stat -c '%a %n' /home/onana/.config/bangboo-agent/vision.env"
```

预期权限均为`600`。

## 3. 树莓派启动视频发送

树莓派已经安装并启用持久服务：

```text
bangboo-video-stream.service
```

在Orin远程启动：

```bash
ssh onana@192.168.50.2 \
  'systemctl --user restart bangboo-video-stream.service'
```

检查状态：

```bash
ssh onana@192.168.50.2 \
  'systemctl --user --no-pager --full status bangboo-video-stream.service'
```

持续查看日志：

```bash
ssh onana@192.168.50.2 \
  'journalctl --user -fu bangboo-video-stream.service'
```

服务实际执行`/home/onana/.local/bin/bangboo-video-stream`。等价的手工发送命令为：

```bash
rpicam-vid \
  --camera 0 \
  --timeout 0 \
  --width 640 \
  --height 480 \
  --framerate 20 \
  --codec yuv420 \
  --flush \
  --nopreview \
  --output - \
| ffmpeg \
  -hide_banner \
  -loglevel warning \
  -f rawvideo \
  -pixel_format yuv420p \
  -video_size 640x480 \
  -framerate 20 \
  -i pipe:0 \
  -an \
  -c:v libx264 \
  -preset ultrafast \
  -tune zerolatency \
  -profile:v baseline \
  -level:v 3.0 \
  -pix_fmt yuv420p \
  -r 20 \
  -g 20 \
  -keyint_min 20 \
  -sc_threshold 0 \
  -b:v 1500k \
  -maxrate 1500k \
  -bufsize 3000k \
  -mpegts_flags +resend_headers \
  -muxdelay 0 \
  -muxpreload 0 \
  -flush_packets 1 \
  -f mpegts \
  'udp://192.168.50.1:5000?pkt_size=1316'
```

正常情况下无需手工执行该长命令，使用systemd服务即可。

## 4. Orin启动UDP相机桥

当前UDP桥是临时systemd user unit，Orin重启后需要重新创建：

```bash
systemd-run --user \
  --unit=bangboo-udp-camera-bridge \
  --collect \
  /bin/bash -lc '
    source /opt/ros/jazzy/setup.bash
    export PYTHONPATH="/home/onana/ONANA/Sitting_Bangboo_Agent/Agent/src:/usr/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
    exec /home/onana/ONANA/Sitting_Bangboo_Agent/Agent/.venv/bin/python \
      -m bangboo_agent.udp_camera_bridge \
      --metrics-seconds 5
  '
```

如果该unit已经存在并处于active，不要重复创建：

```bash
systemctl --user is-active bangboo-udp-camera-bridge.service
```

查看实时指标：

```bash
journalctl --user -fu bangboo-udp-camera-bridge.service
```

正常指标：

- `decoded_fps`接近20 FPS或稳定的上游实际速率。
- `published_fps`持续更新。
- `latest_frame_age_ms`通常小于50 ms。
- `decoder_restarts`和`decode_errors`不持续增长。

桥接层使用最近5秒的滚动PTS基线，丢弃超过250 ms的短时解码积压帧。
不超过300 ms的持续轻度偏移会自动重锚，不再重启FFmpeg；仅当积压超过500 ms
并持续2秒时才重启解码器。`freshness_rebases`和`freshness_restarts`分别记录两类恢复，
`decode_lag_p95_ms`和`decode_lag_p99_ms`用于观察短时抖动。

Orin需要允许FFmpeg请求1 MiB UDP接收缓冲：

```bash
sudo install -m 0644 Agent/deploy/systemd/90-bangboo-udp-camera.conf \
  /etc/sysctl.d/90-bangboo-udp-camera.conf
sudo sysctl --system
```

安装后`sysctl net.core.rmem_max`应返回`4194304`。FFmpeg仍保持`fifo_size=512`，避免把内核
抗抖缓冲误变成数秒压缩视频积压。

检查UDP端口：

```bash
ss -uapn | grep ':5000'
```

检查ROS图像话题：

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list -t | grep '/camera/image_raw'
```

## 5. 树莓派启动接收Agent

树莓派接收Agent必须先监听`127.0.0.1:8878`，Orin隧道和结构化视觉回传才能成功。

在树莓派终端执行：

```bash
cd /home/onana/Sitting_Bangboo_Agent/Agent
./start.sh --no-camera
```

树莓派配置必须满足：

```toml
[camera]
enabled = false

[remote_vision_input]
enabled = true
allowed_source = "orin"
vision_ttl_seconds = 0.5

[api]
enabled = true
host = "127.0.0.1"
port = 8878
```

`start.sh`会自动读取：

```text
/home/onana/.config/bangboo-agent/vision.env
```

不要在多个终端重复启动Agent。启动前可检查：

```bash
pgrep -af '/home/onana/Sitting_Bangboo_Agent/Agent/run_agent.py'
```

当前树莓派Agent还不是持久systemd服务，树莓派重启后需要手工或由IDE启动。

## 6. Orin启动SSH视觉隧道

Orin隧道已安装为持久systemd user service：

```bash
systemctl --user restart bangboo-vision-tunnel.service
systemctl --user is-active bangboo-vision-tunnel.service
```

查看日志：

```bash
journalctl --user -fu bangboo-vision-tunnel.service
```

确认本地转发端口：

```bash
ss -ltnp | grep ':18765'
```

通过隧道访问树莓派健康接口：

```bash
curl -sS http://127.0.0.1:18765/healthz | python3 -m json.tool
```

## 7. Orin启动TensorRT视觉Agent

当前Orin Agent是临时systemd user unit，Orin重启后需要重新创建：

```bash
systemd-run --user \
  --unit=bangboo-agent \
  --collect \
  /bin/bash -lc '
    set -a
    source /home/onana/.config/bangboo/agent.env
    source /home/onana/.config/bangboo/audio.env
    set +a
    exec /home/onana/ONANA/Sitting_Bangboo_Agent/Agent/start.sh --no-api
  '
```

如果已经运行，只检查状态，不要创建第二个实例：

```bash
systemctl --user is-active bangboo-agent.service
```

查看启动日志：

```bash
journalctl --user -fu bangboo-agent.service
```

等待以下组件加载完成：

- TensorRT YOLO。
- TensorRT FaceLandmarker。
- TensorRT GestureRecognizer。
- TensorRT HSEmotion。
- SFace与InsightFace ArcFace。

当前 Orin Agent 同时运行视觉和本地 C 线语音识别。视觉结果仍可走原有
`18765` 隧道；语音结果直接经有线网发送到树莓派`192.168.50.2:8879`，
不再依赖`18766` SSH隧道。`--no-api` 只关闭 Orin 本地状态 API；
`hardware_enabled=false`，不会驱动真机。语音通道配置见
[`Orin与树莓派独立语音回传.md`](./Orin与树莓派独立语音回传.md)。

## 8. 推荐完整启动顺序

### 第一步：树莓派接收Agent

```bash
ssh -t onana@192.168.50.2 \
  'cd /home/onana/Sitting_Bangboo_Agent/Agent && ./start.sh --no-camera'
```

该命令占用当前终端；也可以在树莓派IDE中启动。

### 第二步：树莓派视频流

在Orin另一个终端执行：

```bash
ssh onana@192.168.50.2 \
  'systemctl --user restart bangboo-video-stream.service'
```

### 第三步：Orin UDP桥

```bash
systemctl --user is-active bangboo-udp-camera-bridge.service || \
systemd-run --user \
  --unit=bangboo-udp-camera-bridge \
  --collect \
  /bin/bash -lc '
    source /opt/ros/jazzy/setup.bash
    export PYTHONPATH="/home/onana/ONANA/Sitting_Bangboo_Agent/Agent/src:/usr/lib/python3.12/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
    exec /home/onana/ONANA/Sitting_Bangboo_Agent/Agent/.venv/bin/python \
      -m bangboo_agent.udp_camera_bridge --metrics-seconds 5
  '
```

### 第四步：SSH隧道

```bash
systemctl --user restart bangboo-vision-tunnel.service
```

### 第五步：Orin视觉Agent

```bash
systemctl --user is-active bangboo-agent.service || \
systemd-run --user \
  --unit=bangboo-agent \
  --collect \
  /bin/bash -lc '
    set -a
    source /home/onana/.config/bangboo/agent.env
    source /home/onana/.config/bangboo/audio.env
    set +a
    exec /home/onana/ONANA/Sitting_Bangboo_Agent/Agent/start.sh --no-api
  '
```

## 9. 启动树莓派仿真

仿真本身不执行视觉识别，只显示树莓派Agent的API与ROS2输出。

树莓派终端一启动Agent仿真输出：

```bash
cd /home/onana/Sitting_Bangboo_Agent/Agent
ROS_DOMAIN_ID=77 ./start.sh \
  --no-camera \
  --enable-hardware \
  --physical-simulation
```

树莓派终端二启动网页仿真：

```bash
cd /home/onana/Sitting_Bangboo_Agent/仿真
ROS_DOMAIN_ID=77 ./start.sh
```

监控主页：

```text
http://127.0.0.1:8890/
```

纯表情页面：

```text
http://127.0.0.1:8890/expression.html
```

重要安全说明：`--enable-hardware`会发布真实ROS2输出话题。若真机电机、耳朵或ESP32接收
节点同时连接，它们也可能收到命令。仅做仿真时，应断开真实执行节点，或使用隔离的
`ROS_DOMAIN_ID=77`并确认真机接收端不在该Domain中。

如果只查看识别状态、决策和API，不需要仿真模型动作，应去掉`--enable-hardware`：

```bash
cd /home/onana/Sitting_Bangboo_Agent/Agent
./start.sh --no-camera
```

## 10. 真机模式

只有完成以下检查后才允许真机模式：

- 急停可用。
- 电机零位与方向正确。
- 机器人周围无人员、线缆或障碍物。
- CAN、耳朵和ESP32接收节点正常。
- 树莓派只运行一个Agent实例。
- 相机安装在机器人头部，配置为
  `camera_coordinate_frame="head_mounted_screen"`。

树莓派真机Agent命令：

```bash
cd /home/onana/Sitting_Bangboo_Agent/Agent
./start.sh --no-camera --enable-hardware
```

真机模式会根据Orin回传的`face_target_screen`执行：

- Agent E/U/I和M动作决策。
- 头部pitch/yaw人脸追踪。
- 四轴瞳孔注视。
- 最终头部角速度限制。

不要同时运行仿真Agent和真机Agent。

## 11. 联调验证

### 树莓派时间同步

树莓派的 Clash/Mihomo fake-IP DNS 会把公共 NTP 域名映射到`198.18.0.0/16`，
因此 timesyncd 使用已验证可达的公共 NTP 直连地址。在树莓派执行：

```bash
sudo install -D -m 0644 \
  /home/onana/Desktop/Sitting_Bangboo_Agent/Agent/deploy/systemd/20-bangboo-ntp.conf \
  /etc/systemd/timesyncd.conf.d/20-bangboo-ntp.conf
sudo timedatectl set-ntp true
sudo systemctl enable --now systemd-timesyncd.service
timedatectl show -p NTP -p NTPSynchronized -p TimeUSec
```

验收时`NTP=yes`且`NTPSynchronized=yes`。

### Orin服务状态

```bash
systemctl --user is-active \
  bangboo-agent.service \
  bangboo-udp-camera-bridge.service \
  bangboo-vision-tunnel.service
```

三项均应返回`active`。

### 树莓派视频发送状态

```bash
ssh onana@192.168.50.2 \
  'systemctl --user is-active bangboo-video-stream.service'
```

### Orin视觉性能

```bash
curl -sS http://127.0.0.1:8878/api/v1/perception \
  | python3 -m json.tool
```

重点检查B线：

- `meta.status=ok`
- `capture_fps`约20
- `inference_fps`约20
- `yolo_fps`约17至20
- `frame_age_ms`通常小于100 ms
- `single_frame_errors=0`

### 结构化回传状态

```bash
curl -sS http://127.0.0.1:8878/api/v1/remote-vision-output \
  | python3 -m json.tool
```

正常值：

- `connection_state=ok`
- `last_http_status=202`
- `consecutive_failures=0`
- `pending_sequence=null`

### 树莓派接收快照

```bash
ssh onana@192.168.50.2 \
  'python3 -m json.tool /home/onana/Sitting_Bangboo_Agent/Agent/runtime/remote_vision_snapshot.json'
```

确认`source=orin`，并且`sequence`持续增长。

### Orin连续视频监看

浏览器直接打开：

```text
http://127.0.0.1:8878/api/v1/vision-stream
```

单帧快照：

```text
http://127.0.0.1:8878/api/v1/vision-frame
```

### 树莓派追脸输出诊断

在树莓派执行：

```bash
curl -sS http://127.0.0.1:8878/api/v1/output \
  | python3 -m json.tool
```

重点查看：

- `face_tracking.enabled`
- `face_tracking.active`
- `face_tracking.target_status`
- `face_tracking.target_pitch_degrees`
- `face_tracking.target_yaw_degrees`
- `gaze.source`
- `gaze.left_x/left_y/right_x/right_y`
- `head_velocity_limit`
- `hardware_enabled`

## 12. 停止顺序

先停止真机或仿真Agent，再停止视觉链路。

树莓派停止Agent：

```bash
pkill -TERM -f '/home/onana/Sitting_Bangboo_Agent/Agent/run_agent.py'
```

停止Orin Agent：

```bash
systemctl --user stop bangboo-agent.service
```

停止Orin UDP桥：

```bash
systemctl --user stop bangboo-udp-camera-bridge.service
```

停止隧道：

```bash
systemctl --user stop bangboo-vision-tunnel.service
```

停止树莓派视频发送：

```bash
ssh onana@192.168.50.2 \
  'systemctl --user stop bangboo-video-stream.service'
```

停止真机时优先使用Agent正常退出流程和物理急停，不要把断网当作唯一停止手段。

## 13. 当前自动启动情况

| 组件 | 当前是否开机自动启动 |
|---|---|
| 树莓派视频发送 | 是，`bangboo-video-stream.service` |
| Orin SSH视觉隧道 | 是，`bangboo-vision-tunnel.service` |
| Orin UDP相机桥 | 否，当前为transient unit |
| Orin视觉Agent | 否，当前为transient unit |
| 树莓派接收/真机Agent | 否，当前手工或IDE启动 |

在将后三项安装为持久服务前，每次重启两端后都应按本文第8节重新启动并验证。
