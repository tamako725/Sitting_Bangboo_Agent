# Codex 工作日志

## 2026-08-05：ASR 专线、树莓派转发与远端 ASR 同步

### 用户目标

- 当前设备默认只启动 C 线语音识别，其他感知、决策、输出和 API 服务默认不启动。
- 将 ASR 识别状态通过 SSH 隧道发送给树莓派。
- 为树莓派补充音频状态接收接口。
- 从 GitHub `OnanaRobotics-MMAgent/Sitting_Bangboo_Agent` 的
  `MrMytheo_agent` 分支同步最新 ASR，实现本机适配。

### 已完成

1. 新增 `--audio-only` 模式，Supervisor 在该模式下只创建
   `line-c-audio` 子进程。
2. `Agent/start.sh` 无参数启动时默认追加 `--audio-only`。
3. 保留显式参数进入原有完整 Agent 模式的能力。
4. 新增 `RemoteAudioSender`：
   - 发送到 `http://127.0.0.1:18765/api/v1/perception/audio`。
   - 使用 `BANGBOO_AUDIO_TOKEN` Bearer Token。
   - 单槽最新值队列，断网不会阻塞麦克风和 ASR。
   - 支持超时、重试和重复序列确认。
5. 树莓派侧 `StateApiHandler` 新增
   `POST /api/v1/perception/audio`：
   - Token 校验。
   - 请求大小和字段校验。
   - `session_id + sequence` 去重。
   - 最新状态原子写入 `runtime/remote_audio_snapshot.json`。
6. 已确认用户真实终端中的 SSH 隧道及 `/healthz` 返回 `200 OK`；用户反馈树莓派已收到通信测试。
7. 已 fetch 远端最新分支：
   - 引用：`origin/MrMytheo_agent`
   - 最新提交：`184e52e29e250291b1ff87956c38a6d3181b49ac`
   - 提交时间：`2026-08-05T20:21:44+08:00`
8. 已同步远端 ASR 代码：
   - `Agent/src/bangboo_agent/asr.py`
   - `Agent/src/bangboo_agent/adapters/audio.py`
   - `Agent/tests/test_asr_hotword_streaming.py`
9. 新 ASR 架构：
   - `paraformer-online` 输出流式 partial 文本。
   - `seaco-paraformer-hotword` 在语句结束时输出最终文本和热词结果。
   - 默认热词：`邦布 伊埃斯`。
   - partial 结果仅供显示，不触发一次性语义事件；final 结果才更新关键词和意图。
10. 已把本机原有远程音频发送逻辑重新合并到新版 `audio.py`，没有被上游覆盖。
11. 已更新 `config.py` 的模型路径解析，并把本机配置切换为：
    - `asr_online_model = "models/paraformer-online"`
    - `asr_hotword_model = "models/seaco-paraformer-hotword"`
    - `asr_device = "cpu"`
    - `asr_language = "zh"`
    - `asr_pre_roll_ms = 500`
12. 保留 `VadEnergyGate` 兼容类，避免本机既有诊断测试无法收集。

### 本机适配判断

- 本机 `.venv` 中 PyTorch 为 `2.13.0+cpu`：
  - `torch.version.cuda = None`
  - `torch.cuda.is_available() = False`
- 远端配置使用 `cuda:0`，远端依赖锁定面向 CUDA 13 PC，不适用于当前 aarch64 Orin/JetPack。
- 因此没有覆盖本机 `pyproject.toml` 和 `uv.lock`，也没有删除本机 JetPack/TensorRT 启动环境。
- 当前先使用 CPU Paraformer；若后续需要 GPU，需要安装与当前 JetPack 对应的 NVIDIA CUDA PyTorch，不能直接使用远端 PC 锁文件。

### 测试结果

- 新版 Paraformer 流式/热词测试通过。
- ASR-only Supervisor 测试通过。
- 远程音频发送 HTTP 集成测试通过。
- 最近一次目标测试结果：`10 passed`。
- Python 编译检查通过。
- 普通沙箱内的回环 HTTP 测试会因禁止创建 socket 报 `PermissionError`；在获准的回环环境中测试通过。

### 当前阻塞：两个 LFS 模型未完整落盘

远端新增模型：

- `Agent/models/paraformer-online/model.pt`
  - SHA-256：`4fdfb48ed4471777c9a511e96a2acae17f77cac9d709cc756634622769192a64`
  - 大小：`880716041` 字节。
- `Agent/models/seaco-paraformer-hotword/model.pt`
  - SHA-256：`3d491689244ec5dfbf9170ef3827c358aa10f1f20e42a7c59e15e688647946d1`
  - 大小：`989763045` 字节。

仓库 `.git` 和 `.git/lfs` 在当前受管环境中只读，常规 checkout 无法写入 index/LFS 缓存。
已将模型元数据目录提取到工作区，但两个 `model.pt` 目前仍是 134 字节 LFS 指针，不能启动新版 ASR。

尝试情况：

- 指定 `/tmp/bangboo-lfs` 作为可写 LFS 缓存后能够开始传输，但 SSH LFS 速度很慢且只留下 incomplete 分片。
- 已主动停止该慢速下载，没有把 incomplete 文件误当成模型。
- GitHub `media.githubusercontent.com` 直链对该仓库/分支返回 `404`，不能用匿名媒体直链替代。

### 下一步

1. 通过可持续的终端会话继续 LFS 下载，或从已有该分支完整模型的设备直接复制两个 `model.pt`。
2. 对两个文件执行 `sha256sum`，必须与上述哈希完全一致。
3. 运行：

   ```bash
   cd Agent
   PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q \
     tests/test_asr_hotword_streaming.py \
     tests/test_remote_audio_sender.py \
     tests/test_audio_only.py
   ```

4. 设置 Token 和 SSH 隧道后运行短时真实麦克风测试，确认：
   - online partial 文本出现。
   - final 热词文本正确。
   - 树莓派 `runtime/remote_audio_snapshot.json` 收到最终 ASR 状态。

### 工作区注意事项

- 当前工作区原本就有未提交修改；没有执行 hard reset、切换分支或整分支覆盖。
- 模型目录目前是未跟踪文件。
- 不要在模型仍为 134 字节 LFS 指针时启动新版 ASR。

## 2026-08-10：树莓派相机经直连网线传输低延迟 H.264 视频

### 网络和编码现状

- 本机有线网口：`enP8p1s0`，地址 `192.168.50.1/24`。
- 树莓派预期地址：`192.168.50.2`。
- 物理链路已确认为 1 Gbps 全双工，本机网卡无 RX/TX 错误或丢包计数。
- 树莓派的 `rpicam-vid` 为精简构建：既找不到内建 H.264 编码器，也不识别 `--codec libav`。
- 当前可行方案：`rpicam-vid` 输出 YUV420 原始帧，由 FFmpeg `libx264` 软件编码，再用 MPEG-TS/UDP 传到本机。

### 树莓派发送命令（已验证的轻量级配置）

```bash
rpicam-vid \
  -t 0 -n \
  --codec yuv420 \
  --width 640 \
  --height 480 \
  --framerate 20 \
  -o - |
ffmpeg \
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
  -level:v 3.1 \
  -bf 0 \
  -g 10 \
  -keyint_min 10 \
  -sc_threshold 0 \
  -x264-params "repeat-headers=1:keyint=10:min-keyint=10:scenecut=0" \
  -b:v 900k \
  -maxrate 900k \
  -bufsize 225k \
  -mpegts_flags +resend_headers \
  -muxdelay 0 \
  -muxpreload 0 \
  -flush_packets 1 \
  -f mpegts \
  "udp://192.168.50.1:5000?pkt_size=1316"
```

### 本机接收命令（已验证）

```bash
ffplay \
  -f mpegts \
  -fflags nobuffer \
  -flags low_delay \
  -probesize 32768 \
  -analyzeduration 0 \
  -framedrop \
  "udp://@:5000?fifo_size=4096&overrun_nonfatal=1&buffer_size=1048576"
```

如果内核 UDP 接收缓冲偏小，在本机执行：

```bash
sudo sysctl -w net.core.rmem_max=4194304
sudo sysctl -w net.core.rmem_default=1048576
```

### 关键参数与已排除问题

- `repeat-headers=1` 与 `-mpegts_flags +resend_headers`：重复发送 SPS/PPS 和流头，避免一次 UDP 丢包后长期出现 `non-existing PPS 0 referenced`。
- `-g 10`：20 FPS 下每 0.5 秒一个关键帧，损坏后能快速恢复。
- `-bf 0` + `zerolatency`：禁用 B 帧和编码预读，减少延迟。
- `pkt_size=1316`：每个 UDP 数据报封装 7 个 188 字节 MPEG-TS 包，适合标准 MTU 1500 的以太网。
- `fifo_size` 的单位是 188 字节数据包，不是字节；不要设成 `5000000`，否则容量过大且不利于延迟诊断。
- 接收端不要添加 `-avioflags direct`。它会使 FFplay 用过小的读取块读 UDP，截断 1316 字节数据报，并报 `Part of datagram lost due to insufficient buffer size`。
- TCP 方案可避免丢包，但实测缓冲延迟接近 2 秒，因此当前采用直连网线上的 UDP。

### 快速诊断

```bash
# 本机：确认 UDP 数据正在到达
sudo tcpdump -ni enP8p1s0 udp port 5000

# 树莓派：观察温度、降频和系统负载
watch -n 1 'vcgencmd measure_temp; vcgencmd get_throttled; uptime'

# 树莓派：确认 FFmpeg 有软件 H.264 编码器
ffmpeg -hide_banner -encoders | grep libx264
```

- `vcgencmd get_throttled` 理想输出为 `throttled=0x0`。
- FFmpeg 输出的 `speed` 应稳定在 `1.0x` 左右；长期低于 `1.0x` 表示树莓派编码跟不上实时速度。

### 工作日志约定

- 后续用户说“写进工作日志”时，默认指本文件：
  `/home/onana/ONANA/Sitting_Bangboo_Agent/CODEX_WORKLOG.md`。

## 2026-08-10：树莓派视频在本机推理并回传 B 线结构化结果的实施规划

### 目标架构

```text
树莓派相机
  └─ H.264 / MPEG-TS / UDP:5000
       ↓
本机 UDP 解码桥
  └─ ROS 2 sensor_msgs/Image: /camera/image_raw
       ↓
本机 Agent camera_worker（B 线）
  ├─ YOLOv8n：人员检测
  ├─ MediaPipe FaceLandmarker：人脸和关键点
  ├─ MediaPipe GestureRecognizer：手势
  ├─ HSEmotion ONNX：表情
  └─ SFace：身份特征
       ↓
本机 RemoteVisionSender
  └─ HTTP POST /api/v1/perception/vision
       ↓
树莓派 Agent camera_queue → coordinator → decision_service
```

视频使用高吞吐、低延迟的 UDP；结构化结果使用带鉴权、会话和递增序号的 HTTP。两条链路互不阻塞。

### GitHub `main` 当前视觉路线

当前配置的图像入口为：

```toml
[camera]
enabled = true
backend = "ros2_image"
topic = "/camera/image_raw"
frame_timeout_seconds = 3.0
```

模型及频率：

```toml
yolo_model = "models/legacy_vision/yolov8n.pt"
yolo_inference_imgsz = 416
face_landmarker_model = "models/legacy_vision/face_landmarker.task"
gesture_recognizer_model = "models/legacy_vision/gesture_recognizer.task"
hsemotion_model = "models/legacy_vision/enet_b2_7.onnx"

vision_state_fps = 10.0
yolo_fps = 8.0
candidate_face_fps = 5.0
face_landmark_fps = 10.0
gesture_fps = 5.0
emotion_fps = 2.0
```

所需模型已位于 `Agent/models/legacy_vision/`：

- `yolov8n.pt`
- `face_landmarker.task`
- `gesture_recognizer.task`
- `enet_b2_7.onnx`

第一版先按 GitHub CPU 推理路线打通端到端功能；稳定后再评估恢复/接入本机现有 TensorRT engine。不盲目重建 `.venv`，避免 GitHub CPU PyTorch 锁文件覆盖 Orin 本机环境。

### 阶段 1：本机 UDP 解码并发布 ROS 2 图像

新增一个本机解码桥，建议文件：

```text
Agent/src/bangboo_agent/udp_camera_bridge.py
```

职责：

1. 启动 FFmpeg 接收 `udp://0.0.0.0:5000`。
2. 将 MPEG-TS/H.264 解码为 `640x480` `bgr24`。
3. 始终只保留最新一帧，不追赶历史帧。
4. 以 `sensor_msgs/msg/Image` 发布到 `/camera/image_raw`。
5. 使用 `qos_profile_sensor_data`，队列深度为 1。
6. 视频断开后按退避时间自动重启 FFmpeg。
7. 记录解码 FPS、最新帧时延、重连次数和丢帧数。

FFmpeg 解码子进程参数建议：

```bash
ffmpeg \
  -fflags nobuffer \
  -flags low_delay \
  -probesize 32768 \
  -analyzeduration 0 \
  -f mpegts \
  -i "udp://0.0.0.0:5000?fifo_size=4096&overrun_nonfatal=1&buffer_size=1048576" \
  -an \
  -pix_fmt bgr24 \
  -f rawvideo \
  pipe:1
```

单帧字节数固定为：

```python
frame_bytes = 640 * 480 * 3
```

ROS Image 契约：

```text
height   = 480
width    = 640
encoding = bgr8
step     = 640 * 3
data     = frame.tobytes()
```

### 阶段 2：复用 GitHub 现有 B 线推理

保持 `camera.backend = "ros2_image"`，不改动现有视觉算法入口。

验证顺序：

1. 启动树莓派 H.264/MPEG-TS/UDP 发送。
2. 启动本机 `udp_camera_bridge`。
3. 用 `ros2 topic hz /camera/image_raw` 确认图像频率。
4. 启动本机 Agent。
5. 检查 `Agent/runtime/perception_snapshot.json`。
6. 检查 `GET http://127.0.0.1:8878/api/v1/perception`。
7. 确认 B 线 `available=true` 且 `stale=false`。

推理队列和视频队列必须采用 latest-only：队列容量为 1，新帧覆盖未处理的旧帧。宁可丢帧，不能积压旧帧。

### 阶段 3：本机新增 `RemoteVisionSender`

复用现有 `RemoteAudioSender` 设计：

- 后台 HTTP 发送线程，不阻塞视觉推理。
- 单槽最新结果队列。
- 每次启动生成新 `session_id`。
- 每条结果携带递增 `sequence`。
- Bearer Token 鉴权。
- 连接失败自动重试，新结果覆盖旧的待发结果。
- 发布上限 10 FPS。

配置建议：

```toml
[remote_vision_output]
enabled = true
endpoint = "http://192.168.50.2:8878/api/v1/perception/vision"
source = "orin"
token_env = "BANGBOO_VISION_TOKEN"
publish_fps = 10.0
connect_timeout_seconds = 0.3
request_timeout_seconds = 0.8
retry_seconds = 0.2
```

### 阶段 4：树莓派 Agent 接收远程 B 线结果

树莓派 `StateApiHandler` 新增：

```http
POST /api/v1/perception/vision
Authorization: Bearer <BANGBOO_VISION_TOKEN>
Content-Type: application/json
```

处理要求：

1. 校验 Bearer Token。
2. 限制请求体大小，建议上限 256 KiB。
3. 校验 `source/session_id/sequence/state`字段。
4. 以 `source + session_id + sequence` 拒绝重复和倒序结果。
5. 把状态放入树莓派本地 `camera_queue`。
6. 返回 `202 Accepted`。
7. 超过 `camera_ttl_seconds` 未收到新结果时，由 coordinator 标记 B 线 stale。

不能跨设备直接比较 `time.monotonic()`。树莓派收到结果时必须重新写入本机单调时钟：

```python
state["meta"]["monotonic_at"] = time.monotonic()
state["meta"]["received_at"] = time.time()
state["meta"]["source_captured_at"] = payload["source_captured_at"]
state["meta"]["status"] = "ok"
state["meta"]["line"] = "B"
```

本机的原始单调时钟只能作为调试字段保留，不能用于树莓派 TTL 判定。

### 回传数据契约

只回传 Agent 决策所需的 B 线结构化状态，不回传原始图像、标注 JPEG、模型中间张量或人脸照片。

示例：

```json
{
  "schema_version": 1,
  "source": "orin",
  "session_id": "87d986570d794ce08a58cefd8d14eef7",
  "sequence": 1523,
  "source_captured_at": 1786363200.125,
  "inferred_at": 1786363200.183,
  "state": {
    "person_present": true,
    "primary_user_detected": true,
    "primary_user_track_id": "1",
    "face_emotion": "happy",
    "eye_contact": true,
    "gesture": "none",
    "hand_gesture": "open_palm",
    "hand_gesture_score": 0.91,
    "distance_trend": "stable",
    "distance_level": "normal",
    "confidence": 0.94,
    "target_horizontal": -0.18,
    "face_target_screen": {
      "x_normalized": -0.18,
      "y_normalized": 0.07,
      "azimuth_degrees": -8.1,
      "elevation_degrees": 2.4,
      "horizontal_fov_degrees": 90.0,
      "vertical_fov_degrees": 73.74
    },
    "lost_for_seconds": null,
    "recognizer": "yolov8_mediapipe_face_gesture_hsemotion",
    "identity": {
      "status": "recognized",
      "display_label": "user-1",
      "friendliness": {"score": 4.2, "tier": "友好"},
      "familiarity": {"coefficient": 1.2, "tier": "熟悉用户"},
      "enrollment": "recognized",
      "profile_revision": 3,
      "session_id": "camera-session:1",
      "stale": false
    }
  },
  "performance": {
    "frame_age_ms": 71.5,
    "capture_fps": 20.0,
    "inference_fps": 10.0,
    "yolo_fps": 8.0,
    "vision_total_ms": 42.7
  }
}
```

决策引擎的关键字段：

- `primary_user_detected`
- `eye_contact`
- `distance_trend`
- `distance_level`
- `gesture`
- `hand_gesture`
- `hand_gesture_score`
- `face_target_screen`
- `identity.friendliness`
- `identity.familiarity`

### 安全与降级

- 视频断流：本机解码桥自动重连，本机推理输出 neutral/reconnecting。
- HTTP 断线：`RemoteVisionSender` 只保留最新结果并重试，不阻塞推理。
- 树莓派结果过期：超过 1 秒未收到新结果后 B 线置 stale，禁止继续使用旧的人脸位置控制头部。
- 会话切换：新 `session_id` 到达后清空旧序号和跟踪状态。
- 乱序/重放：小于或等于已接收 `sequence` 的请求返回 `409 Conflict`。
- 不可将视频帧、推理结果或 HTTP 重试放入无界队列。

### 实施顺序

1. 新增本机 `udp_camera_bridge` 及单元测试。
2. 确认远程视频可稳定发布到 `/camera/image_raw`。
3. 验证 GitHub 原版 B 线能生成稳定结构化结果。
4. 新增本机 `RemoteVisionSender` 及重试/最新值测试。
5. 新增树莓派 `/api/v1/perception/vision` 及鉴权/序号测试。
6. 树莓派 Agent 新增远程视觉输入模式，替代本地 `camera_worker`。
7. 执行断流、断网、乱序、重复请求、结果过期和恢复测试。
8. 实机测量端到端时延，稳定后再评估 TensorRT 优化。

### 验收标准

- `/camera/image_raw` 稳定达到约 20 FPS，不累积历史帧。
- B 线推理状态稳定达到约 10 FPS。
- 本机结构化结果到树莓派的 HTTP 时延在直连网线上应低于 20 ms。
- 摄像头到树莓派 Agent 可用 B 线结果的总时延目标为 100–250 ms。
- 连续运行时延不随时间增长。
- 断流后 1 秒内 B 线进入 stale/安全中性状态。
- 视频和 HTTP 恢复后无需重启完整 Agent，可自动恢复推理与决策。
- 树莓派决策引擎不接收过期、倒序或不同会话的旧视觉状态。

## 2026-08-10：远程视觉方案阶段 1 已完成（UDP 解码到 ROS 2 Image）

### 完成范围

本轮只实现规划中的阶段 1，没有改动 B 线推理算法、没有实现 `RemoteVisionSender`，也没有改动树莓派 Agent 接收结果的 API。

新增文件：

```text
Agent/src/bangboo_agent/udp_camera_bridge.py
Agent/tests/test_udp_camera_bridge.py
```

### `udp_camera_bridge.py` 的职责和改动说明

1. **FFmpeg 低延迟解码**
   - 默认监听树莓派发来的
     `udp://0.0.0.0:5000?fifo_size=4096&overrun_nonfatal=1&buffer_size=1048576`。
   - 明确指定 MPEG-TS 输入、`nobuffer`/`low_delay`、禁用音频。
   - 默认将输出缩放到 `416x312`，并通过 stdout 输出 `bgr24` rawvideo。
   - 每帧严格读取 `width * height * 3` 字节，部分帧不会进入 ROS。

2. **latest-only 单槽帧队列**
   - `LatestFrameSlot` 最多保存一帧。
   - 解码速度高于发布/消费速度时，新帧直接覆盖未消费的旧帧。
   - 记录 `overwritten_frames`，用于判断丢帧而不是积压。
   - 这一设计保证长时间运行时延不会因历史帧排队持续上升。

3. **FFmpeg 断流自动重连**
   - 解码子进程结束、stdout 中断或单帧读取失败后，自动回收子进程。
   - 重连退避默认从 0.5 秒开始，指数增长，最大 8 秒。
   - 停止时会关闭 stdout、终止 FFmpeg 并唤醒等待者，避免残留子进程。

4. **ROS 2 Image 发布**
   - 节点名：`bangboo_udp_camera_bridge`。
   - 默认话题：`/camera/image_raw`。
   - 消息类型：`sensor_msgs/msg/Image`。
   - 编码：`bgr8`，默认分辨率 `416x312`，`step=width*3`。
   - QoS 使用 `KEEP_LAST + BEST_EFFORT + VOLATILE`，深度为 1，lifespan 为 0.5 秒。
   - 消息时钟采用本机 ROS 时钟，`frame_id` 默认为 `raspberry_pi_camera`。

5. **运行指标**
   - `decoded_fps`
   - `published_fps`
   - `latest_frame_age_ms`
   - `overwritten_frames`
   - `decoder_restarts`
   - `decode_errors`
   - `last_error`
   - 默认每 5 秒以 JSON 形式输出一次。

6. **可配置命令行参数**
   - `--input-url`
   - `--topic`
   - `--width` / `--height`
   - `--frame-id`
   - `--ffmpeg`
   - `--stream-timeout-seconds`
   - `--reconnect-min-seconds` / `--reconnect-max-seconds`
   - `--metrics-seconds`

### 启动命令

先启动树莓派视频发送，然后在本机执行：

```bash
cd /home/onana/ONANA/Sitting_Bangboo_Agent/Agent
source /opt/ros/jazzy/setup.bash
.venv/bin/python -m bangboo_agent.udp_camera_bridge
```

验证 ROS 图像话题：

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic hz /camera/image_raw
ros2 topic echo /camera/image_raw --once
```

自定义输入和分辨率示例：

```bash
.venv/bin/python -m bangboo_agent.udp_camera_bridge \
  --input-url "udp://0.0.0.0:5000?fifo_size=4096&overrun_nonfatal=1&buffer_size=1048576" \
  --width 640 \
  --height 480 \
  --topic /camera/image_raw
```

### `test_udp_camera_bridge.py` 的覆盖内容

新增 7 个不依赖真实摄像头和 UDP 网络的单元测试：

1. FFmpeg 命令含低延迟、MPEG-TS、BGR24 和缩放参数。
2. 拒绝非法图像尺寸。
3. `read_exact` 能合并短读，并拒绝不完整帧。
4. 单槽队列会用新帧覆盖未消费旧帧。
5. 等待者能在新帧到来时被唤醒。
6. 指标中可见覆盖帧、重启和解码错误。
7. 命令行默认使用适合 ROS 2 原始图像传输的 `416x312` 分辨率。

### 验证结果

- `tests/test_udp_camera_bridge.py`：`7 passed`。
- `udp_camera_bridge.py` Python 编译检查通过。
- `python -m bangboo_agent.udp_camera_bridge --help` 正常。
- ROS 2 Jazzy `rclpy` 可从 `/opt/ros/jazzy` 导入。
- `sensor_msgs.msg.Image` 导入正常。
- QoS 深度 1 的构造验证通过。
- `git diff --check` 通过。

### 尚未完成（后续阶段）

- 尚未连接物理树莓派做最终实机验收；本机合成 H.264/UDP 流端到端验收已通过。
- 尚未启动 GitHub B 线对 `/camera/image_raw` 做端到端推理。
- 尚未实现 `RemoteVisionSender`。
- 尚未实现树莓派 `/api/v1/perception/vision`。

## 2026-08-10：阶段 1 桥程序自检

使用 FFmpeg `testsrc2` 生成与树莓派相同传输形态的
H.264/MPEG-TS/UDP 流，对桥程序、ROS 2 发布和独立 ROS 2 订阅端执行了端到端检查。

### 自检结论

- 桥程序能够持续解码、发布 `/camera/image_raw`，并保持 latest-only，不积压旧帧。
- `640x480@20fps` 时桥内部解码与发布均为约 20 FPS，但单帧约 0.92 MB，独立 DDS
  订阅端只能收到约 8–10 FPS，存在明显传输瓶颈。
- 默认输出调整为 `416x312` 后，独立订阅端稳定在约 20.00 FPS；树莓派仍可发送
  `640x480`，由本机桥程序缩放，不要求修改发送端。
- ROS Image 字段验证正确：`width=416`、`height=312`、`encoding=bgr8`、
  `step=1248`、`data=389376 bytes`、`frame_id=raspberry_pi_camera`。
- 停止发送流后 FFmpeg 会因读超时退出并进入指数退避重连；恢复发送后，桥程序无需重启，
  能自动恢复到约 20 FPS。为此新增 `--stream-timeout-seconds`，默认 3 秒，并把超时写入
  FFmpeg `-rw_timeout` 和 UDP URL。
- 每次成功解码新帧后会清除历史 `last_error`，避免恢复后仍显示过期故障。
- 本机内核将申请的 1 MB UDP socket 缓冲区限制为约 425984 bytes，但在本次
  `416x312@20fps` 压测中未出现丢包或帧率下降。
- FFmpeg 当前使用软件完成 YUV 到 BGR 色彩转换；自检中 CPU 占用较低且帧率稳定，
  不阻碍阶段 1 使用。硬件解码可在后续推理性能优化阶段处理。

因此，阶段 1 桥程序已通过本机可重复的端到端功能检查，可以接入树莓派已验证的视频流；
物理树莓派联调仍作为最终现场验收项。

## 2026-08-10：远程视觉方案阶段 2 已完成（复用 B 线本机推理）

### 完成范围

阶段 2 沿用 `[camera] backend = "ros2_image"` 和 `/camera/image_raw`，没有另建一套视觉
算法。验证链路为：

```text
H.264/MPEG-TS/UDP
  -> udp_camera_bridge
  -> ROS 2 /camera/image_raw
  -> RosImageCapture（latest-only）
  -> YOLOv8 + MediaPipe + HSEmotion B 线
  -> camera_queue(maxsize=1)
  -> perception_snapshot.json + GET /api/v1/perception
```

### 为完成阶段 2 修复的仓库接口不一致

1. `Agent/src/bangboo_agent/config.py`
   - `with_runtime_overrides()` 补充 `audio_only` 参数并写入 `_audio_only`。
   - 修复 CLI 已传递该参数、配置函数却不接受，导致所有 `run` 命令启动即抛出
     `TypeError` 的问题。

2. `Agent/src/bangboo_agent/adapters/camera.py`
   - 恢复 `FaceRecognitionTrigger`：新主用户立即触发一次 SFace；识别失败按间隔重试；
     成功后停止重复计算；人脸持续丢失后重新允许识别。
   - 将该触发器接入现有 SFace embedding 路径，避免每帧重复做人脸身份推理。
   - 恢复机器人面部跟随所需的水平反向坐标契约：画面右侧对应负的
     `x_normalized/azimuth_degrees`。

### 端到端自检结果

使用 `640x480@20fps` FFmpeg 合成 H.264/MPEG-TS/UDP 输入，桥输出 `416x312`
ROS Image，并以 `--no-audio` 启动完整 Agent：

- 桥解码/ROS 发布稳定约 `20 FPS`，帧龄通常约 `1–2 ms`。
- B 线输出约 `9.96 FPS`，符合 `vision_state_fps = 10.0`。
- B 线输入帧龄约 `24 ms`。
- `runtime/perception_snapshot.json` 中 B 线为 `available=true`、`stale=false`、
  `meta.status=ok`。
- `GET http://127.0.0.1:8878/api/v1/perception` 返回相同的新鲜结构化状态。
- `GET http://127.0.0.1:8878/api/v1/vision-frame` 返回 `200`、JPEG 和
  `X-Bangboo-Frame-Stale: false`。
- 合成 `testsrc2` 中没有真人，因此 `person_present=false` 是预期识别结果。
- 当前环境 YOLO `.pt` CPU 推理约 `1.59 FPS`、约 `1073 ms/次`；异步单槽队列会丢弃
  过期推理请求，B 线状态仍保持约 10 Hz 且不会积压。GPU/TensorRT 加速不属于阶段 2。

### 测试结果

- 阶段相关测试：`25 passed`：
  `test_audio_only.py`、`test_udp_camera_bridge.py`、`test_updated_vision.py`。
- 全量测试其余部分可运行，但仓库现有的输出/动作侧同步不完整仍有 4 项失败：
  `MotionPlayer.commit_output_pose`、`FaceAttentionController` 输出接线、healthz 实例字段、
  touch interaction 输出接线。这些失败不在 UDP、ROS Image、B 线推理或 perception API
  阶段 2 链路中，本轮未扩大范围修改。

### 阶段 2 验收结论

阶段 2 已完成：本机能够消费桥程序发布的 ROS 图像，运行 GitHub B 线视觉模型，并同时通过
快照文件和 HTTP API 给出 latest-only 的结构化视觉状态。连接物理树莓派后使用同一
`/camera/image_raw` 契约即可；下一步阶段 3 是实现 `RemoteVisionSender` 将结构化结果回传树莓派。

## 2026-08-10：本机 B 线 GPU/TensorRT 加速改造（等待重启后验收）

### 目标

将阶段 2 已跑通的本机 B 线视觉识别从 CPU 主路径切换为 Jetson Orin NX 上的 TensorRT
FP16 推理，保持 UDP、ROS 2、latest-only 队列、结构化状态和 API 契约不变。

### 已确认的硬件与系统环境

- 设备：NVIDIA Jetson Orin NX Engineering Reference Developer Kit。
- 架构：`aarch64`。
- 系统：Ubuntu 24.04.4，Tegra 内核 `6.8.12-1021-tegra`。
- JetPack：7.2。
- CUDA：13.2。
- TensorRT：10.16.2；系统 Python binding 位于
  `/usr/lib/python3.12/dist-packages/tensorrt`。
- cuDNN：9.20。
- 仓库内已经存在 YOLO、HSEmotion、Face 和 Hand/Gesture 的 FP16 TensorRT engine。
- `.venv` 内已有可导入的 PyCUDA binding；`start.sh` 会把 JetPack TensorRT 的系统
  Python 路径加入 `PYTHONPATH`。
- `.venv` 中的 PyTorch 是 `2.13.0+cpu`，但新的主视觉路径不依赖 PyTorch CUDA，
  YOLO 直接加载 TensorRT engine。

### 已完成的代码和配置改动

1. `Agent/config/agent.toml`
   - `accelerator = "tensorrt"`。
   - `tensorrt_required = true`，GPU/TensorRT 初始化失败时禁止静默回退 CPU。
   - YOLO 切换到 `models/legacy_vision/yolov8n_fp16.engine`。
   - HSEmotion 切换到 `models/legacy_vision/enet_b2_7_fp16.engine`。
   - Face detector/landmarker 切换到 `mediapipe_trt/*_fp16.engine`。
   - Hand detector/landmarker、gesture embedder/classifier 切换到
     `mediapipe_trt/*_fp16.engine`。

2. `Agent/src/bangboo_agent/config.py`
   - 将全部 TensorRT engine 配置字段纳入相对路径解析，加载后统一得到 Agent 根目录下的
     绝对路径。

3. `Agent/src/bangboo_agent/adapters/yolo_process_worker.py`
   - 根据模型扩展名选择后端。
   - `.engine` 使用 `TensorRTYolo`；`.pt` 才保留原有 Ultralytics CPU 路径。
   - TensorRT 成功启动时输出明确的 `YOLO backend=tensorrt` 标识。

4. `Agent/src/bangboo_agent/adapters/camera.py`
   - 接入 `TensorRTFaceLandmarker`，同时供当前主用户和候选人脸扫描使用。
   - 接入 `TensorRTGestureRecognizer`。
   - HSEmotion 通过 `.engine` 自动进入已有的 `TensorRTClassifier` 路径。
   - 结构化状态中的 `recognizer` 会标出实际 face/gesture backend。
   - 严格模式下任何 TensorRT 初始化错误都会作为明确故障上报，不会产生“看似用了 GPU、
     实际仍在 CPU”的假象。

5. `Agent/tests/test_updated_vision.py`
   - 新增默认 GPU 配置检查，验证四类视觉模型全部指向存在的 `.engine` 文件，并确认
     TensorRT strict 模式开启。

### 当前验证结果

- GPU 改造相关测试加阶段 1/2 回归：`26 passed`。
- Python 编译检查通过。
- `git diff --check` 通过。
- TensorRT 10.16 Python binding 可导入。
- PyCUDA driver binding 可导入。
- 所有配置的 FP16 engine 文件存在。

### 当前唯一阻断：GPU 驱动状态异常

底层 CUDA Driver API 当前返回：

```text
libnvrm_gpu.so: NvRmGpuLibOpen failed, error=4
cuInit failed: no CUDA-capable device is detected
```

进一步确认：

- `cuInit()` 返回 CUDA error 100。
- `nvidia-smi` 返回 `No devices were found`。
- `/dev/nvidia0`、`/dev/nvidiactl` 和 Tegra `nvgpu` 内核模块存在。
- `tegrastats` 可运行，但 `GR3D_FREQ` 为 0%。

因此当前不是模型、配置或 Python import 问题，而是本次系统会话中的 GPU driver/device
状态不可用。在该状态下无法真实反序列化 engine 或测量 GPU 性能。用户将先重启 Jetson，
再继续验收。不要在重启前把任务标记为 GPU 加速完成。

### 重启后的继续执行计划

1. **驱动预检**

   ```bash
   nvidia-smi
   /home/onana/ONANA/Sitting_Bangboo_Agent/Agent/.venv/bin/python - <<'PY'
   import sys
   sys.path.append('/usr/lib/python3.12/dist-packages')
   import pycuda.driver as cuda
   cuda.init()
   print(cuda.Device.count(), cuda.Device(0).name())
   PY
   ```

   验收：`cuInit` 成功且至少可见 1 个 CUDA device。如果仍为 error 100，则检查
   `journalctl -k`、`dmesg`、nvgpu 模块和 JetPack/内核版本匹配，不进入模型验收。

2. **逐个 engine 冒烟测试**
   - 先加载 `yolov8n_fp16.engine` 并对一帧合成图像推理。
   - 再加载 HSEmotion engine。
   - 再加载 Face detector/landmarker engine。
   - 最后加载 Hand/Gesture engine。
   - 验证 TensorRT 10.16 能成功反序列化现有 engine；若 engine 与当前 TensorRT/GPU
     不兼容，使用仓库 ONNX 在本机重新构建 FP16 engine，不能退回 CPU 作为完成结果。

3. **恢复阶段 2 的端到端测试流**
   - FFmpeg 生成 `640x480@20fps` H.264/MPEG-TS/UDP 测试流。
   - `udp_camera_bridge` 输出 `416x312` `/camera/image_raw`。
   - 通过 `./start.sh --no-audio` 启动完整 Agent，确保使用 `start.sh` 注入 JetPack
     TensorRT Python 路径。

4. **确认所有实际后端**
   - 日志必须出现 `YOLO backend=tensorrt`。
   - B 线 `recognizer` 必须包含 `tensorrt_face` 和 `tensorrt_gesture`。
   - HSEmotion 日志必须出现 `backend=tensorrt`。
   - `tegrastats` 中 `GR3D_FREQ` 在推理时必须出现非零负载。
   - 禁止出现 `falling back to MediaPipe` 或 Ultralytics `device=cpu`。

5. **性能与正确性验收**
   - `runtime/perception_snapshot.json` 和 `/api/v1/perception` 中 B 线保持
     `available=true`、`stale=false`、`meta.status=ok`。
   - 记录 `capture_fps`、`inference_fps`、`yolo_fps`、`yolo_ms`、`vision_total_ms`、
     `frame_age_ms` 和丢帧计数。
   - 与阶段 2 CPU 基线比较：YOLO 约 `1.59 FPS`、`1073 ms/次`，B 线状态约
     `9.96 FPS`、输入帧龄约 `24 ms`。
   - 至少使用真人画面确认 `person_present`、主用户、人脸、手势和表情结果不是仅仅成功运行，
     而是语义输出正常。
   - 验证断流、恢复和 Agent 关闭时 CUDA context/子进程能正确释放。

6. **完成记录**
   - 将实际 TensorRT FPS、延迟、GPU 负载、engine 兼容性和任何重建命令追加到本日志。
   - GPU 后端全部确认、结构化输出正确且稳定运行后，才把本次 GPU 优化任务标记为完成。

## 2026-08-10：重启后 TensorRT 实机验收与运行时修复

### 驱动与 engine 验收

- 重启后 `nvidia-smi` 正常识别 Orin，Driver 595.78 / CUDA 13.2。
- PyCUDA `cuInit()` 成功，设备数为 1，设备名为 `Orin`。
- YOLO、HSEmotion、Face detector/landmarker、Hand/Gesture 全部 engine 均在
  TensorRT 10.16.2 下成功反序列化并执行真实推理，无 CPU 回退。
- 合成空帧热身后的独立单次延迟约为：YOLO 2.2 ms、HSEmotion 3.0 ms、
  Face 0.8–1.3 ms、Gesture 2.1 ms。
- TensorRT 会提示 engine 来自不同 device model；当前可正确执行，但后续可在本机重建
  engine 以消除兼容性警告并获得最可靠的性能。

### 完整链路结果

使用 `640x480@20fps` H.264/MPEG-TS/UDP 合成流，桥输出 `416x312` ROS Image，
并以 `./start.sh --no-audio` 启动完整 Agent：

- 桥解码/发布稳定约 20 FPS，桥内最新帧龄约 1–2 ms。
- B 线 `available=true`、`stale=false`、`meta.status=ok`。
- 实际 recognizer 为
  `yolov8_tensorrt_face_tensorrt_gesture_hsemotion`。
- B 线状态约 10.0 FPS，YOLO 约 4.99 FPS / 6.57 ms，`vision_total_ms` 约
  5.48 ms，输入帧龄约 14.73 ms。
- 相比 CPU 基线 YOLO 1.59 FPS / 1073 ms，TensorRT YOLO 帧率约提升 3.1 倍，
  单次延迟约降低 99.4%。
- `tegrastats` 推理期间 `GR3D_FREQ` 持续约 17–21%，确认实际使用 GPU。
- `/api/v1/vision-frame` 返回 200、`416x312` JPEG，且
  `X-Bangboo-Frame-Stale: false`。
- 断流后 B 线进入 reconnecting；恢复发送后无需重启 Agent，约 6 秒恢复为 ok。

### 本轮发现并修复的问题

1. `RosImageCapture` 改用私有 rclpy `Context` 和绑定该 context 的
   `SingleThreadedExecutor`，允许断流重建，修复
   `Context.init() must only be called once`。
2. TensorRT 原生日志会写 stdout，污染 YOLO 子进程的二进制 IPC。worker 现在保留独立
   response fd，并把普通 stdout 重定向到 stderr；YOLO 结果可稳定返回。
3. YOLO worker 关闭时会用停止哨兵替换 latest-only 队列内的待处理帧；Supervisor 的
   shutdown timeout 调整为 8 秒，为 TensorRT/CUDA context 释放留出时间。

### 验证

- 阶段回归测试：`26 passed`。
- engine 独立冒烟、完整 UDP/ROS/Agent/API 链路、断流恢复均通过。
- 合成画面没有真人，`person_present=false` 符合预期。真人语义验收（人物、主用户、人脸、
  手势、表情）以及物理树莓派输入仍需现场画面，不能用 testsrc 替代。

## 2026-08-10：TensorRT YOLO 帧率调度优化

### 原因

TensorRT YOLO 单次推理仅约 6 ms，但原配置 `vision_state_fps=10`、`yolo_fps=8`。
YOLO 提交发生在 B 线状态循环内，10 Hz 的 100 ms 调度粒度无法准确表达 8 Hz 的 125 ms
周期，实际会隔次提交，因而只得到约 4.99 FPS。这不是 GPU 算力瓶颈。

### 修改与结果

- 将 `vision_state_fps` 与 `yolo_fps` 对齐为 20 Hz，与桥的 20 FPS 发布速率一致。
- 保持单槽 latest-only IPC；如果推理来不及会丢弃旧请求，不积压历史帧。
- 完整链路实测：
  - YOLO：17.57–19.25 FPS（原约 4.99 FPS，提升约 3.5–3.9 倍）。
  - B 线状态：19.86–19.97 FPS。
  - YOLO 单次：4.10–6.90 ms。
  - ROS capture：约 20.0 FPS。
  - frame age：采样范围约 8.19–49.32 ms。
  - `dropped_inference_frames=0`、`single_frame_errors=0`。
  - `GR3D_FREQ` 采样约 15–16%，仍有 GPU 余量。
- 对照测试中 10 Hz 配置约 9.3–9.6 YOLO FPS，15 Hz 配置约 12.2–14.6 FPS；
  20 Hz 配置没有出现延迟或丢帧恶化，因此保留 20 Hz。
- 阶段回归测试仍为 `26 passed`，`git diff --check` 通过。

## 2026-08-10：阶段2完成确认与阶段3启动（结构化视觉回传）

### 阶段2状态

阶段2的软件范围已完成：UDP相机桥、ROS 2 `/camera/image_raw`、本机TensorRT B线、
latest-only状态、快照和HTTP查询接口均已通过端到端验证；YOLO优化后约17.57–19.25 FPS，
B线约19.9 FPS。物理树莓派输入和真人语义画面仍是现场验收项，不属于软件链路阻断，
因此可以进入阶段3。

### 阶段3已完成的Orin发送端

新增 `Agent/src/bangboo_agent/adapters/remote_vision_sender.py`：

- 异步 `POST /api/v1/perception/vision`，不阻塞相机采集或TensorRT推理。
- 单槽latest-only队列；网络拥塞时新状态覆盖旧状态，不积压历史视觉结果。
- 独立 `session_id` 和严格递增 `sequence`；HTTP 409中接收端
  `last_sequence` 已覆盖当前序列时按幂等成功处理。
- Bearer Token只从 `BANGBOO_VISION_TOKEN`（或配置的 `token_env`）读取。
- 按 `publish_fps` 发送不变状态心跳；人物、主用户、表情、视线、手势、距离、目标方向、
  身份或健康状态变化时立即提交。
- 失败按 `retry_seconds` 重试；重试期间仍持续吸收并替换为最新状态。
- payload包含 `source`、`session_id`、`sequence`、`captured_at`、`monotonic_at` 和
  完整结构化B线 `state`，不包含原始图像。

接线与配置：

- camera worker的正常、degraded、reconnecting和disabled状态均通过同一publish函数同时
  写本机队列和提交远程发送器。
- Supervisor向camera worker注入 `[remote_vision_output]`。
- `agent.toml` 已增加默认关闭的阶段3配置，默认通过SSH本地转发地址
  `http://127.0.0.1:18765/api/v1/perception/vision`。
- README已加入启用、SSH隧道、Token和协议说明。

### 验证与后续边界

- 新增 `test_remote_vision_sender.py`，覆盖鉴权与字段、序列冲突幂等、禁用行为、Token缺失、
  限频及状态变化立即发送。
- 阶段3发送端、远程音频及视觉/桥综合回归：`34 passed`；Python编译、配置加载和
  `git diff --check` 均通过。
- 下一步是在物理树莓派实现并部署 `POST /api/v1/perception/vision` 接收端，持久化最新快照
  并验证Orin→SSH隧道→树莓派的实机断线恢复；该接收端此前已明确列为后续阶段。

## 2026-08-10：树莓派视觉接收端开发方案

### 目标与边界

树莓派只接收Orin已经完成推理的结构化B线状态，不接收原始图像、不运行YOLO/Face/
Gesture/HSEmotion，也不把HTTP请求线程直接接到电机控制。接收端职责是鉴权、校验、去重、
保存latest-only快照、计算本机新鲜度，并向树莓派本地Coordinator提供稳定的B线输入。

建议继续复用树莓派Agent API进程，在其中增加
`POST /api/v1/perception/vision`；不要另开无鉴权端口。API默认只监听
`127.0.0.1:8878`，Orin通过SSH本地转发访问，避免直接暴露到局域网。

### 传输契约

请求：

```http
POST /api/v1/perception/vision
Authorization: Bearer <BANGBOO_VISION_TOKEN>
Content-Type: application/json
```

请求体沿用阶段3 Orin发送端：

```json
{
  "source": "orin",
  "session_id": "每次Orin Agent启动生成的新UUID",
  "sequence": 123,
  "captured_at": 1786357000.123,
  "monotonic_at": 456.789,
  "state": {
    "person_present": true,
    "primary_user_detected": true,
    "primary_user_track_id": "...",
    "face_emotion": "happy",
    "eye_contact": true,
    "gesture": "wave",
    "hand_gesture": "Open_Palm",
    "distance_trend": "stable",
    "distance_level": "near",
    "face_target_screen": {},
    "identity": {},
    "meta": {}
  }
}
```

成功返回 `202 Accepted`：

```json
{"ok": true, "session_id": "...", "sequence": 123}
```

同一session内重复或乱序返回 `409 Conflict`：

```json
{"error": "stale_or_duplicate_sequence", "last_sequence": 123}
```

Orin发送器会把接收端已覆盖当前序列的409视为幂等成功。鉴权失败返回401，格式或字段失败
返回400，body过大返回413，错误Content-Type返回415。

### 接收端核心实现

建议新增 `remote_vision_receiver.py`，由API handler调用，内部维护一把短时锁和以下状态：

- `active_source`
- `active_session_id`
- `last_sequence`
- `received_at`（树莓派wall clock，仅用于显示）
- `received_monotonic`（树莓派本机单调时钟，用于TTL）
- 最新校验通过的payload/state

处理顺序：

1. 将请求body限制在256 KiB以内，拒绝缺失或非法Content-Length。
2. 使用 `hmac.compare_digest` 比较Bearer Token；Token只从
   `BANGBOO_VISION_TOKEN`环境变量读取，不写入仓库或快照。
3. 严格校验顶层字段类型与范围：`source` 1–64字符、`session_id`长度受限、
   `sequence >= 1`、时间为有限数、`state`必须为对象。
4. 对会影响机器人动作的字段做白名单和类型校验；坐标/置信度限制到合理范围，字符串枚举
   未知值归一为安全的`unknown/none`，不能让任意JSON透传到动作层。
5. 同一 `(source, session_id)` 只接受严格递增sequence。
6. 新session允许sequence重新从1开始；记录最近session或要求当前session超过TTL后才能
   切换，防止旧进程的延迟包把新会话顶掉。建议保存最近8个session的最后sequence，
   在进程生命周期内拒绝已退役session回切。
7. 接受后立即记录树莓派本机 `time.monotonic()`。不能用Orin的`monotonic_at`计算TTL，
   两台机器的单调时钟起点不同；Orin时间仅作为诊断字段保留。
8. 在锁内原子替换内存latest-only状态；锁外使用临时文件+`os.replace`原子写
   `runtime/remote_vision_snapshot.json`，避免读到半截JSON。

### 建议快照格式

```json
{
  "schema_version": 1,
  "source": "orin",
  "session_id": "...",
  "sequence": 123,
  "captured_at": 1786357000.123,
  "received_at": 1786357000.145,
  "received_monotonic": 912.34,
  "transport_age_ms": 22.0,
  "state": {},
  "meta": {
    "available": true,
    "stale": false,
    "status": "ok"
  }
}
```

`transport_age_ms`只能使用两机wall clock粗略估算并用于诊断；若未做NTP同步则标为null，
绝不能参与安全或TTL判断。

### TTL、断线与安全降级

- 配置建议：`vision_ttl_seconds = 0.5`，可按实机网络抖动调整到0.5–1.0秒。
- API接收线程只负责更新最新值；独立读取器/Coordinator每次读取时以
  `time.monotonic() - received_monotonic`计算age。
- 超过TTL后输出安全中性B线：`available=false`、`stale=true`、
  `person_present=false`、`primary_user_detected=false`、目标方向为空、手势为none。
- 不应在短时断线时重复触发“人物离开”等一次性业务事件；Coordinator应区分
  `remote_stale`与真实视觉结果中的`person_present=false`。
- 恢复连接并收到合法新序列后自动恢复，不重启树莓派Agent。
- 电机跟随必须继续经过现有TTL、限幅、速度限制和安全状态门控，不能直接消费HTTP字段。

### 与树莓派本地Agent接线

推荐增加 `RemoteVisionInput` 适配器，而不是让Coordinator读取HTTP handler对象：

```text
Orin RemoteVisionSender
  -> SSH tunnel
  -> Pi POST /api/v1/perception/vision
  -> RemoteVisionReceiver latest slot + atomic snapshot
  -> RemoteVisionInput (TTL/safe neutralization)
  -> Pi Coordinator B line
  -> Decision / FaceAttention / Output safety gates
```

若树莓派当前只需要显示/调试，可先完成API+快照而暂不接Coordinator；接线时增加配置
`[remote_vision_input] enabled=true`，避免与树莓派本地camera B线同时成为权威来源。
两者同时启用时必须明确优先级，建议禁止启动并报配置冲突，而不是隐式合并。

### 配置建议

```toml
[remote_vision_input]
enabled = true
token_env = "BANGBOO_VISION_TOKEN"
allowed_source = "orin"
snapshot = "runtime/remote_vision_snapshot.json"
vision_ttl_seconds = 0.5
max_body_bytes = 262144
retired_session_cache = 8
```

树莓派systemd环境与Orin端使用同一随机Token；文件权限建议0600。SSH隧道建议用
systemd user service或autossh维护，并配置keepalive与自动重连。Orin端保持
`remote_vision_output.endpoint=http://127.0.0.1:18765/api/v1/perception/vision`。

### 开发分步与验收

1. **协议与存储**：实现receiver、POST路由、鉴权、schema校验、session/sequence去重、
   原子快照。
2. **输入适配**：实现RemoteVisionInput的TTL、stale和安全中性状态，并接Coordinator。
3. **单元测试**：覆盖202、401、400、409、413、错误类型/NaN/越界值、新session、退役
   session回放、并发请求、原子快照和TTL。
4. **本机集成测试**：用现有RemoteVisionSender连接伪树莓派API，验证20 Hz持续发送、
   latest-only、慢服务、断线恢复和进程重启后的新session。
5. **实机联调**：Orin→SSH隧道→树莓派，记录接收FPS、age、丢序列数、重连耗时、CPU/
   内存；拔网线/停止sender后0.5秒内进入stale，恢复后自动回到ok。
6. **语义验收**：真人画面确认人物、主用户、人脸目标、手势、表情和距离字段在树莓派端
   与Orin `/api/v1/perception` 一致；验证陈旧状态绝不继续驱动面部跟随。

完成标准：持续20 Hz接收时树莓派API与Coordinator不积压；重复/乱序/旧session不能覆盖
新状态；断线按TTL安全降级；恢复无需重启；Token错误与畸形payload不能写快照或进入动作层。

## 2026-08-10：树莓派联调前本机准备前三项完成

### 1. RemoteVisionSender可观测性

`RemoteVisionSender` 已增加线程安全运行指标，发送线程按配置频率原子写入：

```text
runtime/remote_vision_output_snapshot.json
```

包含：

- `sent_fps`
- `last_acked_sequence`
- `pending_sequence`
- `replaced_frames`
- `retry_count`
- `consecutive_failures`
- `last_http_status`
- `last_success_at`
- `last_error`
- `connection_state`（disabled/connecting/ok/error/stopped）
- submitted/sent、session、endpoint、source和uptime

相机/推理线程只更新内存计数，不执行磁盘I/O；快照由HTTP发送线程以默认2 Hz限频写入。
latest-only队列内替换以及重试中的current被新状态替换都会计数。

新增只读接口：

```text
GET /api/v1/remote-vision-output
```

`GET /healthz` 也增加 `remote_vision_output` 子对象，但远程发送故障不会把本机Agent总体
health直接改为失败，便于区分本机推理健康与远端链路健康。配置加载会把snapshot解析为
Agent runtime下的绝对路径。

### 2. 树莓派接收协议验收CLI

新增：

```text
python -m bangboo_agent.remote_vision_contract
```

默认测试 `http://127.0.0.1:18765/api/v1/perception/vision`，Token从
`BANGBOO_VISION_TOKEN`读取。工具使用随机测试session并发送安全中性视觉状态，覆盖9项：

1. 合法payload返回202。
2. 重复sequence返回409。
3. 错误Token返回401。
4. 畸形JSON返回400。
5. 错误Content-Type返回415。
6. schema错误返回400。
7. 超大body返回413。
8. 新session返回202。
9. 已退役session回放返回409。

支持 `--endpoint`、`--token-env`、`--timeout`、`--max-body-bytes` 和 `--json`；任一检查
失败时进程返回非零，适合现场验收或CI调用。本机伪接收端已验证全部9项通过。

### 3. systemd user SSH隧道

新增：

```text
Agent/deploy/systemd/bangboo-vision-tunnel.service
Agent/deploy/systemd/bangboo-vision-tunnel.env.example
Agent/scripts/install_remote_vision_tunnel.sh
```

安装示例：

```bash
ssh -i ~/.ssh/id_ed25519 onana@树莓派IP true
./scripts/install_remote_vision_tunnel.sh 树莓派IP onana ~/.ssh/id_ed25519
```

安装器会验证host/user/端口、私钥存在和known_hosts已包含树莓派；不会自动信任未知host
key。服务仅绑定本机 `127.0.0.1:18765`，转发到树莓派
`127.0.0.1:8878`，启用：

- `BatchMode=yes`
- `ExitOnForwardFailure=yes`
- `IdentitiesOnly=yes`
- `StrictHostKeyChecking=yes`
- `ServerAliveInterval=10`
- `ServerAliveCountMax=3`
- 自动重启与启动频率限制
- `NoNewPrivileges`和`PrivateTmp`

环境文件权限为0600，service为user unit，不需要root安装。退出登录后仍需运行时可由管理员
执行 `loginctl enable-linger`。树莓派authorized_keys建议把专用key限制为
`restrict,port-forwarding,permitopen="127.0.0.1:8878"`。

### 验证

- sender成功、失败重试、latest-only替换和指标快照测试通过。
- `/healthz`及独立远程视觉输出API测试通过。
- 协议验收CLI的9项伪接收端测试通过。
- Python编译、CLI help、安装脚本bash语法/参数拒绝、systemd unit verify、配置路径解析和
  `git diff --check` 通过。

## 2026-08-10：Orin到树莓派视觉隧道首次启动与实机协议联调

### 部署结果

- 树莓派SSH目标确认为 `onana@192.168.50.2`，设备为aarch64 Raspberry Pi，hostname
  `onana-desktop`。
- 已将Orin现有ED25519公钥安装到树莓派，之后隧道使用BatchMode密钥登录，不再依赖明文
  密码自动化。
- Orin和树莓派均建立权限0600的Token环境文件；Token值不写入仓库或本日志。
- `[remote_vision_output].enabled` 已设为true。
- `bangboo-vision-tunnel.service` 已安装、enabled并处于active：
  `127.0.0.1:18765 -> 192.168.50.2:127.0.0.1:8878`。
- 本机Agent以systemd user transient unit `bangboo-agent.service` 启动并处于active，运行
  `start.sh --no-audio`，Token从本机0600环境文件加载。
- 树莓派接收Agent已监听 `127.0.0.1:8878`，隧道healthz返回200。

### 首次联调发现并修复的契约差异

树莓派接收端采用严格字段白名单，最初正确拒绝本机完整B线payload中的本机专用字段：

```text
400 unknown_field: state.meta.captured_at
```

本机 `RemoteVisionSender` 新增传输边界净化：

- 删除树莓派不接受的 `device` 和本机meta诊断字段。
- 仅发送行为所需的B线白名单字段。
- `state.meta` 只传 `status/recognizer/frame_id/inference_ms`。
- 将MediaPipe手势名转换为接收端规范的小写枚举，例如
  `Open_Palm -> open_palm`、`Thumb_Up -> thumbs_up`。
- 身份状态 `known` 在传输时规范为 `recognized`。
- 完整performance和本机错误诊断继续保留在Orin本机
  `/api/v1/remote-vision-output`，不进入树莓派动作输入。

协议验收CLI的默认source改为接收端允许的 `orin`，安全中性payload的meta也同步采用严格
白名单。树莓派实机9项协议验收全部通过：202、重复409、错误Token 401、畸形JSON 400、
Content-Type 415、schema 400、超大body 413、新session 202、退役session 409。

### 最终运行状态

Orin发送指标实测：

```text
connection_state=ok
last_http_status=202
submitted=5
sent=5
last_acked_sequence=5
retry_count=0
consecutive_failures=0
pending_sequence=null
last_error=null
```

随后树莓派 `runtime/remote_vision_snapshot.json` 已持续更新到同一Orin session的后续序列，
结构化状态被接收并净化。当前未启动UDP相机桥/物理相机流，因此收到的B线状态为
`meta.status=reconnecting` 和安全中性人物状态，这是符合预期的真实运行状态；隧道和视觉
结构化回传本身已打通。

注意：Orin和树莓派wall clock当前存在明显偏差，接收端已配置
`wall_clock_synchronized=false`，并正确使用树莓派本机 `received_monotonic` 做TTL；
`transport_age_ms` 为null，不影响新鲜度与安全判断。

## 2026-08-10：本机连续视频监看接口

排查确认树莓派UDP发送、本机解码、ROS图像发布和B线推理均持续运行；浏览器画面静止是因为
原 `/api/v1/vision-frame` 只返回单帧JPEG快照。保留该接口兼容现有客户端，并新增
`GET /api/v1/vision-stream`：使用 `multipart/x-mixed-replace` 输出连续MJPEG，按新帧条件变量
唤醒客户端，不做忙轮询，也不阻塞推理和视频队列消费。浏览器或网页 `<img>` 可直接使用该
地址连续监看。

## 2026-08-10：以 MrMytheo_agent 为标准恢复完整视觉行为闭环

以远端 `MrMytheo_agent` 提交
`184e52e29e250291b1ff87956c38a6d3181b49ac` 为视觉行为标准完成本机合并，同时保留Orin
阶段二/三架构：ROS2图像、UDP桥、TensorRT FP16、20 Hz latest-only推理、HTTP隧道回传、
性能指标和连续MJPEG监看。

恢复内容：

- 恢复 `face_geometry.py`、完整 `FaceAttentionController`、`EyeGazeController`，并在
  `output_service.py` 接回感知轮询、逐动作追脸策略、头部pitch/yaw叠加和30 Hz四轴瞳孔命令。
- 恢复 `MotionPlayer.commit_output_pose`，使动作切换从真机实际显示姿态开始混合；恢复最终
  pitch/roll/yaw三轴合成速度限制，默认180度/秒，调度停顿单步最多累计0.02秒。
- 真机树莓派相机按头戴模式配置为 `camera_coordinate_frame=head_mounted_screen`；安全停止会
  清空视觉锚点并使瞳孔回中。
- 恢复 `face_reid.py` 和SFace+InsightFace ArcFace双栈异步身份识别、embedding空间隔离、
  旧SFace档案渐进迁移和会话迟到结果丢弃。
- 从远端Git LFS取得并校验 `det_10g.onnx` 与 `w600k_r50.onnx`；安装InsightFace 1.0.1。
  当前Orin的ArcFace使用ONNX Runtime CPU provider并仅按人脸出现事件触发，TensorRT主视觉
  链仍使用GPU。
- 补齐aarch64依赖锁：NumPy 1.26.4、ONNX 1.17.0、PyCUDA 2026.1，并将PyCUDA正式加入
  `pyproject.toml`；源码构建需提供 `/usr/local/cuda/bin` 与CUDA include路径。

兼容处理：保留本机新版动作/Lottie资源解析，只移植远端视觉闭环所需的最终姿态回写和头部
速度限制，避免远端旧动作映射校验拒绝本机新资源。

验证结果：

- 全量 `Agent/tests` 通过。
- Agent、UDP桥和视觉隧道均为active，硬件安全门保持关闭。
- 实机流运行时取帧19.99 FPS、B线推理19.91 FPS、YOLO 19.25 FPS、源帧年龄26.98 ms，
  无单帧错误、相机重启或YOLO重启。
- 树莓派结构化回传保持HTTP 202，无重试和连续失败。
- `output_snapshot.json` 已包含完整 `face_tracking`、`gaze`、`head_velocity_limit` 和
  `/esp32/gaze_command` topic诊断，证明视觉输出闭环已实际接入。
