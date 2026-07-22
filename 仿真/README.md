# Bangboo ROS2 实际输出网页仿真

本目录是独立的机器人输出测试仿真，用于检查 Agent 新加入的动作、表情和音频包是否能够完成整条输出链。它不执行识别算法、不选择动作；仅在显式启用 Agent `--physical-simulation` 时，通过独立ROS2 topic提供模型触摸点测试输入。

仿真代码、URDF、8个STL网格、网页前端和Python后端均位于本目录，不引用旧 `Bangboo_Rule_Based_Agent-Head_with_sim`。相邻的 `../Agent` 通过ROS2和只读HTTP接口提供运行数据；`../动作集` 只作为表情PNG和音频MP3的只读资源，仿真不会向其中写入文件。

## 数据来源与页面表现

| 内容 | 来源 | 页面表现 |
|---|---|---|
| 头部3电机 | ROS2 `/body_control/target` | 模型 pitch/roll/yaw |
| 双耳4电机 | ROS2 `/ear_servo/target` | 左右耳 pitch/roll |
| 动态表情 | ROS2 `/esp32/display_command` | 面屏贴图和OUTPUT预览 |
| 音频 | ROS2 `/esp32/speaker_command` | 主机扬声器播放；可选浏览器播放 |
| B线识别画面 | Agent `/api/v1/vision-frame` | 左右镜像后的识别标注画面 |
| B/C/D感知状态 | Agent `/api/v1/perception` | 视觉、ASR、声音电平和线路健康度 |
| 决策状态 | Agent `/api/v1/decision` | M、E/U/I、事件、动作码和输入时效 |
| 输出状态 | Agent `/api/v1/output` | BVH阶段、7轴目标、表情和音频路径 |
| D线抚摸输入 | ROS2 `/bangboo/simulation/physical_input` | 10个模型热点；头顶、后脑勺、肚子含力度；六轴IMU固定为零 |

只有使用 `--enable-hardware` 启动 Agent 时，四个ROS2输出话题才会发布。该参数同时允许真实硬件订阅者接收命令，因此联调前应确认机械空间和急停状态，或确保实体电机、耳朵及ESP32接收节点未连接。

## 目录组成

- `src/simulation_server.py`：四个ROS2输出topic订阅、D线触摸topic发布、Agent只读API代理、MJPEG共享缓存、表情/音频校验和结束接口。
- `src/main.js`：五个监控面板、3D触摸热点、状态轮询、视频流、浏览器音频和结束按钮。
- `src/face-display.js`：机器人面屏动态表情显示。
- `src/styles.css`：网页布局和可缩小面板样式。
- `index.html`：Vite源页面；`dist/` 是实际启动时使用的构建结果。
- `tests/`、`scripts/verify.mjs`：后端、前端结构与资源安全检查。
- `start.sh`：加载ROS Jazzy并启动网页服务。

## 初次构建

```bash
cd /home/zero/桌面/bangboo_sitting_sp/仿真
npm install
npm run build
npm run verify
```

修改 `index.html`、`src/main.js`、`src/styles.css` 或 `src/face-display.js` 后，需要重新执行 `npm run build`，否则 `./start.sh` 仍会使用旧的 `dist/` 页面。

## 启动顺序

终端一启动 Agent：

```bash
cd /home/zero/桌面/bangboo_sitting_sp/Agent
ROS_DOMAIN_ID=77 ./start.sh --enable-hardware --physical-simulation
```

终端二启动仿真：

```bash
cd /home/zero/桌面/bangboo_sitting_sp/仿真
ROS_DOMAIN_ID=77 ./start.sh
```

默认页面为 <http://127.0.0.1:8890>。启动脚本会自动加载ROS Jazzy、打开浏览器，并使用系统 `gst-play-1.0` 播放Agent下发的MP3。

常用参数：

```bash
./start.sh --no-browser       # 不自动打开浏览器
./start.sh --no-host-audio    # 禁止主机gst-play播放，仍可在网页手动启用声音
./start.sh --port 8891        # 8890被占用时改用其他端口
./start.sh --agent-api http://127.0.0.1:8878
```

页面“结束仿真”按钮只停止本目录的网页/ROS2仿真服务，不会停止 Agent，也不会发送停止动作。

## 页面功能

B线、C线、D线、DECISION、OUTPUT五个监控窗都可以独立缩小和恢复；折叠状态保存在当前浏览器。

- **B线**：唯一的视频窗口，显示Agent共享的标注JPEG和视觉字段。
- **C线**：显示ASR文本、语音情绪、语义意图、VAD/声音电平及线路状态。
- **D线**：显示屏作为正脸/脑袋前部，另有左右侧脸、头顶、后脑勺、肚子、左右屁股和左右手，共10个按钮及同位置3D热点。头顶、后脑勺和肚子使用0–1力度滑杆；其他位置仅提供区域与持续时间。按住期间每100毫秒发送心跳，后端超过0.5秒未收到时自动释放。`M3U0I0E0` 中，后脑勺和左右屁股播放后摸变体，其他触摸点播放前摸变体。
- **DECISION**：显示B/C判定证据、感知序号、规则通道、事件、E/U/I和最终动作；不重复显示视频。
- **OUTPUT**：显示7电机输出、动作播放阶段、动态表情和音频状态。

OUTPUT中的“网页声音”默认关闭，需用户点击开启，以符合浏览器自动播放限制。主机声音和网页声音可以同时启用，联调时避免造成重复播放。

## B线识别画面

B线画面在 Agent 中完成处理，仿真只转发，不会再次打开摄像头或二次识别：

- 输入为左右镜像，不是上下颠倒的180°旋转；对应Agent配置为 `camera.rotation_degrees=0`、`camera.mirror_horizontal=true`。
- YOLO在独立子进程中异步运行，单槽队列只保留最新帧；检测框可能相对当前画面有少量异步延迟。
- 红色粗框表示主用户，绿色细框表示其他人物；人脸使用浅色框和中心点。
- 顶部三行依次显示人员/主用户、距离/手势、表情/对视/水平目标。
- 人脸关键点、DeepFace、头部方向和Pose的处理顺序与旧 `bombu_live_demo.py` 对齐。
- JPEG质量由 Agent `camera.jpeg_quality` 控制；设 `camera.share_annotated_frames=false` 会停止共享视频。

后端只拉取一次Agent JPEG并缓存，再通过持久MJPEG连接分发给所有浏览器页面，不会为每个页面重复执行识别。

## 资源与安全边界

表情和音频命令中的路径必须位于 `../动作集`，且扩展名分别为PNG和MP3；越界路径、错误扩展名和不存在的文件会被后端拒绝。网页仅发布范围固定的仿真D线触觉状态，不能选择动作、写入决策或触发安全状态，所有反应仍经过 Agent 的 M3 决策与输出链路。

浏览器将触摸操作POST到本仿真服务的 `/api/touch-input`，再由后端发布固定 `schema_version=1` 的ROS2 JSON包。该接口不是Agent的 `8878` 只读API。结束仿真时会先发布释放状态。

## 常见问题

### `OSError: [Errno 98] Address already in use`

8890端口已有仿真实例或其他程序占用。关闭旧实例，或运行：

```bash
./start.sh --port 8891
```

### 页面能打开但没有识别画面

确认 Agent 正在运行且 <http://127.0.0.1:8878/api/v1/vision-frame> 可访问；检查B线是否处于 `available=true`，以及 `camera.share_annotated_frames` 是否开启。网页不会自行抢占摄像头。

### 模型不动、没有表情或声音

确认 Agent 使用 `--enable-hardware` 启动，并检查四个ROS2话题是否存在。表情/音频还要求当前动作标签在 `../动作集` 中具有匹配资源。

### 按下触摸点但D线没有反应

确认 Agent 带 `--physical-simulation` 启动，两个进程使用相同 `ROS_DOMAIN_ID`，并检查 `/bangboo/simulation/physical_input`。此功能不要求 `--enable-hardware`，但没有该硬件门时只能在Agent决策/API中看到M3反应，模型收不到四个输出topic。

### 画面显示 `cover_camera`

这是旧B线遮挡算法根据亮度、清晰度、肤色比例和连续未检测到人物共同判定的结果。摄像头只拍到墙面或天花板时也可能触发；应先让人物进入画面再判断识别是否异常。

### 主机没有声音

确认 `gst-play-1.0` 可用，且启动时没有使用 `--no-host-audio`。也可以在OUTPUT面板手动开启“网页声音”。
