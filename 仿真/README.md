# Bangboo ROS2 实际输出网页仿真

本目录是独立的机器人输出测试仿真，用于检查 Agent 新加入的动作、表情和音频包是否能够完成整条输出链。它不执行识别算法、不选择动作；仅在显式启用 Agent `--physical-simulation` 时，通过独立ROS2 topic提供模型触摸点测试输入。

网页前端、Python后端与闭链解算代码均位于本目录，不在运行时依赖旧工程或 `并联测试耳朵_urdf1`。Isaac Sim 在 maximal coordinates 中解算闭链并作为唯一机器人渲染器；网页只保留控制与轻量状态面板，不再接收或渲染 33 个刚体位姿。相邻的 `../Agent` 通过ROS2和只读HTTP接口提供运行数据；`../动作集` 与同级 `../邦布面部表情Lottie动画` 保持只读。

## 数据来源与页面表现

| 内容 | 来源 | 页面表现 |
|---|---|---|
| 头部3轴 | ROS2 `/bangboo/simulation/animation_trajectory` | 100 Hz 位置/速度/加速度轨迹，转换为新闭链 roll/pitch/yaw |
| 双耳4轴 | ROS2 `/bangboo/simulation/animation_trajectory` | 100 Hz 轨迹映射为左右耳 roll/pitch 任务坐标 |
| 双臂4轴 | 新构型任务空间接口 | 旧BVH无手臂轨迹时保持中位；可由新动作独立控制 |
| 耳舵机实际位置 | ROS2 `/ear_servo/status` | OUTPUT内与Agent下发角度同图对比 |
| 动态表情 | ROS2 `/esp32/display_command` | PNG 或逐帧 Lottie 面屏贴图和 OUTPUT 预览 |
| 音频 | ROS2 `/esp32/speaker_command` | 主机扬声器播放；可选浏览器播放 |
| B线识别画面 | Agent `/api/v1/vision-frame` | 左右镜像后的识别标注画面 |
| 人脸方向参考 | Agent B线 `face_target_screen` | 机器人前方0.65米方向球；0.15秒平滑，丢脸0.5秒后隐藏 |
| B/C/D感知状态 | Agent `/api/v1/perception` | 视觉、ASR、声音电平和线路健康度 |
| 决策状态 | Agent `/api/v1/decision` | M与原因、E/U/I分维度来源、刺激、身份调制、候选及最终动作 |
| 输出状态 | Agent `/api/v1/output` | BVH阶段、7轴目标、表情和音频路径 |
| D线抚摸输入 | ROS2 `/bangboo/simulation/physical_input` | 10个模型热点；仅肚子含力度；六轴IMU固定为零 |

仿真专用轨迹话题在 `output.simulation_trajectory_enabled=true` 时可独立发布，不会解除硬件安全门。只有使用 `--enable-hardware` 启动 Agent 时，实机 body/ears/display/speaker 输出话题才会发布。该参数同时允许真实硬件订阅者接收命令，因此联调前应确认机械空间和急停状态，或确保实体电机、耳朵及ESP32接收节点未连接。

## 目录组成

- `src/simulation_server.py`：四个ROS2输出topic与耳舵机状态topic订阅、D线触摸topic发布、Agent只读API代理、MJPEG共享缓存、表情/音频校验和结束接口。
- `src/closed_chain_command.py`：将原有7轴BVH目标适配为新构型的完整任务空间命令。
- `isaac/kinematics/closed_chain_kinematics.py`：从 `并联测试耳朵_urdf1` 迁入的五杆与3-RRS非线性解算库。
- `isaac/task_space_control.py`：连续装配支路、任务限速和12主动铰链目标生成。
- `isaac/trajectory_buffer.py`：对 100 Hz 任务轨迹做 25 ms 延时 Hermite 插值，丢包时最多外推 30 ms。
- `isaac/closed_chain_ros_bridge.py`：将插值后的任务空间动画写入USD DriveAPI，监测闭合误差，并仅向网页输出低频控制器状态。
- `src/main.js`：五个监控面板、3D触摸热点、50 Hz 状态轮询、视频流、浏览器音频和结束按钮。
- `src/expression-display.js`：兼容 PNG 的 Lottie Canvas 加载、逐帧定位和预览渲染。
- `src/face-display.js`：将 PNG 或 Lottie Canvas 同步到机器人面屏的 Three.js CanvasTexture。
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

终端三启动 Isaac Sim 闭链解算桥与原生 Viewer（根目录 `./start_all.sh`会自动启动）：

```bash
cd /home/mytheo/project/Sitting_Bangboo_Agent/仿真
./isaac/start_closed_chain_bridge.sh --zero-gravity
```

Agent 以 100 Hz 通过 ROS2 发布完整 q/v/a，Web 服务以 60 Hz 将任务轨迹发送至本机 UDP `8893`。Isaac 使用 25 ms Hermite 插值驱动闭链，并仅以 2 Hz 向 UDP `8892` 返回轻量控制器状态（`links={}`）。这两个端口默认仅绑定/target `127.0.0.1`。

Isaac Sim Viewer 现在是机器人的主显示界面，启动后会自动将相机对准完整机器人，并在 `/World/BangbooGround` 渲染一块 20 × 20 米的碰撞网格地面；地面高度固定为 `z=-0.035 m`，与当前闭链模型保持安全间隙。网页继续保留动作、决策、触摸和输出遥测。无图形会话时会自动回退为 headless；也可显式设置：

```bash
BANGBOO_ISAAC_HEADLESS=1 ./start_all.sh
```

默认页面为 <http://127.0.0.1:8890>。启动脚本会自动加载ROS Jazzy、打开浏览器，并使用系统 `gst-play-1.0` 播放Agent下发的MP3。
启动脚本固定使用 `/usr/bin/python3`，避免 Conda Python 与 ROS Jazzy 的 `rclpy`
二进制版本不一致。

常用参数：

```bash
./start.sh --no-browser       # 不自动打开浏览器
./start.sh --no-host-audio    # 禁止主机gst-play播放，仍可在网页手动启用声音
./start.sh --audio-device plughw:CARD=MAX98357A,DEV=0  # 固定输出到I²S功放
./start.sh --port 8891        # 8890被占用时改用其他端口
./start.sh --agent-api http://127.0.0.1:8878
```

页面“结束仿真”按钮只停止本目录的网页/ROS2仿真服务，不会停止 Agent，也不会发送停止动作。

`../start_all.sh` 默认使用 `plughw:CARD=MAX98357A,DEV=0`；可通过
`BANGBOO_AUDIO_DEVICE` 覆盖。MAX98357A 使用树莓派标准 I²S 输出：
BCM GPIO21 接 DIN、GPIO18 接 BCLK、GPIO19 接 LRC。在 Ubuntu 的
`/boot/firmware/config.txt` 加入 `dtoverlay=max98357a`并重启后，
`aplay -l` 应能看到 `MAX98357A` 声卡。
动作切换不会打断当前语音；新动作语音按触发顺序排队，等前一段自然播放完再播放。
`COMMAND_STOP`、`SAFETY_OVERRIDE` 或程序退出仍会立即停声并清空队列。

## 页面功能

B线、C线、D线、DECISION、OUTPUT五个监控窗都可以独立缩小和恢复；折叠状态保存在当前浏览器。

- **B线**：唯一的视频窗口，显示Agent共享的标注JPEG、视觉字段，以及脱敏身份标签、友好度、熟悉度、注册状态和档案版本；不显示人脸特征、session或内部用户ID。
- **C线**：显示ASR文本、语音情绪、语义意图、VAD/声音电平及线路状态。
- **D线**：左右侧脸、头顶、左右后脑勺、肚子、左右屁股和左右手，共10个按钮及同位置3D热点。仅肚子使用0–1力度滑杆；其他位置仅提供区域与持续时间。按住期间每100毫秒发送心跳，后端超过0.5秒未收到时自动释放。`M3U0I0E0` 中，左右后脑勺和左右屁股播放后摸变体，其他触摸点播放前摸变体。
- **DECISION**：显示B/C/D与身份判定证据、感知序号、M判定原因、身份友好度调制、E/U/I数值及分维度氛围/事件来源、本帧刺激、候选动作和最终动作；不重复显示视频。
- **OUTPUT**：显示7电机输出、动作播放阶段、动态表情和音频状态；可切换左右耳 pitch/roll，在12秒滚动时间轴上叠加Agent下发角度与舵机实际角度。
- **手动动作**：从 Isaac 模型面板选择动作并点击“播放 / 重播”即可进入持久手动模式。循环动作会持续循环，单次动作会保持末帧；再次播放同一动作会从头重播。只有选择另一个动作或点击“恢复自动”才退出当前手动动作。`COMMAND_STOP` 与 `SAFETY_OVERRIDE` 始终拥有更高优先级。
- **机构归零**：点击“机构归零”后，网页服务持续向 Isaac 发送全零任务空间轨迹，忽略 Agent 动画和 idle overlay。选择动作或点击“恢复自动”会先释放归零覆盖。颈部零位以 `neck 1-3.STL` 与 `neck yaw.STL` 共用的面积最大安装面为几何标准，由 RSS 三支链主动找平平台，yaw 子件与平台保持零相对旋转。页面状态栏会同时显示 `RSS面倾角` 和 `Yaw面倾角`。
- **耳片语义零位**：左右耳分别以 `Left/Right ear 1-3.STL` 面积最大平面内的视觉主长轴为基准。`roll=0°, pitch=0°` 时两个耳片的长轴均对齐世界 Z 轴，因而真正直立且所在平面与地面垂直；校准仅在五杆 IK 内部转换为非零主动关节角，Agent、ROS、动作资产和页中的 roll/pitch 数值不变。
- **USD 机械零位**：默认加载 `complete_robot_closed_chain_rebased_zero.usd`，已将上述理想姿态烘焙为 33 个刚体的默认变换，并将 12 个主动关节在该姿态下重定义为 `0°`。每个关节保留求解器零偏元数据，桥接器自动换算；方案一回退文件为 `complete_robot_closed_chain_calibrated_zero.usd`。

OUTPUT中的“网页声音”默认关闭，需用户点击开启，以符合浏览器自动播放限制。主机声音和网页声音可以同时启用，联调时避免造成重复播放。

## 表情显示协议

`/esp32/display_command` 保留原有 PNG 命令，并增加逐帧 Lottie 命令：

```text
image <PNG绝对路径>
lottie <Lottie JSON绝对路径> <整数帧号>
clear
```

Lottie 路径允许包含空格，接收端始终从命令末尾解析帧号。协议帧号使用 Lottie 源码的绝对帧，必须位于 `[ip, op)`；JSON 只在资源路径改变时加载一次，同一资源的后续命令只更新帧号。网页播放器禁用 Lottie 的 autoplay。由于 lottie-web 的 seek 参数相对 `ip`，前端执行 `goToAndStop(frame - ip, true)`，最终渲染的仍是协议指定的绝对帧。Agent/BVH 当前帧是唯一时间权威，JSON 自带帧率不会使表情自行跑离动作。

切换到另一个 Lottie JSON 时，后端递增 `expression.asset_version`，前端销毁旧实例并加载新源码；同一路径逐帧更新只递增 `frame_sequence`，不会重复下载 JSON。`M1U0I1E0` 的 `ip=0`，原有 0–140 同号锁定及第 140 帧保持行为不受绝对帧修正影响。

## B线识别画面

B线画面在 Agent 中完成处理，仿真只转发，不会再次打开摄像头或二次识别：

- 输入为左右镜像，不是上下颠倒的180°旋转；对应Agent配置为 `camera.rotation_degrees=0`、`camera.mirror_horizontal=true`。
- 主用户人脸框中心按 `camera.horizontal_fov_degrees=90` 换算为镜像画面中的方位角和俯仰角；垂直FOV按实际画面宽高与方形像素动态推算。
- YOLO在独立子进程中以默认8 Hz异步运行，单槽队列只保留最新帧；视频预览独立以默认15 Hz更新。
- 红色粗框表示主用户，绿色细框表示其他人物；人脸使用浅色框和中心点。
- 顶部状态同时显示人员、距离、表情、手势、身份以及采集/预览/推理FPS和帧年龄。
- 3D场景中的青色圆球固定在距机器人面部0.65米的方向球面上，仅表示人脸方向，不表示真实人脸深度。
- 人脸关键点、DeepFace、头部方向和Pose的处理顺序与旧 `bombu_live_demo.py` 对齐。
- JPEG质量由 Agent `camera.jpeg_quality` 控制；设 `camera.share_annotated_frames=false` 会停止共享视频。

后端只拉取一次Agent JPEG并缓存，再通过持久MJPEG连接分发给所有浏览器页面，不会为每个页面重复执行识别。Agent响应包含帧序号、帧年龄和过期标记；短暂超时保留最后一帧，浏览器使用0.5至4秒渐进退避重连。

## 资源与安全边界

PNG 和 MP3 路径必须位于 `../动作集`。Lottie JSON 可位于 `../动作集` 或其同级共享根目录 `../邦布面部表情Lottie动画`；其他路径、符号链接越界、错误扩展名和不存在的文件都会被拒绝。Lottie 仍只接受自包含 JSON：后端会校验大小、画布、帧率、`ip/op`、命令绝对帧和图层，并拒绝引用外部图片的动画；`.lottie`/dotLottie 容器不在当前协议范围内。资源 HTTP 响应使用固定 MIME 和 `nosniff`。网页只允许发布范围固定的仿真D线触觉状态，以及从 Agent 动作目录返回的合法动作代码；它不能写入决策或触发安全状态。手动动作通过 `/api/action-override` 转发到 Agent，所有动作仍经过同一运动学、限幅与安全输出链路。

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

确认 Agent 使用 `--enable-hardware` 启动，并检查四个ROS2话题是否存在。表情/音频还要求当前动作标签在 `../动作集` 中具有匹配资源。Lottie 联调时可检查 `/api/state` 中 `expression.asset_version` 是否只在资源切换时变化，而 `expression.frame_sequence` 是否随逐帧命令递增。

仿真内置ROS接收看门狗：当Agent API持续有硬件输出，但body/ears话题超过3秒未更新时，
会重建ROS node/executor，并在5秒冷却后允许再次尝试。重建期间3D模型临时使用Agent API
中的七关节目标，`/api/state.target_source`显示为`agent_api_fallback`；ROS恢复后自动切回
`ros2`。`/api/state.ros_receiver`记录累计重启次数和最近原因，`/healthz`只有真实body/ears
ROS输出新鲜时才返回200。

### 按下触摸点但D线没有反应

确认 Agent 带 `--physical-simulation` 启动，两个进程使用相同 `ROS_DOMAIN_ID`，并检查 `/bangboo/simulation/physical_input`。此功能不要求 `--enable-hardware`，但没有该硬件门时只能在Agent决策/API中看到M3反应，模型收不到四个输出topic。

### 画面显示 `cover_camera`

这是旧B线遮挡算法根据亮度、清晰度、肤色比例和连续未检测到人物共同判定的结果。摄像头只拍到墙面或天花板时也可能触发；应先让人物进入画面再判断识别是否异常。

### 主机没有声音

确认 `gst-play-1.0` 可用，且启动时没有使用 `--no-host-audio`。也可以在OUTPUT面板手动开启“网页声音”。
