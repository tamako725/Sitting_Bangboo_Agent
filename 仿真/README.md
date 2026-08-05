# Bangboo ROS2 实际输出网页仿真

本目录是独立的机器人输出测试仿真，用于检查 Agent 新加入的动作、表情和音频包是否能够完成整条输出链。它不执行识别算法、不选择动作；仅在显式启用 Agent `--physical-simulation` 时，通过独立ROS2 topic提供模型触摸点测试输入。

仿真代码、URDF、8个STL网格、网页前端和Python后端均位于本目录，不引用旧 `Bangboo_Rule_Based_Agent-Head_with_sim`。相邻的 `../Agent` 通过ROS2和只读HTTP接口提供运行数据；`../动作集` 与同级 `../邦布面部表情Lottie动画` 只作为表情、音频和共享 Lottie 源码的只读资源，仿真不会向其中写入文件。

## 数据来源与页面表现

| 内容 | 来源 | 页面表现 |
|---|---|---|
| 头部3电机 | ROS2 `/body_control/target` | 模型 pitch/roll/yaw |
| 双耳4电机 | ROS2 `/ear_servo/target` | 左右耳 pitch/roll |
| 动态表情 | ROS2 `/esp32/display_command` | PNG 或逐帧 Lottie 面屏贴图和 OUTPUT 预览 |
| 双眼注视 | ROS2 `/esp32/gaze_command` | 在 Lottie 与3D模型面屏中平移常态左右眼 |
| 音频 | ROS2 `/esp32/speaker_command` | 主机扬声器播放；可选浏览器播放 |
| B线识别画面 | Agent `/api/v1/vision-frame` | 左右镜像后的识别标注画面 |
| 人脸方向参考 | Agent B线 `face_target_screen` + `output.face_tracking.target_point_robot_base_m` | 蓝球与头部逆解共用同一个机器人基座三维目标；0.15秒平滑，丢脸0.5秒后隐藏 |
| B/C/D感知状态 | Agent `/api/v1/perception` | 视觉、ASR、声音电平和线路健康度 |
| 决策状态 | Agent `/api/v1/decision` | M与原因、E/U/I分维度来源、刺激、身份调制、候选及最终动作 |
| 输出状态 | Agent `/api/v1/output` | BVH阶段、7轴目标、表情、注视偏移和音频路径 |
| D线抚摸输入 | ROS2 `/bangboo/simulation/physical_input` | 10个模型热点；头顶、后脑勺、肚子含力度；六轴IMU固定为零 |

只有使用 `--enable-hardware` 启动 Agent 时，五个ROS2输出话题才会发布。该参数同时允许真实硬件订阅者接收命令，因此联调前应确认机械空间和急停状态，或确保实体电机、耳朵及ESP32接收节点未连接。

## 目录组成

- `src/simulation_server.py`：五个ROS2输出topic订阅、D线触摸topic发布、Agent只读API代理、JPEG单帧缓存、表情/注视/音频校验和结束接口。
- `src/main.js`：五个监控面板、3D触摸热点、20 Hz 状态轮询、10 FPS视频单帧拉取、浏览器音频和结束按钮。
- `src/expression-display.js`：兼容 PNG 的 Lottie Canvas 加载、逐帧定位和预览渲染。
- `expression.html`、`src/expression-page.js`：只显示实时表情的全屏入口，复用同一个逐帧 Lottie/gaze 渲染器。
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

启动脚本会自动加载ROS Jazzy，并且只自动打开纯净表情页面 <http://127.0.0.1:8890/expression.html>；监控主页 <http://127.0.0.1:8890/> 仍可手动访问。系统 `gst-play-1.0` 同时播放Agent下发的MP3。
纯净表情页面没有按钮、文字、边框或监控信息，只通过 `/api/state` 和 `/api/expression` 同步当前后端表情帧与 gaze。表情保持原始 `640×262` 比例等比放大到浏览器视口，剩余区域使用黑色补边，不会裁切或拉伸。
启动脚本固定使用 `/usr/bin/python3`，避免 Conda Python 与 ROS Jazzy 的 `rclpy`
二进制版本不一致。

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

- **B线**：唯一的视频窗口，显示Agent共享的标注JPEG、视觉字段，以及脱敏身份标签、友好度、熟悉度、注册状态和档案版本；不显示人脸特征、session或内部用户ID。
- **C线**：显示ASR文本、语音情绪、语义意图、VAD/声音电平及线路状态。
- **D线**：显示屏作为正脸/脑袋前部，另有左右侧脸、头顶、后脑勺、肚子、左右屁股和左右手，共10个按钮及同位置3D热点。头顶、后脑勺和肚子使用0–1力度滑杆；其他位置仅提供区域与持续时间。按住期间每100毫秒发送心跳，后端超过0.5秒未收到时自动释放。`M3U0I0E0` 中，后脑勺和左右屁股播放后摸变体，其他触摸点播放前摸变体。
- M3位置响应以触摸点所在侧为准：接受/享受动作主要通过头部横滚向左右脸、手或屁股所在侧倾靠，只伴随少量转头；不适/回避/慌张动作则横向倾离该侧，`M3U1I1E0`先躲再靠近。松手后保留最后触摸侧直到M3结束，位置切换使用0.25秒平滑。
- **DECISION**：显示B/C/D与身份判定证据、感知序号、M判定原因、身份友好度调制、E/U/I数值及分维度氛围/事件来源、本帧刺激、候选动作和最终动作；不重复显示视频。
- **OUTPUT**：显示7电机输出、动作播放阶段、带人脸注视偏移的动态表情和音频状态。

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

双眼注视使用独立的 `/esp32/gaze_command`，不会改变上述显示命令的兼容格式：

```text
gaze <left_x> <left_y> <right_x> <right_y>
```

四个值都是最终 `640×262` 面屏画布上的像素偏移，X向右为正、Y向下为正；左右眼水平范围分别为 `[-48, 48]`，垂直范围分别为 `[-22, 22]`。Agent的人脸锁定可以使用完整范围；全部8个M1以及 `M2U1I0E1` 的头部追脸窗口已经扩大，但瞳孔没有同步改成全程锁脸：瞳孔在人脸窗口外继续跟随原动画头部方向，通常只使用水平±18、垂直±10像素。已建立的角向锚点在人脸框丢失后仍会保持，包含瞳孔人脸窗口的动作继续朝向该锚点；其余时段仍按既有原动画注视规则执行。有限越界值会被限幅，字段缺失、多余字段和 `NaN/Inf` 会整条拒绝。Agent当前让两眼同向移动，但接收端和 `/api/state.expression.gaze` 始终保留四个独立字段。

网页渲染器按原Lottie由底到顶的图层顺序合成，只平移顶层精确名为 `常态左眼`、`常态右眼` 的通道；闭眼、睡觉、开心弯眼、晕眩叉眼等其他图层不动。偏移在Lottie缩放到最终画布后应用，因此单位始终是面屏像素。9个观察动作的头部窗口已扩大：6个动作全动作100%绝对追脸；温和找人保留开头反向搜索；两个害羞动作保留刻意移开。其余有限锁脸窗口仍在原边界前后各扩展12帧（约0.5秒）。Agent把人脸框中心射线叠加到相机采集时刻的最终命令头姿，得到机器人基座角向锚点；丢脸后无限保持该锚点，重新捕获时再更新，安全停止立即清空。由于没有编码器、深度和整机世界位姿，这不是房间坐标中的三维固定点。人脸角度在输出层使用0.45秒临界阻尼、yaw 45°/s和pitch 30°/s行为限速及0.8°死区，换人和重新捕获都平滑转向；目标角域仍为yaw ±25°、pitch ±22°。全部头部来源汇合后还会经过180°/s三轴合成硬限制，仿真展示的是该限制后的`targets`，但网页插值不能替代实体驱动限速验证。瞳孔继续使用原逐动作人脸窗口，没有随头部扩窗；Agent在环境方向、人脸锁定和正常回中之间使用0.18秒指数输出滤波，网页与实体接收端直接渲染收到的连续坐标，不应再次叠加常规平滑。安全停止和接收超时仍立即归中。Agent以30 Hz持续发送当前值和归中零值；仿真超过0.25秒未收到合法 gaze 命令时仅将眼睛归中，同时保留最后payload、计数和错误诊断。实体接收端应实现相同限幅和超时规则。

## B线识别画面

B线画面在 Agent 中完成处理，仿真只转发，不会再次打开摄像头或二次识别：

- 输入为左右镜像，不是上下颠倒的180°旋转；对应Agent配置为 `camera.rotation_degrees=0`、`camera.mirror_horizontal=true`。
- 主用户人脸框中心按 `camera.horizontal_fov_degrees=90` 换算为方位角和俯仰角；跟随目标的水平方向已反转（镜像画面右侧输出负方位角，左侧输出正方位角），垂直FOV按实际画面宽高与方形像素动态推算。
- YOLO在独立子进程中异步运行，单槽队列只保留最新帧；检测框可能相对当前画面有少量异步延迟。
- 红色粗框表示主用户，绿色细框表示其他人物；人脸使用浅色框和中心点。
- 顶部三行依次显示人员/主用户、距离/手势、表情/对视/水平目标。
- 3D场景中的青色圆球优先读取Agent已解算的 `target_point_robot_base_m`，与头部控制器共用同一坐标系和目标点；兼容旧Agent时才退回原始角度换算。目标距离仍固定为0.65米，不表示真实人脸深度。
- 当前笔记本摄像头使用 `fixed_robot_base`：相机射线不再重复叠加采集时的头部姿态；Agent反解pitch/yaw，使面屏上边中点的法线穿过蓝球。日后将摄像头安装在头部时，配置切换为 `head_mounted_screen`。
- 机器人是否真正转向该圆球由Agent `output.face_tracking`逐动作策略决定；9个观察动作均已追脸，其中6个全动作锁定，反向搜索和害羞移开仍保留。`M4U0I0E1` 普通待机全程实时追脸，`M4U1I0E1` 不安待机周期看人和轻微移开。睡觉、厌倦休息、回避和不适动作继续保持原BVH；这些时段蓝球可见但法线不会强制对准。
- `output.face_tracking` 还输出 `target_solution_reachable`、pitch/yaw限位状态、`target_solution_error_degrees` 和当前 `screen_aim_error_degrees`，可用于区分目标不可达、动作策略关闭与几何解算偏差。
- 人脸关键点、DeepFace、头部方向和Pose的处理顺序与旧 `bombu_live_demo.py` 对齐。
- JPEG质量由 Agent `camera.jpeg_quality` 控制；设 `camera.share_annotated_frames=false` 会停止共享视频。

后端只拉取一次Agent JPEG并缓存；每个浏览器以10 FPS顺序请求缓存单帧，解码到可复用Canvas后立即关闭`ImageBitmap`。页面不再建立持久MJPEG连接，避免Chrome为连续帧累积共享内存文件描述符；这也不会为每个页面重复执行识别。

## 资源与安全边界

PNG 和 MP3 路径必须位于 `../动作集`。Lottie JSON 可位于 `../动作集` 或其同级共享根目录 `../邦布面部表情Lottie动画`；其他路径、符号链接越界、错误扩展名和不存在的文件都会被拒绝。Lottie 仍只接受自包含 JSON：后端会校验大小、画布、帧率、`ip/op`、命令绝对帧和图层，并拒绝引用外部图片的动画；`.lottie`/dotLottie 容器不在当前协议范围内。Gaze命令只接受四个有限数值并再次限幅。资源 HTTP 响应使用固定 MIME 和 `nosniff`。网页仅发布范围固定的仿真D线触觉状态，不能选择动作、写入决策或触发安全状态，所有反应仍经过 Agent 的 M3 决策与输出链路。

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

确认 Agent 使用 `--enable-hardware` 启动，并检查五个ROS2输出话题是否存在。表情/音频还要求当前动作标签在 `../动作集` 中具有匹配资源。Lottie 联调时可检查 `/api/state` 中 `expression.asset_version` 是否只在资源切换时变化、`expression.frame_sequence` 是否随逐帧命令递增，以及 `channels.gaze.fresh` 与 `expression.gaze` 是否持续更新。

仿真内置ROS接收看门狗：当Agent API持续有硬件输出，但body/ears话题超过3秒未更新时，
会重建ROS node/executor，并在5秒冷却后允许再次尝试。重建期间3D模型临时使用Agent API
中的七关节目标，`/api/state.target_source`显示为`agent_api_fallback`；ROS恢复后自动切回
`ros2`。`/api/state.ros_receiver`记录累计重启次数和最近原因，`/healthz`只有真实body/ears
ROS输出新鲜时才返回200。

### 按下触摸点但D线没有反应

确认 Agent 带 `--physical-simulation` 启动，两个进程使用相同 `ROS_DOMAIN_ID`，并检查 `/bangboo/simulation/physical_input`。此功能不要求 `--enable-hardware`，但没有该硬件门时只能在Agent决策/API中看到M3反应，模型收不到五个输出topic。

### 画面显示 `cover_camera`

这是旧B线遮挡算法根据亮度、清晰度、肤色比例和连续未检测到人物共同判定的结果。摄像头只拍到墙面或天花板时也可能触发；应先让人物进入画面再判断识别是否异常。

### 主机没有声音

确认 `gst-play-1.0` 可用，且启动时没有使用 `--no-host-audio`。也可以在OUTPUT面板手动开启“网页声音”。
