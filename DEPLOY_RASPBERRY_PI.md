# 树莓派 ROS 2 / 真机 / 网页仿真部署

当前目录是 `MrMytheo_agent` 分支的统一部署目录。旧桌面 ROS 工作区保留不动，后续使用本目录中的 `ROS/`、`Agent/` 和 `仿真/`。

## 启动

安全联调（默认，不启动电机节点）：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh
```

该模式默认同时启动 CSI 摄像头、远程语音 C 线接收、D 线网页触摸、Agent、API
和网页仿真，不向实体电机下发动作。远程语音 Token 会从
`~/.config/bangboo/audio.env` 自动加载（如果当前环境尚未显式设置）。

真机模式（要求 `can0` 已经是 UP；会启动三个电机、耳朵 CAN 和 ESP32）：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh hardware
```

远程电脑访问 `http://树莓派IP:8890`。本机当前地址可用 `hostname -I` 查看。网页中的 B 线区域显示 CSI 摄像头经 `/camera/image_raw`、Agent 标注和网页转发后的 JPEG 画面。

## 关闭

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./stop_all.sh
```

关闭脚本会停止本项目的 ROS、Agent 和网页子进程，并在正常退出失败时有界等待后强制结束；不会修改系统级 `can0` 设置。

## 日志

运行日志位于 `runtime/logs/`：

- `ros.log`：CSI 摄像头和真机 ROS 驱动
- `agent.log`：感知、决策和 ROS 输出
- `simulation.log`：网页仿真及摄像头转发

## 接口

- CSI 输入：`/camera/image_raw` (`sensor_msgs/msg/Image`)
- 机身目标：`/body_control/target` (`std_msgs/msg/String`，yaw roll pitch，弧度)
- 耳朵目标：`/ear_servo/target` (`std_msgs/msg/String`，四轴角度 + 过渡秒数)
- 表情：`/esp32/display_command`
- 声音：`/esp32/speaker_command`
- Agent API：`0.0.0.0:8878`
- 仿真网页：`0.0.0.0:8890`
