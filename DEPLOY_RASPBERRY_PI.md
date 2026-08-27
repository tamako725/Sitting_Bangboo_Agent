# 树莓派 ROS 2 / 真机 / 网页仿真部署

当前目录是 `MrMytheo_agent` 分支的统一部署目录。旧桌面 ROS 工作区保留不动，后续使用本目录中的 `ROS/`、`Agent/` 和 `仿真/`。

## 启动

### 开机自动启动

一次性安装系统服务（默认只安装并启用，不会立即驱动实体电机）：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo ./deploy/install_boot_autostart.sh
```

以后树莓派开机会先通过 `bangboo-can0.service` 配置CANable2和`can0`，然后运行
无动作预检；预检通过后，`bangboo-autostart.service` 调用
`./start_all.sh hardware`，由现有启动状态机完成DM三轴、耳朵回中和完整项目自检。
任何阶段失败都会写入journal；完整启动失败时项目会安全停止并由systemd延时重试。

`bangboo-can0.service`会解析CANable所在USB主控IRQ。树莓派5/RP1的该xHCI
IRQ实际固定在CPU0且拒绝用户迁移，因此`slcand`跟随CPU0并设为FIFO 75。
完整项目把普通进程限制在CPU1–3，仅DM的CAN接收/发送线程进入CPU0，
优先级分别为FIFO 80/79。DM进程同时锁定
当前和未来内存并预触实时线程栈页。任一实时条件未通过审计时，
`start_all.sh hardware`会在Agent和真机动作开始前拒绝继续。

```bash
systemctl status bangboo-can0.service bangboo-autostart.service --no-pager
journalctl -u bangboo-can0.service -u bangboo-autostart.service -b --no-pager
sudo systemctl stop bangboo-autostart.service
```

安装后如需不重启而立即运行实体项目，确保机械空间和急停安全，再执行：

```bash
sudo systemctl start bangboo-autostart.service
```

安全联调（默认，不启动电机节点）：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh
```

该模式默认同时启动 CSI 摄像头、远程语音 C 线接收、D 线网页触摸、Agent、API
和网页仿真，不向实体电机下发动作。远程语音 Token 会从
`~/.config/bangboo/audio.env` 自动加载（如果当前环境尚未显式设置）。

真机模式（要求 `can0` 已经是UP；会启动三个CAN机身电机和四个串口耳朵舵机）：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh hardware
```

真机模式不再接受网页触摸按钮作为 D 线输入，改为读取树莓派 BCM GPIO 触觉接口；
头部右侧接GPIO27并映射为网页右侧脸 `cheek_right`；头部左侧GPIO6映射为网页左侧脸 `cheek_left`。两者使用内部上拉、低电平有效。网页服务仍负责表情显示
和状态查看，但网页触摸不会触发真机动作。

Agent 不再通过 `bangboo-agent.service` 登录自启动。整套进程统一由
`./start_all.sh hardware` 启动、由 `./stop_all.sh` 关闭；启动脚本也会主动停用遗留的
Agent 用户服务，避免单实例模式冲突。Pi 到 Orin 的视频推流服务保持独立运行。
真机 ROS 节点启动前，脚本会预先启动 ROS 2 discovery daemon；自检节点查询允许最多
5 秒响应，避免 daemon 冷启动时反复被原来的 1 秒超时终止。

当前部署不会启动本地 `camera_node` 或 `esp32_serial_node`。CSI摄像头由
`bangboo-video-stream.service` 独占并推送到Orin，网页B线区域从Orin
`http://192.168.50.1:8878`读取推理画面。完整的直连网卡、视频UDP、视觉SSH隧道、
语音HTTP、Token、CAN0、启动和关闭命令见根目录 [README.md](README.md)。

远程电脑访问 `http://树莓派IP:8890`。本机当前地址可用 `hostname -I` 查看。

## 关闭

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./stop_all.sh
```

关闭脚本会停止本项目的 ROS、Agent 和网页子进程，并在正常退出失败时有界等待后强制结束；不会修改系统级 `can0` 设置。如果机器上仍保留旧 `bangboo-agent.service`，关闭脚本也会停止它，但不会重新启用它。

## 日志

运行日志位于 `runtime/logs/`：

- `ros.log`：真机ROS驱动
- `agent.log`：感知、决策和 ROS 输出
- `simulation.log`：网页仿真及摄像头转发
- `can-realtime-transport.log`：CANable USB IRQ和SLCAN实时配置
- `can-realtime-protection.log`：DM CAN线程优先级、CPU亲和性和内存锁定审计

## 接口

- Pi到Orin视频：H.264/MPEG-TS/UDP `192.168.50.1:5000`
- Orin视觉结果：经SSH转发POST到Pi `127.0.0.1:8878/api/v1/perception/vision`
- Orin语音结果：直连POST到Pi `192.168.50.2:8879/api/v1/perception/audio`
- 机身目标：`/body_control/target` (`std_msgs/msg/String`，yaw roll pitch，弧度)
- 耳朵目标：`/ear_servo/target` (`std_msgs/msg/String`，四轴角度 + 过渡秒数)
- 表情：`/esp32/display_command`
- 声音：`/esp32/speaker_command`
- Agent API：`127.0.0.1:8878`
- 仿真网页：`0.0.0.0:8890`
- 头部右侧触觉：BCM GPIO27（物理针脚13，映射 `cheek_right`，内部上拉、低电平有效）
