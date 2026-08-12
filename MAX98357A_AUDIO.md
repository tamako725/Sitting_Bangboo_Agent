# MAX98357A 独占音频与 DMA 自动恢复

本项目的真机音频由 `raspi_audio_node` 独占 MAX98357A。网页仿真和
`esp32_serial_node` 在真机模式下不会再打开声卡或向 ESP32 发送扬声器 PCM。

## 1. 启动配置和接线

确认接线：

```text
BCLK    -> GPIO18
LRCLK   -> GPIO19
DIN     -> GPIO21
SD_MODE -> GPIO17
```

本机已经确认 `SD_MODE` 连接 GPIO17。在 `/boot/firmware/config.txt` 中只保留：

```ini
dtparam=audio=off
dtoverlay=max98357a,sdmode-pin=17
```

不要同时启用 `hifiberry-dac` 或其他 `simple-audio-card` overlay，也不要让应用
直接控制 GPIO17。原来使用 GPIO17 的头部右侧触觉传感器已经迁移到BCM GPIO27，
并映射为网页右侧脸 `cheek_right`；真机启动时由Agent的GPIO后端读取。

修改并重启后运行：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo ./deploy/configure_max98357a_boot.sh
sudo reboot

# 重启后
./deploy/check_max98357a.sh
aplay -l
aplay -L
```

程序固定使用 `hw:CARD=MAX98357A,DEV=0`，不使用易变的 `hw:0,0`。

## 2. 构建与安装 systemd 服务

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent/ROS
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select bangboo_body

cd ..
sudo ./deploy/install_audio_service.sh onana
```

安装器会：

- 只让 WirePlumber 忽略 `alsa_card.platform-soc_sound`，HDMI 和 USB 音频不受影响；
- 安装独立的 `bangboo-audio.service`，启用 5 秒 watchdog 和失败自动重启；
- 安装受限的驱动重绑助手。助手从 MAX98357A 自身的 sysfs 链接动态发现
  platform device/driver，不硬编码驱动名，也不会重置同时承载 SPI 的整个 RP1 DMA
  控制器。

服务管理：

```bash
sudo systemctl restart bangboo-audio.service
systemctl status bangboo-audio.service
journalctl -u bangboo-audio.service -f
```

如果不安装 systemd 服务，`./start_all.sh hardware` 会随硬件 launch 启动同一节点并
由 ROS launch 做失败重启；检测到 systemd 服务已运行时，它不会再启动第二个实例。

## 3. 播放与观测

```bash
ros2 topic pub --once /esp32/speaker_command std_msgs/msg/String \
  "{data: 'play /absolute/path/to/audio.mp3'}"

ros2 topic pub --once /esp32/speaker_command std_msgs/msg/String \
  "{data: 'stop'}"

ros2 topic echo /bangboo/audio_status
```

播放队列是 latest-wins：新命令会终止旧解码进程组并清空尚未写入的 PCM。节点以
16 kHz、S16_LE、双声道、20ms period 和约 200ms ALSA buffer 工作；空闲时持续写
静音，避免每段语音之间反复停止 I2S DMA。

恢复顺序如下：

1. `EPIPE`/`ESTRPIPE` 每块最多执行一次 `snd_pcm_recover()` 和 `prepare()`；
2. 500ms 没有写入进度时 `drop/close`，等待 50ms 后完整重开 PCM，并最多从头重播一次；
3. 10 秒内三次重开失败时，只重绑 MAX98357A 对应的 platform driver；仍失败则节点以
   非零状态退出，由 systemd 重启并关闭整个解码进程组。

状态日志包含 `xrun_count`、`soft_recovery_count`、`pcm_reopen_count`、
`service_restart_count`、`driver_rebind_count` 和 `last_alsa_error`。

## 4. 验收

在摄像头、ROS、网页和电机通信同时运行时循环不同长度的语音至少 8 小时。重点检查：

- underrun 能自动恢复；
- 无写入进度在 500ms 左右被发现；
- 2 秒内恢复播放且不播放用户态旧缓存；
- 全程不出现第二个 MAX98357A ALSA 持有者；
- `journalctl -k` 不再持续出现 `dma2chan2 failed to stop` / `non-idle`；
- 不需要重启树莓派。
