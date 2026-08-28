# Orin 与树莓派独立语音回传（直连网线）

## 1. 最终链路

```text
Orin 麦克风
  -> arecord 48 kHz 双声道取左声道并重采样为 16 kHz 单声道
  -> Silero VAD / 语句切分
  -> 本地 Paraformer 在线识别 + SeACo 热词终判 + BGE 语义分类
  -> RemoteAudioSender（非阻塞、只保留最新状态）
  -> 直连以太网 HTTP POST
  -> 树莓派 192.168.50.2:8879/api/v1/perception/audio
  -> RemoteAudioReceiver
  -> Agent C 线 audio_queue
  -> 树莓派决策、关键词和动作逻辑
```

只传输结构化识别状态，不传原始 PCM。语音端口固定为 TCP `8879`；不再使用
本机 `18766` 端口或 SSH 语音隧道。断网时发送线程重试，但不会阻塞录音、VAD
或本地 ASR。

## 2. 直连网卡

建议固定地址：Orin `192.168.50.1/24`，树莓派 `192.168.50.2/24`，此连接不设
默认网关。先用 `ip -br link` 确认两端实际网卡名；以下树莓派示例假设为
`eth0`，Orin 当前网卡为 `enP8p1s0`。

NetworkManager 配置（若连接已存在，使用 `nmcli connection modify` 修改对应名称）：

```bash
# Orin
sudo nmcli connection add type ethernet ifname enP8p1s0 con-name bangboo-direct \
  ipv4.method manual ipv4.addresses 192.168.50.1/24 ipv4.never-default yes \
  ipv6.method disabled
sudo nmcli connection up bangboo-direct

# 树莓派
sudo nmcli connection add type ethernet ifname eth0 con-name bangboo-direct \
  ipv4.method manual ipv4.addresses 192.168.50.2/24 ipv4.never-default yes \
  ipv6.method disabled
sudo nmcli connection up bangboo-direct
```

验证：

```bash
# Orin
ping -c 3 192.168.50.2

# 树莓派
ping -c 3 192.168.50.1
```

## 3. 两端 Token

在两端各创建权限为 `600` 的文件，内容完全相同：

```bash
install -d -m 700 /home/onana/.config/bangboo
install -m 600 /dev/null /home/onana/.config/bangboo/audio.env
```

`audio.env` 内容：

```bash
BANGBOO_AUDIO_TOKEN=使用密码学安全的独立随机Token
```

Token 不要写入仓库、命令行历史或日志。

## 4. 树莓派接收端配置

树莓派必须具有同一版本的 Agent 代码。编辑树莓派
`Agent/config/agent.toml`：

```toml
[audio_input]
enabled = false

[remote_audio_output]
enabled = false

[remote_audio_input]
enabled = true
host = "192.168.50.2"
port = 8879
token_env = "BANGBOO_AUDIO_TOKEN"
allowed_source = "orin"
max_body_bytes = 65536
snapshot = "runtime/remote_audio_snapshot.json"
```

`host` 不要改成 `0.0.0.0`。若树莓派启用了 UFW，只允许直连 Orin：

```bash
sudo ufw allow in on eth0 from 192.168.50.1 to 192.168.50.2 port 8879 proto tcp
```

用 systemd user service 托管树莓派 Agent（路径按树莓派实际位置调整）：

```ini
# ~/.config/systemd/user/bangboo-agent.service
[Unit]
Description=Bangboo Raspberry Pi Agent with remote audio receiver
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/onana/Sitting_Bangboo_Agent/Agent
EnvironmentFile=/home/onana/.config/bangboo/audio.env
ExecStart=/home/onana/Sitting_Bangboo_Agent/Agent/start.sh --no-camera
Restart=always
RestartSec=2

[Install]
WantedBy=default.target
```

`--no-camera` 是显式参数，因此会进入完整 Agent 模式并启动远端 C 线接收器；不要
无参数启动，因为本项目无参数默认是 Orin 的本地 audio-only 模式。

```bash
systemctl --user daemon-reload
systemctl --user enable --now bangboo-agent.service
systemctl --user status bangboo-agent.service
ss -ltnp | grep '192.168.50.2:8879'
curl -sS http://192.168.50.2:8879/healthz | python3 -m json.tool
```

如需开机前无人登录也启动：

```bash
sudo loginctl enable-linger onana
```

## 5. Orin 识别与发送配置

Orin `Agent/config/agent.toml`：

```toml
[audio_input]
enabled = true
asr_enabled = true
asr_backend = "paraformer"
asr_online_model = "models/paraformer-online"
asr_hotword_model = "models/seaco-paraformer-hotword"
intent_model = "models/bge-small-zh-v1.5"
asr_device = "cpu"
asr_hotwords = "邦布 伊埃斯"

[remote_audio_output]
enabled = true
endpoint = "http://192.168.50.2:8879/api/v1/perception/audio"
token_env = "BANGBOO_AUDIO_TOKEN"
source = "orin"
publish_fps = 10.0
connect_timeout_seconds = 0.5
request_timeout_seconds = 2.0
retry_seconds = 0.5

[remote_audio_input]
enabled = false
```

启动前检查本地模型。当前仓库若显示 `134` 字节，表示只有 Git LFS 指针，不能
启动新版 Paraformer：

```bash
stat -c '%s %n' \
  Agent/models/paraformer-online/model.pt \
  Agent/models/seaco-paraformer-hotword/model.pt
```

完整文件应分别为 `880716041` 和 `989763045` 字节，官方ModelScope模型ID为
`iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online`和
`iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`。
下载后必须校验LFS指针声明的SHA-256。旧SenseVoice模型仍保留在
`Agent/models/SenseVoiceSmall`，作为显式回退资源，不要删除。

### Orin 开机自启（推荐）

仓库提供 `Agent/deploy/systemd/bangboo-audio.service`。服务启动后会循环检测真实
ALSA 采集设备；未插麦克风时不加载 ASR 模型，检测到 USB/MIC 设备后自动启动
Silero、本地 ASR 和有线发送。麦克风拔出后采集器持续重连，重新插入会自动恢复。

```bash
install -m 644 Agent/deploy/systemd/bangboo-audio.service \
  /home/onana/.config/systemd/user/bangboo-audio.service
systemctl --user daemon-reload
systemctl --user enable --now bangboo-audio.service
```

检查：

```bash
systemctl --user is-enabled bangboo-audio.service
systemctl --user is-active bangboo-audio.service
systemctl --user --no-pager --full status bangboo-audio.service
journalctl --user -fu bangboo-audio.service
curl -sS http://192.168.50.2:8879/healthz | python3 -m json.tool
```

本机独立语音服务另提供只读回环监测端口，可与树莓派已接收结果同时对照：

```bash
curl -sS http://127.0.0.1:8877/healthz | python3 -m json.tool
curl -sS http://127.0.0.1:8877/api/v1/perception/audio | python3 -m json.tool
python3 scripts/monitor_remote_audio_text.py
```

端口`8877`只允许绑定`127.0.0.1`，不会暴露到局域网；`8879`仍是树莓派接收端口。

默认 `audio_input.device="auto"` 会忽略 Jetson APE/ADMAIF 虚拟采集口，优先使用
名称包含 USB 或 MIC 的设备，并转换为稳定的 ALSA card 名，例如
`plughw:CARD=HKMIC,DEV=0`。Token 默认先读取 `BANGBOO_AUDIO_TOKEN`，未设置时读取
`~/.config/bangboo/audio-token`（文件内容仅为 Token，权限应为 `600`）。

现有视觉 Agent 可继续使用 `--no-audio`；独立 `bangboo-audio.service` 不进入完整
Agent 的单实例锁，因此两者可以同时运行。

### 手工启动

仅手工启动独立语音识别与发送：

```bash
cd /home/onana/ONANA/Sitting_Bangboo_Agent/Agent
set -a
source /home/onana/.config/bangboo/audio.env
set +a
./start.sh
```

无参数启动只创建 `line-c-audio`，不会启动视觉、决策、输出或 API。

## 6. 联调验收

先在 Orin 验证端口可达：

```bash
curl -sS --connect-timeout 1 http://192.168.50.2:8879/healthz | \
  python3 -m json.tool
```

再启动 Orin 语音专线并讲话。树莓派应持续更新：

```bash
python3 -m json.tool \
  /home/onana/Sitting_Bangboo_Agent/Agent/runtime/remote_audio_snapshot.json
journalctl --user -fu bangboo-agent.service
```

重点确认：

- `state.asr_status` 最终回到 `ready`，且 `state.asr_text` 有识别文本；
- 最终包包含 `keyword`、`semantic_intent` 和事件计数；
- `meta.transport` 为 `ethernet_http`、`meta.source` 为 `orin`；
- 拔掉网线时 Orin 录音/ASR 继续运行，插回后最新状态自动恢复发送；
- 树莓派监听地址是 `192.168.50.2:8879`，不是所有网卡。

旧的 `bangboo-audio-tunnel.service` 不再需要；若此前启用过，在 Orin 停用它：

```bash
systemctl --user disable --now bangboo-audio-tunnel.service
```
