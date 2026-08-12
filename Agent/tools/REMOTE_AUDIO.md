# Orin直连以太网音频C线

Orin在本机完成16 kHz录音、Silero VAD、Paraformer在线识别、SeACo热词终判和
BGE语义分类。网络上只发送结构化识别状态，不发送原始PCM。

## 网络与Token

- Orin：`192.168.50.1/24`
- 树莓派：`192.168.50.2/24`
- 语音接收端：`http://192.168.50.2:8879/api/v1/perception/audio`
- 两端Token文件：`~/.config/bangboo/audio.env`，目录权限0700、文件权限0600

Token文件内容：

```bash
BANGBOO_AUDIO_TOKEN=使用密码学安全的独立随机Token
```

不得把Token写入仓库、日志或命令行参数。语音链路不使用本机18766端口，也不建立
SSH语音隧道。

## 树莓派配置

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
retired_session_cache = 8
```

启动完整Agent并启用远端C线接收器：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent/Agent
./start.sh --no-camera
```

生产环境应通过systemd的 `EnvironmentFile=/home/onana/.config/bangboo/audio.env`
注入Token。`start.sh` 也会从该默认路径读取Token。

## 验证

```bash
curl -sS http://192.168.50.2:8879/healthz | python3 -m json.tool
python3 -m json.tool \
  /home/onana/Desktop/Sitting_Bangboo_Agent/Agent/runtime/remote_audio_snapshot.json
ss -ltnp | grep '192.168.50.2:8879'
```

快照应包含识别 `state`、累计 `event_counters`，以及
`meta.transport="ethernet_http"`、`meta.source="orin"`。Coordinator用树莓派本机的
单调时钟判断1秒TTL；断网后旧状态会过期，Orin恢复连接后发送的最新状态会自动重新进入
C线。

仓库中的 `remote_audio_client.py` 仅保留为兼容性诊断客户端，其默认地址也已改为直连
8879；生产Orin应使用集成的 `RemoteAudioSender`。
