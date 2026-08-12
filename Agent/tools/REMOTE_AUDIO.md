# 电脑端远程音频C线

电脑只运行麦克风、Silero VAD、SenseVoice和BGE意图分类；树莓派继续执行B/C/D融合、规则决策和机器人输出。

## 1. 获取代码和模型

```bash
git clone <仓库地址> Sitting_Bangboo_Agent
cd Sitting_Bangboo_Agent
git lfs install
git lfs pull --include='Agent/models/SenseVoiceSmall/**,Agent/models/bge-small-zh-v1.5/**'
du -sh Agent/models/SenseVoiceSmall Agent/models/bge-small-zh-v1.5
```

两个目录正常约为897 MB和184 MB；如果模型文件只有一百余字节，说明Git LFS尚未拉取。

## 2. 建立轻量环境

Linux安装系统依赖：

```bash
sudo apt install python3.12-venv portaudio19-dev libsndfile1 ffmpeg
python3.12 -m venv .venv-audio
source .venv-audio/bin/activate
python -m pip install --upgrade pip
pip install -r Agent/tools/remote-audio-requirements.txt
```

列出麦克风设备：

```bash
python Agent/tools/remote_audio_client.py --list-devices
```

## 3. 树莓派启动

在树莓派设置同一个Token并重启Agent：

```bash
export BANGBOO_AUDIO_TOKEN='替换为足够长的随机值'
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./start_all.sh hardware
```

## 4. 电脑建立SSH隧道

```bash
ssh -N \
  -o ServerAliveInterval=10 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -L 18765:127.0.0.1:8878 \
  onana@树莓派IP
```

该终端保持运行。电脑的 `127.0.0.1:18765` 会转发到树莓派Agent API的 `127.0.0.1:8878`。

## 5. 启动电脑C线

新开一个终端：

```bash
cd Sitting_Bangboo_Agent
source .venv-audio/bin/activate
export BANGBOO_AUDIO_TOKEN='与树莓派相同的值'
python Agent/tools/remote_audio_client.py --device 2
```

`--device` 使用设备列表中的编号或名称；不传时使用电脑默认输入设备。其他常用参数：

```text
--endpoint http://127.0.0.1:18765/api/v1/perception/audio
--source laptop
--publish-fps 10
--asr-device cpu
--asr-threads 4
```

每次启动默认生成新的 `session_id`，包内 `sequence` 严格递增。SSH短暂断开时客户端保留最新状态并自动重试，不阻塞麦克风回调。

## 6. 验证

通过隧道读取树莓派感知状态：

```bash
curl -s http://127.0.0.1:18765/api/v1/perception | python -m json.tool
```

确认 `lines.C` 中：

- `available` 为 `true`；
- `stale` 为 `false`；
- `data.meta.source` 为 `laptop`；
- `data.state.recognizer` 为 `remote_silero_sensevoice_bge`；
- 模型加载完成后 `data.state.asr_status` 为 `ready`。

停止电脑客户端或SSH超过1秒后，树莓派会把C线标记为过期，旧语音不会继续参与决策。

## 7. Windows说明

Windows可使用Python 3.12、Git LFS和系统OpenSSH。`sounddevice`直接读取Windows默认麦克风，不需要`arecord`。PowerShell中设置Token：

```powershell
$env:BANGBOO_AUDIO_TOKEN='与树莓派相同的值'
python Agent/tools/remote_audio_client.py --list-devices
python Agent/tools/remote_audio_client.py --device 2
```

机器人功放声音可能被电脑麦克风再次识别。正式部署仍应增加播放期间的ASR抑制或系统回声消除；当前客户端尚未实现声学回声消除。
