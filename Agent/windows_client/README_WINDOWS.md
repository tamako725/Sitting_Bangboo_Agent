# 邦布 Windows 轻量采集端

此版本本机只采集摄像头和麦克风并显示结果；视觉模型、VAD、Paraformer、SeACo、Qwen 和动作决策都运行在云机。音频与视觉分属两个云端进程，避免视觉推理阻塞 VAD/ASR。

1. 双击 `install.bat` 安装。
2. 建立 SSH 隧道：

   ```powershell
   ssh -N -L 6006:127.0.0.1:6006 -L 6008:127.0.0.1:6008 root@云机地址
   ```

3. 云机运行：

   ```bash
   # 终端0：4B 使用 base 环境的 vLLM 0.11，27B 的独立环境不适用
   /root/miniconda3/bin/vllm serve \
     /root/autodl-tmp/models/Qwen/Qwen3-VL-4B-Instruct \
     --served-model-name qwen3-vl-4b-instruct \
     --host 127.0.0.1 --port 8001 --dtype bfloat16 \
     --max-model-len 8192 --gpu-memory-utilization 0.55 --enforce-eager

   cd /root/autodl-tmp/Sitting_Bangboo_Agent
   # 终端1：独立音频/VAD/ASR
   python Agent/server.py

   # 终端2：独立视觉与 B/C 融合决策
   python Agent/vision_server.py --llm
   ```

4. Windows 双击 `run.bat`。

默认音频连接 `ws://127.0.0.1:6006/ws/audio`，视觉连接 `ws://127.0.0.1:6008/ws/vision`。麦克风不正确时运行 `.venv\Scripts\python -m sounddevice`，将设备编号填入 `client_config.json`。摄像头可用 `camera_device`选择，默认为 `0`。
