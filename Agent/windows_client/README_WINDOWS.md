# 邦布 Windows 轻量采集端

此版本保留原客户端的安装和操作方式。本机只采集音频并显示结果；VAD、Paraformer、SeACo、Qwen 和动作决策都运行在云机。

1. 双击 `install.bat` 安装。
2. 建立 SSH 隧道：

   ```powershell
   ssh -N -L 18879:127.0.0.1:8879 root@云机地址
   ```

3. 云机运行：

   ```bash
   cd /root/autodl-tmp/Sitting_Bangboo_Agent
   python Agent/server.py --llm
   ```

4. Windows 双击 `run.bat`。

默认连接 `ws://127.0.0.1:18879/ws/audio`。麦克风不正确时运行 `.venv\Scripts\python -m sounddevice`，将设备编号填入 `client_config.json`。
