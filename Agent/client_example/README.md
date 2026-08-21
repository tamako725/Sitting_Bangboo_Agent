# Windows 测试 Client

此目录只提供测试 UI，不包含 Agent 决策逻辑。

1. 在 Windows PowerShell 建立隧道：

   ```powershell
   ssh -N -L 18879:127.0.0.1:8879 root@你的云机地址
   ```

2. 在云机仓库中启动测试 Server：

   ```bash
   cd /root/autodl-tmp/Sitting_Bangboo_Agent
   python Agent/server.py
   ```

   如需调用已经启动的 Qwen 服务，加上 `--llm`。

3. 把整个 `client_example` 复制到 Windows，在其中运行：

   ```powershell
   py client.py
   ```

4. 浏览器打开 `http://127.0.0.1:8766`。

网页固定连接本机隧道端口 `18879`。关闭网页服务用 `Ctrl+C`；关闭 SSH 窗口即可断开隧道。
