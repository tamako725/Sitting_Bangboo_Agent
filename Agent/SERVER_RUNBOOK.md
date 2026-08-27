# SBA 运行手册

## 云机终端 1：Qwen3-VL-4B

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
/root/miniconda3/bin/vllm serve \
  /root/autodl-tmp/models/Qwen/Qwen3-VL-4B-Instruct \
  --served-model-name qwen3-vl-4b-instruct \
  --host 127.0.0.1 \
  --port 8001 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager
```

## 云机终端 2：音频/VAD/ASR

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
PYTHONPATH=src python server.py --host 0.0.0.0
```

## 云机终端 3：视觉/融合决策

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm
```

默认每次实际调用 4B 时附带一张客户端原始帧（仅内存、不落盘）。要临时回退到纯结构化文本：

```bash
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --no-llm-image
```

## Windows PowerShell：SSH 隧道

```powershell
ssh -N -L 6006:127.0.0.1:6006 -L 6008:127.0.0.1:6008 root@云机地址
```

## Windows PowerShell：首次安装

```powershell
cd windows_client
.\install.bat
```

## Windows PowerShell：启动客户端

```powershell
cd windows_client
.\run.bat
```

## 云机：健康检查

```bash
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:6006/healthz
curl -fsS http://127.0.0.1:6008/healthz
```

## 停止

```text
在三个云机终端分别按 Ctrl+C。
在 Windows SSH 隧道窗口按 Ctrl+C。
```
