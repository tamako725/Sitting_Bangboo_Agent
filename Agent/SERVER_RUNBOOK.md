# SBA 运行手册

## 模式选择

- 单人格：6006与6008的`--character`必须相同，可选`eous`、`06`、`18`。
- 三人格对比：6008增加`--compare-characters`；只调用一次4B，Windows同时显示01、06、18。
- 切换模式或人格只需重启6008；若单人格模式下6006的人格参数不同，再同时重启6006。

## 云机终端 1：Qwen3-VL-4B（FP8）

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
/root/miniconda3/bin/vllm serve \
  /root/autodl-tmp/models/Qwen/Qwen3-VL-4B-Instruct-FP8 \
  --served-model-name qwen3-vl-4b-instruct \
  --host 127.0.0.1 \
  --port 8001 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.55
```

这是官方预量化FP8权重；vLLM会从模型配置自动识别`quantization=fp8`，无需再添加`--quantization`。不要添加`--enforce-eager`；当前配置使用Flash Attention、FlashInfer和CUDA Graph降低稳定推理延迟。

若FP8出现兼容性或精度问题，停止8001服务后使用原BF16权重回滚：

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
/root/miniconda3/bin/vllm serve \
  /root/autodl-tmp/models/Qwen/Qwen3-VL-4B-Instruct \
  --served-model-name qwen3-vl-4b-instruct \
  --host 127.0.0.1 \
  --port 8001 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.55
```

## 云机终端 2：音频/VAD/ASR

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
PYTHONPATH=src python server.py --host 0.0.0.0 --character eous
```

测试06或18时，将上述`eous`分别替换为`06`或`18`。

## 云机终端 3：视觉/融合决策

### 单人格

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character eous
```

视觉服务启动后应打印`[vision-affinity]`。默认将全部MediaPipe/XNNPACK/YOLO原生线程限制在自动选择的8个CPU核；需要调整时使用：

```bash
BANGBOO_VISION_CPU_CORES=8 PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character eous
```

测试06或18时，将上述`eous`分别替换为`06`或`18`，并与6006保持一致。

默认每次实际调用 4B 时附带一张客户端原始帧（仅内存、不落盘）。要临时回退到纯结构化文本：

```bash
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character eous --no-llm-image
```

### 三人格同输入对比

6006保持正常运行，只将6008启动为：

```bash
cd /root/autodl-tmp/Sitting_Bangboo_Agent/Agent
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character eous --compare-characters
```

该模式：

- 摄像头帧只上传一次。
- YOLO、人脸、手势和情绪只处理一次。
- 4B图像语义只推理一次。
- 01、06、18分别维护独立会话、历史和动态人格状态。
- Windows UI并排显示三套决策。
- 不同时执行三个实体动作。
- 不新增图片下行或实时画面回传。

对比模式临时回退为纯结构化输入：

```bash
PYTHONPATH=src python vision_server.py --host 0.0.0.0 --llm --character eous --compare-characters --no-llm-image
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

三人格对比需要使用最新版：

```text
windows_client\bombu_windows_client.py
```

连接成功后，UI应显示“01／伊埃斯、06、18同输入并排对比”。若仍只有单人格动作区，检查6008是否带有`--compare-characters`并确认客户端文件已经覆盖。

## 云机：健康检查

```bash
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:6006/healthz
curl -fsS http://127.0.0.1:6008/healthz
```

三人格对比时，6008健康检查应包含：

```json
{"compare_characters": true}
```

查看最近一次三人格结果：

```bash
curl -fsS http://127.0.0.1:6008/api/v1/state | python -m json.tool
```

结果中的`character_comparison.characters`应同时包含`eous`、`06`和`18`。

## 停止

```text
在三个云机终端分别按 Ctrl+C。
在 Windows SSH 隧道窗口按 Ctrl+C。
```
