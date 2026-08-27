# Qwen3.8-27B-NVFP4 部署说明

## 1. 部署条件

- Linux。
- Python 3.12。
- NVIDIA RTX 5090 32GB。
- 当前验证驱动：580.105.08。
- 模型格式：NVFP4 / ModelOpt。
- 模型磁盘占用：约18GB。
- 模型目录：`/root/autodl-tmp/models/Qwen/Qwen3.8-27B-NVFP4`。
- 独立环境：`/root/autodl-tmp/envs/qwen38_vllm`。
- 服务端口：`8001`。
- OpenAI兼容服务模型名：`qwen3.8-27b`。

建议为27B保留一张基本独占的32GB GPU。模型文件约18GB，但运行时还需要KV Cache、CUDA上下文、推理工作区和vLLM自身内存。

## 2. 创建环境

```bash
conda create -p /root/autodl-tmp/envs/qwen38_vllm python=3.12 pip -y
conda activate /root/autodl-tmp/envs/qwen38_vllm
python -m pip install --upgrade pip
python -m pip install vllm==0.27.1
```

也可以直接使用环境内的命令：

```bash
/root/autodl-tmp/envs/qwen38_vllm/bin/python
/root/autodl-tmp/envs/qwen38_vllm/bin/vllm
```

建议在全新的Python 3.12环境中安装vLLM，并让vLLM解析匹配的PyTorch、CUDA和服务端依赖。不要在安装完成后随意覆盖PyTorch版本，否则可能破坏RTX 5090的SM120支持。

## 3. 当前已验证版本

```text
Python       3.12.13
vLLM         0.27.1
PyTorch      2.13.0+cu130
CUDA Runtime 13.0
Transformers 5.15.1
FlashInfer   0.6.16.post3
```

`modelopt`没有作为独立Python包安装。NVFP4模型由vLLM根据模型配置和量化权重识别，底层使用NVFP4/Cutlass计算内核。

如需记录核心依赖，可使用：

```text
vllm==0.27.1
transformers==5.15.1
torch==2.13.0
fastapi>=0.115,<1
uvicorn[standard]>=0.30,<1
```

通常只需固定安装`vllm==0.27.1`，其余底层依赖由vLLM统一解析，避免手工拼装出不兼容组合。

## 4. 启动服务

RTX 5090环境使用Triton Attention，并关闭FlashInfer Sampler：

```bash
conda activate /root/autodl-tmp/envs/qwen38_vllm

export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0

vllm serve \
  /root/autodl-tmp/models/Qwen/Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b \
  --host 127.0.0.1 \
  --port 8001 \
  --quantization modelopt \
  --kv-cache-dtype fp8 \
  --max-model-len 65536
```

需要让SSH隧道、容器或局域网客户端访问时，可改为：

```bash
--host 0.0.0.0
```

不要直接向公网暴露8001端口，应通过SSH隧道或带鉴权的反向代理访问。

## 5. RTX 5090兼容性说明

本机测试中，FlashInfer对RTX 5090的SM120/CUDA能力发生过误判，因此需要：

```bash
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
```

- `VLLM_ATTENTION_BACKEND=TRITON_ATTN`指定Triton Attention Backend。
- `VLLM_USE_FLASHINFER_SAMPLER=0`关闭FlashInfer Sampler，避开SM120兼容问题。
- NVFP4权重计算仍可使用Cutlass NVFP4 Kernel，不会因此退回普通FP16权重。

## 6. 服务验证

查看模型列表：

```bash
curl http://127.0.0.1:8001/v1/models
```

发送文本推理请求：

```bash
curl http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "temperature": 0.3,
    "max_tokens": 128,
    "chat_template_kwargs": {
      "enable_thinking": false
    },
    "messages": [
      {
        "role": "user",
        "content": "请只输出JSON：{\"status\":\"ok\"}"
      }
    ]
  }'
```

当前Agent要求模型稳定返回动作选择JSON，建议使用：

```json
"chat_template_kwargs": {
  "enable_thinking": false
}
```

关闭thinking可避免推理过程混入最终JSON，或者最终`content`为空。

## 7. Agent接入配置

```toml
llm_enabled = true
llm_endpoint = "http://127.0.0.1:8001/v1"
llm_model = "qwen3.8-27b"
llm_timeout_seconds = 2.5
```

27B既有三次动作选择接口往返耗时为：

```text
1.604秒
2.121秒
1.731秒
```

平均约1.819秒。Agent本机调用超时建议至少设置为2.5秒；存在远程网络传输或并发排队时，建议提高到3至5秒。

这里的耗时是一次结构化动作决策的接口往返时间。27B读取的是B/C/D感知线路整理后的结构化状态、会话阶段、近期动作和合法候选动作，不直接处理原始视频帧或PCM音频。
