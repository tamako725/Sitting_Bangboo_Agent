# Local model sources

The Agent loads every production model from this directory and never downloads
weights at runtime. Large `*.pt` and `*.onnx` files are stored through Git LFS.

| Local directory | Upstream source | Pinned revision / artifact | License |
|---|---|---|---|
| `insightface/models/buffalo_l` | `deepinsight/insightface` GitHub release | `v0.7/buffalo_l.zip`, SHA-256 `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` | Pretrained weights: non-commercial research only |
| `paraformer-online` | ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online` | Revision `70e272c03055313e90f34db80bef9c19745e41cf`; `model.pt` SHA-256 `4fdfb48ed4471777c9a511e96a2acae17f77cac9d709cc756634622769192a64` | Apache-2.0 |
| `seaco-paraformer-hotword` | ModelScope `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | Revision `0141367fdc9b6ba58b0442ef34bceb56a6c1789c`; `model.pt` SHA-256 `3d491689244ec5dfbf9170ef3827c358aa10f1f20e42a7c59e15e688647946d1` | Apache-2.0 |
| `seaco-paraformer-hotword-bf16` | Derived locally from the pinned SeACo snapshot above | All 1,095 floating tensors converted from FP32 to BF16; `model.pt` SHA-256 `7f94d08fd9bd67c2630e65da0e26343003251a150fcaf51b246fd305fd518525` | Apache-2.0 |

`buffalo_l` must contain the complete official five-file ONNX pack. Each
Paraformer directory must contain the complete snapshot, including `model.pt`,
`config.yaml`, `configuration.json`, `am.mvn`, `tokens.json`, and `seg_dict`.
Changing a model requires updating this table and rerunning the real-model smoke
tests; do not silently reuse an upstream moving branch.
