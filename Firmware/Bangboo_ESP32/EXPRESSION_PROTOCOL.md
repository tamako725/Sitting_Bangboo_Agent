# Bangboo STREAM_V2 表情协议

本固件在原有 STREAM_V1 RGB565、音频、亮度和清屏包之上增加设备端 Lottie 渲染。旧包保持兼容。

## 资源

`tools/package_expressions.py` 扫描仓库的 `动作集/` 与 `邦布面部表情Lottie动画/`，拒绝当前固件不支持的外部图片、字体、文字、蒙版、matte、effect和表达式，然后生成：

- `main/expression_assets/expression_NNN.json`：压缩空白后的只读 Lottie JSON；
- `main/bangboo_expression_assets.c`：链接器资源表；
- `expression_manifest.json`：树莓派使用的路径、ID、帧数、SHA-256和清单CRC。

当前清单包含17个动画，CRC32为 `0x2CE98DE7`。改变任意资源后必须重新运行打包工具，并同步更新树莓派清单；CRC不一致时固件拒绝显示，防止错误ID显示成另一种表情。

```bash
./tools/package_expressions.py \
  --repo-root ../.. \
  --firmware-root .
```

## 数据包

沿用小端序外层包：

```text
BBS1 | type | flags | seq:u16 | payload_len:u32 | payload
```

表情帧 `type=0x07`，payload固定12字节：

```text
manifest_crc32:u32
expression_id:u16
frame:u16
options:u16       bit0=循环取模
reserved:u16      必须为0
```

通常只在切换表情或诊断时设置外层 `flags.bit0=1` 请求ACK；逐帧25Hz命令不请求ACK。成功回包为 `BANGBOO:OK type=7 seq=N`。清单不匹配、ID不存在、帧越界或保留字段非零时返回 `BANGBOO:ERR`。

离线检查一个包：

```bash
./tools/expression_packet.py 9 42 --manifest expression_manifest.json --ack
```

## 渲染

`bangboo_expression.c` 使用固件现有 LVGL 9.5 内置 Lottie/ThorVG软件后端。渲染目标固定为96×48 ARGB8888工作缓冲（约18KB），最终由现有LVGL/HUB75 flush转换到显示屏。收到ID切换时加载嵌入JSON；普通逐帧命令只调整同一个动画对象的时间位置。

固件启动行升级为 `BANGBOO:READY STREAM_V2`，并包含 `expression_v1`、资源数量和manifest CRC。RGB565 `0x01` 仍可作为回退；收到原始画面帧或clear时会先隐藏Lottie对象。

## 构建前注意

本次交付按要求未执行编译或烧录。首次在完整 ESP-IDF 6.0.2 环境构建时必须检查：

1. `idf.py reconfigure` 后确认 `LV_USE_LOTTIE`、`LV_USE_VECTOR_GRAPHIC`、`LV_USE_THORVG_INTERNAL` 生效；
2. `idf.py size` 确认应用落入2MB Flash的Large Single App分区；
3. 观察内部RAM余量和25 FPS渲染耗时；
4. 先备份当前Flash，再烧录和验证ID 9常态表情；
5. 如ThorVG使应用超出分区，需确认芯片真实Flash容量后扩大分区，不能盲目声明更大Flash。
