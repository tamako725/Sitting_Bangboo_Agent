# 触觉 D 线后续接入

当前云端没有正式触觉硬件，因此 D 线默认过期，不影响视觉 B 线和听觉 C 线运行。

## 已预留接口

硬件桥接程序向融合服务提交规范化 D 线状态：

```bash
curl -X POST http://127.0.0.1:6008/api/v1/physical-state \
  -H "Content-Type: application/json" \
  -d '{"schema_version":1,"sequence":1,"touch_state":{"touch_detected":true,"touch_area":"head_top","force":0.0,"rough":false},"physical_state":{"being_moved":false,"shake_detected":false,"body_posture":"static","physical_state":"neutral","fall_detected":false},"safety_state":{"emergency_stop":false}}'
```

6008 会把有效期内的该数据放进融合快照 `lines.D`，触觉、移动、晃动、姿态和安全字段会进入 4B 的输入。超过 `[coordinator].physical_ttl_seconds`（当前 2 秒）未收到新包时，D 线自动标为过期。

## 仍需完成

1. 确定正式传感器、驱动和运行端（GPIO、串口或 ROS2）。
2. 编写硬件桥接程序，将原始读数转换成上述契约并持续发送心跳。
3. 标定触摸区域、力度、晃动和跌落阈值；安全字段不能直接使用未标定数据。
4. 增加鉴权或仅允许 SSH 隧道访问该接口。
5. 用真实硬件验证超时、断连、重复包和异常数值，再启用生产配置。
