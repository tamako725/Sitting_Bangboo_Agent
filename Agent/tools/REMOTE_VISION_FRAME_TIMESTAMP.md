# 远程视觉帧时间与实际头姿协议

Pi视频流现在为每次启动生成唯一的 `pi-camera-...` 会话ID，把它写进
MPEG-TS `service_name`，并让20 FPS视频从PTS 0开始、每帧递增4500（90 kHz时基）。
`rpicam-vid`的YUV视频直接进入ffmpeg，Python不再读取或复制每帧460800字节的视频。
相机的txt元数据经独立FIFO进入轻量发布器；发布器把libcamera
`SensorTimestamp`从`CLOCK_BOOTTIME`换算为Pi `CLOCK_MONOTONIC`，再将每帧固定小包
`(stream_session_id, frame_id, video_pts, capture_monotonic_ns)`以非阻塞Unix数据报发到：

```text
Agent/runtime/video_frame_clock.sock
```

Agent只在内存中保存最近8秒映射，不再每帧重写JSON历史。服务仍以1 Hz在tmpfs写一份
小型诊断状态（不含历史帧）：

```text
/run/user/<uid>/bangboo/video_frame_clock.json
```

## Orin发送端接入

Orin必须从**实际送入该次推理的解码帧**保留PTS，不能在推理完成时重新生成时间戳。
仓库中的 `tools/orin_video_frame_ref.py` 提供PyAV参考实现：

```python
from orin_video_frame_ref import frame_reference, stream_session_id

container = av.open("udp://0.0.0.0:5000?fifo_size=1000000&overrun_nonfatal=1")
stream_id = stream_session_id(container)

for frame in container.decode(video=0):
    ref = frame_reference(frame, stream_id, fps=20.0)
    # 在排队/异步TensorRT推理时让ref始终跟随这一帧。
    result = infer(frame)
    payload = {
        "source": "orin",
        "session_id": orin_process_session,
        "sequence": next_result_sequence(),
        "captured_at": time.time(),
        "monotonic_at": time.monotonic(),
        "frame_ref": ref,
        "state": result,
    }
    post_to_pi(payload)
```

如果Orin当前使用OpenCV `VideoCapture`，不要用解码完成计数代替源帧ID；UDP丢帧后会
永久错位。应让接收层暴露GStreamer buffer PTS，或改用PyAV读取该路MPEG-TS。

## 部署与严格测试

真机正在运行时先只安装，不中断现有视频：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
./deploy/install_video_stream_service.sh --no-restart
```

下一次正常执行`./start_all.sh hardware`时，启动器会识别旧视频进程，先切换到新帧时钟
链路，再启动使用同一协议的Agent。配置已启用`require_frame_timestamp = true`。

确认`runtime/perception_snapshot.json`中的
`lines.B.data.meta.frame_clock.received_datagrams`持续增加，并确认Orin回传快照出现
`frame_ref`。严格模式下，缺少帧引用、会话不匹配、帧已离开本地历史或采集时间超过
0.75秒的视觉结果都会被拒绝，不会退回到错误的“结果接收时头姿”。

观察 `runtime/output_snapshot.json` 中：

```text
face_tracking.capture_timestamp_exact
face_tracking.capture_timestamp_source
face_tracking.capture_age_seconds
face_tracking.capture_pose_match_status
face_tracking.capture_head_yaw_degrees
face_tracking.camera_ray_yaw_error_degrees
face_tracking.spatial_anchor_yaw_degrees
```

## 第二阶段：匹配实际DM反馈

真机模式不再把输出命令当作摄像头已经到达的姿态。`body_control_node`把
`/body_motors/state`转换回Agent的Pitch/Roll/Yaw关节坐标，并以
`BodyHeadPose.monotonic_ns`携带Pi `CLOCK_MONOTONIC`时间，发布到：

```text
/body_control/actual_head_pose
```

Agent保存5秒实际反馈历史。每个Orin结果返回后，先由`frame_ref`求出画面采集时刻，
再用采集时刻前后的两条DM反馈做线性插值。硬件模式下，如果实际反馈缺失、采集时刻
超出历史、相邻反馈间隔超过50 ms或单调时钟不一致，该次人脸更新会被拒绝；不会退回
命令姿态。safe仿真没有DM反馈，仍使用命令历史。

观察`runtime/output_snapshot.json`：

```text
actual_head_pose.sample_count
actual_head_pose.latest_age_seconds
actual_head_pose.clock_mismatch_messages
face_tracking.capture_pose_source
face_tracking.capture_pose_match_status
face_tracking.capture_head_pitch_degrees
face_tracking.capture_commanded_pitch_degrees
face_tracking.capture_actual_minus_command_pitch_degrees
```

真机正常结果应同时满足：

```text
capture_timestamp_exact = true
capture_timestamp_source = pi_video_frame_clock
capture_pose_source = actual_motor_feedback
capture_pose_match_status = interpolated_actual_feedback
actual_head_pose.latest_age_seconds < 0.05
```

第一阶段/safe仿真的命令历史匹配状态仍为`interpolated_exact`。
