# CAN最高优先级实时保护

## 结论

项目内已将CAN链路提升为整机最高的应用实时等级，并用CPU隔离、USB IRQ亲和性、内存锁定和启动审计保护。没有直接使用FIFO 99：内核`migration/*`线程使用99，并且异常的用户态FIFO 99循环可以破坏整机看门狗与安全停机。当前部署的用户实时上限是80，因此CAN RX使用上限80，TX使用79。

## 实施内容

- `dm_can_rx`：SCHED_FIFO 80，固定CPU0。
- `dm_control`：SCHED_FIFO 79，固定CPU0。
- `slcand`：SCHED_FIFO 75，固定CPU0。
- CANable当前位于`/dev/ttyACM1`、USB bus 4；部署脚本会动态根据by-id和sysfs重新解析IRQ，不依赖固定tty或IRQ号。树莓派5/RP1的xHCI受管IRQ实际投递到CPU0，写`smp_affinity_list`会返回`EIO`，所以整条CAN用户态链路跟随CPU0，而不是把IRQ强迁CPU3。
- Agent、Firefox、仿真和普通ROS线程继承CPU1–3亲和性，不再与CAN实时线程共享CPU0。
- DM进程启动时强制`mlockall(MCL_CURRENT|MCL_FUTURE)`；失败则节点不启动。
- CAN RX/TX线程进入FIFO前各预触256 KiB栈页，避免首次使用缺页。
- SocketCAN套接字设置普通用户无需`CAP_NET_ADMIN`即可使用的最高`SO_PRIORITY=6`。当前`pfifo_fast`队列中6和7都映射到最高发送band；命令ID `0x001–0x003`和反馈ID `0x011–0x013`本身也是CAN总线的高仲裁优先级。
- `start_all.sh hardware`在Agent启动前审计USB IRQ、slcand、DM两线程、CPU亲和性和`VmLck`；任一条件不符合就拒绝真机运行。

## DM实时控制与ROS发布解耦

原实现由FIFO79 `dm_control`线程在每个150 Hz周期发送三轴CAN命令后直接调用ROS/DDS状态发布，并通过普通`std::mutex`读取回调命令。DDS内部锁、内存分配或端点启动阻塞因此可能直接拖住下一控制周期。

当前实现改为：

- FIFO79控制线程只读取双缓冲命令快照、消费原子控制请求并执行非阻塞SocketCAN写；不调用ROS、不记录周期日志、不等待普通互斥锁。
- FIFO80接收线程用`recvmsg`解析反馈和内核时间戳，只更新接收线程私有状态并向双缓冲发布快照；如果普通读取方仍占用旧缓冲区就丢弃本次监控快照，实时线程不等待。
- `/body_motors/state`由普通优先级ROS executor的独立回调组定时发布；命令订阅属于另一个回调组，节点使用4线程executor，状态DDS发布阻塞不会占住命令回调。
- DISABLE使用独立原子请求且优先于同周期其他请求；即使命令监控快照竞争失败，失能也不会被丢弃。
- SocketCAN启用`SO_TIMESTAMPNS`和`SO_RXQ_OVFL`，新增逐轴真实反馈间隔、内核到用户态处理延迟、控制周期迟到/执行时间以及快照丢弃计数。

## 修改文件

- `ROS/src/bangboo_body/src/dm_motors_node.cpp`
- `ROS/src/bangboo_body/config/body_control.yaml`
- `ROS/src/bangboo_body/launch/sitting_bangboo_hardware.launch.py`
- `deploy/configure_can_realtime.sh`
- `deploy/bangboo-can0.service`
- `deploy/bangboo-autostart.service`
- `deploy/install_boot_autostart.sh`
- `start_all.sh`
- `README.md`
- `DEPLOY_RASPBERRY_PI.md`

## 系统级生效

项目配置已修正；需要重新安装systemd单元，确保单元本身也从CPU3请求更新为CPU0：

```bash
cd /home/onana/Desktop/Sitting_Bangboo_Agent
sudo ./deploy/install_boot_autostart.sh
sudo systemctl restart bangboo-can0.service
systemctl status bangboo-can0.service --no-pager
cat /run/bangboo-can-realtime.status
```

不需要在此步启动电机。然后启动真机：

```bash
./start_all.sh hardware
cat runtime/logs/can-realtime-protection.log
```

审计应显示：

```text
usb_irq_effective_cpu=0
usb_irq_affinity_mode=already-effective
slcand_cpu=0
slcand_fifo_priority=75
dm_rx_allowed_cpu=0
dm_control_allowed_cpu=0
dm_locked_kib=<大于0>
```

## 验证结果

- `colcon build --symlink-install --packages-select bangboo_body`：通过。
- `ament_cpplint dm_motors_node.cpp`：通过，0问题。
- Python launch语法、Shell语法、systemd单元校验和`git diff --check`：通过。
- ROS launch参数已安装并显示`can_realtime_cpu`。
- 本机实际拓扑解析为CANable=`ttyACM1`、USB bus 4；IRQ号在设备重连后会变化，因此脚本每次动态解析。现场修正时为IRQ 139，实际投递CPU0。
- 修正后的现场服务已恢复`active (exited)`，`slcand`为CPU0/FIFO75，CAN处于`ERROR-ACTIVE`且总线错误计数为0。

实机运行后还需用低写盘事件采集做一轮冷启动/热启动A/B，才能确认约0.3秒启动长尾是否已被消除。

本次架构改造已经通过ROS构建、C++ cpplint、Python语法、消息接口生成和`git diff --check`；尚未由开发会话代替操作者运行实体电机，因此问题是否在真机工况下消失必须按验收文档复测。
