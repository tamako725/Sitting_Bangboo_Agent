# Agent满负荷运行中三轴失能诊断

## 结论

2026-08-24 17:08:34启动的真机运行中，电机不是被Agent动作命令或温度保护关闭。直接触发原因是三轴CAN反馈同时中断约3.56秒，超过`offline_timeout_ms=3000`；`body_control_node`按安全策略发出三轴`DISABLE`。

反馈恢复后又暴露出一个恢复状态机竞态：控制器在先前的失能命令完全反映到电机状态之前，就根据一批新反馈和未衰减的频率EWMA认定“已恢复”，并进入启动回中。紧接着三轴反馈的`state`变为0，但回中流程仍继续计时。pitch失去力矩后从约-0.906 rad移到-0.500 rad，无法跟踪-1.119 rad的中位目标；15秒后启动对齐超时保护锁定，再次发出三轴失能。

## 时间线与证据

- 17:08:35.9：DM节点探测三轴。
- 17:08:36.1：yaw、roll、pitch全部在线并使能。
- 17:08:40.37：首次启动回中完成并进入Agent跟踪，说明冷启动流程正常。
- 17:10:00.878左右：三轴最后一批连续新反馈。
- 17:10:04.438左右：三轴新反馈同时恢复；实测反馈时间戳空洞为3.560022秒。该窗口内`/body_motors/state`序号仍增加534，与150 Hz状态发布循环持续运行相符，说明不是整个`dm_motors_node`停了，而是新CAN反馈没有到达。
- 17:10:04.474：`body_control_node`同时报三轴离线，`last_feedback_age`分别为3.503/3.502/3.502秒，并进入安全保护。
- 17:10:04.484：仅过10毫秒就记录`all axes recovered above 80.0 Hz`并重启回中，不足以证明通信已稳定。
- `/tmp/body_axis_feedback.log`显示恢复后第一个快照三轴仍为`state=1`，紧接着全部变为`state=0`；此后日志为`WAIT_ENABLE startup_phase=ALIGNING`，证明已失能却仍在跑回中计时。
- 17:10:19.992：回中超时，pitch误差0.142 rad，控制器记录`body startup-alignment protection latched; all motors disabled`。

## 通信稳定性

`hardware-metrics-20260824-170833/samples.csv`中三轴几乎完全同步出现反馈空洞：

- 每轴大于100 ms的空洞23次。
- 每轴大于500 ms的空洞4至5次。
- 每轴大于1 s的空洞2次，分别约1.659 s和3.560 s。
- 三轴同时中断，更像共用SocketCAN/SLCAN/USB接收路径停顿，不像单个电机故障。

`dm_can_rx=FF/80`和`dm_control=FF/70`当时都已生效；日志中没有`CAN TX full`、`CAN write failed`、`CAN read failed`或CAN error frame。运行后检查的`can0`仍为`ERROR-ACTIVE`，内核统计的error/drop/bus-off为0。因此现有证据可以将首因缩小到“共用CAN反馈传输/交付停顿”，但还不能区分是CANable/SLCAN固件、USB/串口链路、内核line discipline/workqueue调度，还是物理供电/线束问题。

## 排除项

- 不是Agent发出`mit_off`或`stop`：ROS日志没有对应控制模式记录。
- 不是跟踪误差保护首先触发：首个错误是三轴反馈超时。
- 不是温度保护：DM MOS最高38℃，线圈最高39℃，没有过温日志。
- 不是DM实时线程未生效：调度类和优先级已有现场证据。

## 高负载关联

事故时Agent的`action-preheater`正在后台解析和预热全部32组动作资产，共持续98.373秒；Firefox/WebKit也在持续渲染2200x900的Lottie表情。这与全负荷运行下大量反馈空洞同时出现，是CPU/内核交付抢占的嫌疑因素；但因为本次没有分时CPU、softirq、tty和workqueue跟踪，不能将它宣布为已证实的唯一根因。

## 建议修复方向

1. 离线后不允许凭一批反馈自动恢复；改为三轴连续新时间戳、连续在线并达到目标频率至少1秒。
2. 既然离线保护已发出`DISABLE`，恢复时必须确认三轴`state==0`，显式重新`ENABLE`，再等待三轴`state==1`后才能启动回中；更保守的方案是要求操作员`reset_fault`后再`mit_on`。
3. 启动对齐期间如任一轴`state!=1`，应立即中止并报错，不能继续推进虚假轨迹直到15秒超时。
4. 在完成恢复状态机修复前，不继续Agent真机全负荷动作试验。
5. 后续A/B试验可使用`BANGBOO_NO_BROWSER=1`，并将动作预热延后到真机稳定后或做限速/低优先级处理；同时记录每条状态的CAN计数器和分时CPU/softirq/tty调度证据。
6. 检查CANable USB线、供电、接地和终端电阻；如软件调度证据持续指向SLCAN交付停顿，再评估原生SocketCAN固件/接口。

## 2026-08-24：恢复状态机修复完成

已修改`ROS/src/bangboo_body/src/body_control_node.cpp`和`config/body_control.yaml`：

- 离线保护发出三轴`DISABLE`后等待100 ms，再发送零增益、零速度、零扭矩MIT报文恢复观测，不产生力矩。
- 恢复不再使用未衰减的频率EWMA直接判定。三轴需同时满足：最新反馈年龄和单次反馈间隔不超过50 ms、连续稳定至少1.0秒、窗口实测最低频率不低于80 Hz。任一条不满足都会重置稳定窗口。
- 稳定窗口通过后统一显式发送`ENABLE`，并要求每个轴在该ENABLE命令之后产生新反馈且`state==1`；未确认前不允许回中。
- 等待重新使能期间如反馈再次不稳定，会再次统一失能并从恢复流程起点重新计时。
- 启动回中期间每10 ms检查三轴使能状态；任一轴`state!=1`立即中止回中、锁定故障并失能三轴，不再等待15秒超时。

验证结果：

- `colcon build --packages-select bangboo_body --symlink-install`通过。
- 无真机ROS故障注入通过：稳定观测1.009秒后才发ENABLE；三轴新反馈确认`state==1`后才启动回中；回中期间注入pitch `state=0`后0.011秒内触发失能锁定。
- `ament_cpplint body_control_node.cpp`通过。
- 包级`colcon test`仍有项目原有的copyright、Python引号风格、docstring和其他C++文件格式失败；本次新增代码没有cpplint错误，未修改无关文件。

## 数据位置

- `runtime/logs/ros.log`
- `runtime/logs/hardware-metrics-20260824-170833/samples.csv`
- `runtime/logs/hardware-metrics-20260824-170833/summary.json`
- `/tmp/body_axis_feedback.log`
- `runtime/logs/realtime-threads.log`
- `runtime/logs/agent.log`
- `runtime/logs/simulation.log`

`body-motor-agent-full-load-20260824-170759`是在完整硬件节点启动之前运行的失败采集，只等待15秒后退出，不是本次约113秒真机运动的正式60秒数据。本次诊断主要使用完整运行自动生成的`hardware-metrics-20260824-170833`。

## 物理接线与通信架构归因（2026-08-24）

当前证据更支持“满负荷下共用CAN反馈交付链路停顿”，不支持“某一根电机分支线没有接紧”。这里的架构嫌疑主要位于电机回复到ROS节点之间的共用路径：CAN总线、CANable/SLCAN、USB串口、内核TTY/line discipline/workqueue和SocketCAN接收；不是ROS状态发布循环整体停顿。

对比结果：

- 静止基线连续60秒，三轴最大新反馈间隔分别约20.024、18.952、18.049 ms，没有大于50 ms的空洞；CAN收发各增加27006，drop/error均为0。
- 标记为正弦的60秒采集，三轴最大新反馈间隔约11.004、11.538、12.969 ms，没有大于50 ms的空洞；CAN收发各增加27009，drop/error均为0。该次采集`command_messages=0`，因此只能作为通信稳定性样本，不能作为正弦跟踪性能样本。
- Agent满负荷时三轴各出现40次大于50 ms、23次大于100 ms、2次大于1秒的反馈空洞，最大空洞三轴同时达到约3.560秒。
- 最大空洞期间`/body_motors/state`的`source_sequence`仍增加534，约等于150 Hz乘3.56秒，证明DM状态/控制发布循环仍在运行，只是没有收到新的CAN反馈。
- 事故窗口没有USB断开/复位、CAN bus-off、内核CAN error/drop、OOM或进程崩溃记录；三轴恢复后的第一批反馈仍为`state=1`，也不符合三台电机同时掉电重启的典型表现。

因此按现有证据排序：

1. 最可能：高负载使CANable/SLCAN/USB-TTY到SocketCAN的接收交付发生长尾停顿。DM应用线程已是`SCHED_FIFO`，但这不能保证USB、TTY line discipline及相关内核workqueue都得到同等实时保障。
2. 仍需排查：共用USB插头、CANable端子、CAN主干、公共地或供电接点在运动/振动时瞬断。此类共用接点可以让三轴同步中断，而且不一定留下CAN错误帧。
3. 基本不支持：某一个电机分支线松动或某一台驱动器故障；这种情况通常不会让三轴反馈时间戳以微秒级一致同时停住。

现有日志不能仅凭软件证据彻底排除物理接触问题。建议做两组隔离试验：第一组保持机身不运动，只施加与Agent相当的视觉、浏览器和动作预热计算负载；若仍出现三轴同步空洞，架构/调度原因成立。第二组关闭浏览器及后台预热，仅做低速安全运动；若只有运动时出现中断，优先检查线束牵拉、接头、公共地和供电。两组测试均应继续同步记录`feedback_stamp`、CAN计数器、`journalctl -kf`和实时线程状态，且不能同时运行两个电机命令发布源。

物理检查须先断电：重新压紧CANH/CANL、公共地和CANable USB接头，检查线束运动范围内是否受拉；若系统按总线两端各120欧姆终端设计，断电后测CANH-CANL应接近60欧姆。不要带电插拔CAN或电机动力接头。

## 采集脚本是否导致本次中断（2026-08-24复核）

结论不是简单的“日志把磁盘写满”，但常驻高频CSV采集是一个新增负载变量，必须通过关闭采集器的A/B试验排除。

- 8月24日新增的`collect_body_motor_data.sh`和`body_motor_data_collector.py`没有修改`dm_motors_node.cpp`或CAN收发逻辑。它们只订阅状态和命令话题，不发布电机命令。
- 17:07:59启动的`agent-full-load`显式60秒采集因为硬件节点尚未启动，于17:08:14等待超时退出。故障硬件栈约17:08:36才开始运行，因此这个显式采集进程与17:10:00附近的中断没有重叠，不能是直接原因。
- `start_all.sh hardware`中另有一个8月21日加入的常驻`hardware_metrics_collector.py`，本次故障期间确实在运行。它订阅机身与耳朵状态，112.9秒写入60041行、约9.16 MB，即约532行/秒、81 KB/秒。
- 文件系统仍有约17 GB可用空间，采集写入速率也远低于存储带宽，所以不存在容量耗尽或持续带宽打满。风险来自实现使用`buffering=1`行缓冲，可能接近逐行向内核提交写入，再叠加Python解析、ROS DDS回调和每轴统计，增加CPU、系统调用、MMC写回及内核调度压力。
- `dm_motors_node.cpp`自8月7日以来没有本地修改，当前相对Git基线也无差异；这次为了记录数据没有改CAN控制线程或报文收发路径。
- 事故后的离线恢复状态机修改发生在17:29左右，晚于17:10事故，不可能反向造成本次中断。

更关键的是，8月21日由同一常驻采集器生成的历史数据已经记录到三轴同步反馈空洞：

- `hardware-metrics-20260821-172755`：最长约1.001秒；
- `hardware-metrics-20260821-174157`：最长约1.145秒；
- `hardware-metrics-20260821-204403`：最长约1.394秒；
- 其他两次最长约0.447至0.473秒。

当时的空洞没有超过`offline_timeout_ms=3000`，所以控制器不会失能，现场感觉就是“以前没问题”。8月24日同类长尾恶化到3.560秒后才首次跨过保护阈值。由此可判断：底层同步停顿不是8月24日显式采集脚本凭空制造的；常驻高频采集器可能放大了原有调度问题，但现有数据不足以证明它是唯一根因。

下一次验证应固定相同的Agent动作与运行时长，先关闭常驻`hardware_metrics_collector.py`，只保留低开销的内存/二进制或降采样诊断；再以完全相同工况开启采集器复测。比较三轴`feedback_stamp`最大空洞和大于50/100/500 ms的次数，才能定量判断采集负载的贡献。测试过程中仍需避免第二个电机命令源。

## 为什么没有CAN错误仍会长尾停顿

当前链路为：`dm_motors_node -> SocketCAN发送队列 -> slcan line discipline -> USB CDC串口 -> CANable控制器 -> 物理CAN -> DM电机 -> 原路返回 -> SocketCAN接收队列 -> dm_can_rx`。现有计数器只覆盖链路两端的部分位置，并没有覆盖每一层。

- `can_tx_count`在`dm_motors_node`调用`write(socket_fd, can_frame)`且16字节被内核接受时立即增加。它只证明帧进入SocketCAN发送路径，不证明SLCAN已经转成串口字符、不证明USB已送到CANable，也不证明CAN控制器已经把帧发到总线。
- `can_tx_drop_count`只统计应用写SocketCAN时返回`EAGAIN`、`EWOULDBLOCK`或`ENOBUFS`。如果SocketCAN先接受帧、后续SLCAN/TTY/USB才停顿或丢弃，该计数不会增加。
- `can_error_count`只在`dm_can_rx`实际读到`CAN_ERR_FLAG`错误帧时增加。总线沉默、上游命令没有真正发出、CANable固件/USB/TTY接收停顿、适配器内部溢出且没有上报错误帧，都不会被它统计。
- `can_rx_count`只在完整反馈已经穿过所有中间层、被应用成功解析后才增加；它无法区分“电机没有回复”“回复在适配器丢了”“USB/TTY延迟交付”或“SocketCAN之前发生丢弃”。
- `feedback_stamp`是在`dispatch_feedback()`收到并解析一帧后使用主机`now()`生成，不是电机或CAN控制器的硬件时间戳。因此恢复后如果中间层一次性交付积压帧，日志只能看到主机接收恢复，无法还原帧究竟何时经过物理总线。

CAN协议错误计数主要回答“控制器观察到bit/stuff/CRC/ACK等错误了吗”，不能回答“某一层有没有按时工作”。没有流量本身不是CAN协议错误。例如SocketCAN写入已经成功，但SLCAN/USB三秒后才真正处理，物理CAN控制器在这三秒内可能什么都没发，自然也没有bit error或ACK error可报告。

结合DM命令-反馈模式，本次同步空洞有两类等价候选：一是命令在SocketCAN之后、物理CAN之前被延迟，三台电机没有及时收到MIT命令，因此没有产生回复；二是命令与回复已在物理总线上发生，但回复在CANable、USB、TTY或SocketCAN入队前被延迟/丢弃。现有日志不能区分两者。

要补齐证据，需要在不同层同时打点：物理CAN侧使用独立原生CAN分析仪记录总线帧和硬件时间戳；主机侧记录`candump -L`、SocketCAN队列/drop、TTY/USB tracepoint及调度延迟。如果独立分析仪也看到3.56秒静默，问题在发送侧、CANable或物理总线；如果分析仪看到帧持续而主机`candump`静默，问题就在CANable回传、USB/TTY或主机接收侧。

## 没有独立CAN分析仪时的软件排查边界

没有分析仪仍可把问题分层缩小，并非无法排查。当前机器已有`candump`、`tcpdump`、`trace-cmd`、`pidstat`和`iostat`；USB monitor和内核tracefs需要管理员权限。

建议由低干扰到高干扰依次进行：

1. 相同Agent工况做常驻CSV采集器关闭/开启A/B，先确认高频Python逐行写盘的放大比例。
2. 使用`tcpdump`在`can0`保存二进制SocketCAN pcap，避免高频CSV格式化；同时保留ROS的`feedback_stamp`。如果pcap中0x011/0x012/0x013反馈持续而ROS时间戳停止，问题在`dm_motors_node`读取/解析之后；如果pcap也同时停止，问题在SocketCAN以下。
3. 同步记录`pidstat`、`iostat`、`/proc/pressure/{cpu,io,memory}`和内核日志，检查空洞是否与CPU抢占、MMC写回、内存回收或USB事件对齐。
4. 需要进一步下钻时，使用`usbmon`/`tcpdump`记录CANable所在USB总线，并用`trace-cmd`记录USB、TTY、workqueue和sched事件。如果USB URB持续到达但`can0`静默，指向TTY/SLCAN；如果USB输入也停止，指向CANable固件、USB传输或物理CAN侧。

软件证据最终存在一个不可消除的边界：当`can0`和USB输入都静默时，主机无法判断“物理CAN上本来就没有帧”还是“CANable在物理侧收到了帧但没有传回USB”。只有独立物理总线观察者能最终区分这两种情况。但在到达这个边界之前，软件A/B和分层跟踪通常已足以确认是否由日志负载、ROS节点、SocketCAN、TTY调度或USB交付导致。

## 常驻采集改为低写盘事件模式（2026-08-24）

已用`hardware_event_collector.py`替换`start_all.sh hardware`原来的常驻高频CSV采集。新采集器不发布任何电机命令，完整速率检查每次`feedback_stamp`变化、轴`online/state`变化和CAN异常计数；位置、速度、扭矩和温度统计降采样为10 Hz，系统压力上下文默认1 Hz保留在内存，并每10秒写一条摘要。

对`can0`的低干扰只读原始SocketCAN环形缓冲默认保留最近10秒。轴在线/状态转换、`can_tx_drop_count/can_error_count`变化，或反馈长尾达到500 ms时，才把异常前5秒和后2秒写入`can-event-*.pcap`，同时生成对应的`can-event-*-context.json`。50至500 ms的长尾只记稀疏JSON事件，避免反复写pcap。无异常时不会生成`samples.csv`，也不持续写原始CAN帧。

`hardware_metrics_collector.py`、`collect_hardware_metrics.sh`和`collect_body_motor_data.sh`仍保留为手动高分辨率工具，仅在静止基线、正弦跟踪或明确需要原始逐样本时使用。首次Agent负载A/B时只运行自动事件采集，不再叠加高频CSV。

无真机命令的ROS合成验证发布672条三轴状态，人为冻结三轴时间戳约0.7秒并增加一次CAN发送丢弃计数。结果恰好生成1条三轴同步长尾事件（699.4 ms）、1条CAN计数变化事件和2组按需上下文；运行统计仅釆42组样本，没有伪造约100 ms长尾，也没有生成CSV。合成测试未向真实SocketCAN发帧，因此测试pcap只含文件头是预期现象；真机验证时应含有实际CAN帧。

短时合成负载对比中，旧采集器产生约283.9 KB的`samples.csv`且文件系统输出块为600；新采集器在无异常窗口中的稀疏事件约1.1 KB，文件系统输出块为216。两个短命Python/ROS进程的CPU占比都约17%，受启动开销和未产生真实CAN流量影响，不能由此声称CPU已明显降低；已确实验证的改善是取消高频逐行CSV的写放大。

代码已通过Python语法检查、shell语法检查、`git diff --check`、`ament_pep257`和`colcon build --packages-select bangboo_body --symlink-install`。启动文件的事件采集参数也已由`ros2 launch ... --show-args`确认。尚未在真实电机和真实CAN流量下运行新采集器，下一次安全真机A/B需要验证pcap帧数、内核socket drop以及长时运行的CPU开销。
