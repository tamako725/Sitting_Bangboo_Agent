# SBA Agent 接入 Acting Gene 动作生成层方案

> 目标仓库：`Sitting_Bangboo_Agent/Agent`
>
> 动作生成仓库：`Acting_Gene_based_Bangboo`
>
> 方案状态：设计完成，待分阶段实施
>
> 核心原则：SBA保留感知、安全与最终决策权；Acting Gene只负责把已经批准的动作语义编译成可验证的7轴参考轨迹和表情轨道。

## 1. 背景与目标

当前SBA已经具备：

- 视觉B线、听觉C线和预留触觉D线。
- 会话阶段与角色人格。
- ExperienceEngine合法候选动作生成。
- Qwen3-VL-4B场景理解和候选内动作选择。
- 动作合法性校验与确定性回退。
- 固定M-U-I-E动作资源的播放能力。

当前SBA决策输出的粒度主要是：

```text
M1U0I1E1（主动邀请关注）
```

它能说明“应该执行哪类动作”，但动作表现仍来自预制资源。不同用户意图、情绪强度和交互上下文最终可能播放同一段动作，难以形成更加连续和细腻的角色表演。

Acting Gene仓库提供：

- 动画师点头动作的原子化提取。
- 动作phase对齐和Bézier参数空间。
- 文本意图与连续EUI驱动的动作原子编排。
- 7轴参考轨迹生成。
- 原子间C²连接。
- Lottie表情原子选择和逐采样对齐。
- URDF位置限制与速度、加速度、jerk诊断。

集成目标不是用Acting Gene替换SBA，而是在SBA选定合法动作后，由Acting Gene生成更符合本次语义和EUI的动作表现。

## 2. 总体架构

```text
摄像头 / 麦克风 / 触觉
          ↓
SBA B/C/D感知融合
          ↓
ExperienceEngine安全候选
          ↓
Qwen3-VL-4B候选内选择
          ↓
selected_action + motion_directive
          ↓
Acting Gene Motion Service
          ↓
7轴参考轨迹 + 表情轨道 + 质量报告
          ↓
SBA Generated Motion Safety Gate
          ↓
MotionPlayer
          ↓
仿真 / ROS2 / 真机控制器
```

职责可以概括为：

```text
SBA决定“当前允许做什么、想表达什么”
Acting Gene决定“这个意思具体怎么动”
控制层决定“该轨迹能否安全执行”
```

## 3. 系统职责边界

### 3.1 SBA负责

- B/C/D感知与TTL。
- 用户、会话和阶段管理。
- 角色人格约束。
- 安全急停、粗暴触摸和边界状态。
- 生成`allowed_actions`。
- 选择最终`selected_action`。
- 产生本次动作语义和目标EUI。
- 规定Acting Gene允许使用的动作原子范围。
- 对Acting Gene返回结果进行二次校验。
- 决定执行生成动作还是固定动作回退。
- 执行期间响应急停和更高优先级动作。

### 3.2 Acting Gene负责

- 根据已批准动作语义选择和排列动作原子。
- 根据目标EUI调节动作参数。
- 使用动画师Anchor和phase-aligned Bézier曲线生成轨迹。
- 对原子边界进行C²连接。
- 生成逐采样对齐的Lottie表情轨道。
- 计算位置、速度、加速度和jerk。
- 返回来源、修复过程和控制资格诊断。

### 3.3 Acting Gene不得负责

- 读取原始摄像头、麦克风或触觉数据。
- 修改SBA会话阶段。
- 修改已批准的M动作大类。
- 放宽触摸、安全或角色约束。
- 自行发布ROS2控制命令。
- 在SBA未批准M3时使用触摸动作原子。
- 在急停状态继续生成或执行普通动作。

## 4. 运行服务划分

建议保留三个独立服务：

| 服务 | 默认端口 | 职责 |
|---|---:|---|
| SBA Audio | 6006 | VAD、流式ASR、终稿ASR与意图 |
| SBA Vision/Fusion | 6008 | 视觉、B/C/D融合、4B动作决策 |
| Acting Gene Motion Service | 6010 | 动作编排、轨迹与表情生成 |

Acting Gene服务只监听云机回环地址：

```text
http://127.0.0.1:6010
```

Windows客户端不直接调用6010。只有SBA服务端能够提交动作生成请求，避免客户端绕过安全决策层。

## 5. SBA到Acting Gene的输入契约

SBA的决策结果新增`motion_directive`：

```json
{
  "schema_version": 1,
  "request_id": "session-12:decision-85",
  "source_perception_sequence": 1024,
  "character": {
    "id": "eous",
    "revision": "0.1.0"
  },
  "action": {
    "code": "M1U0I1E1",
    "display_name": "主动邀请关注",
    "pool": "greeting",
    "intent_text": "看到用户比心后，开心但不过分夸张地回应"
  },
  "target_eui": {
    "energy": 72.0,
    "unease": 12.0,
    "interaction": 88.0
  },
  "constraints": {
    "allowed_m_family": "M1",
    "allowed_atom_ids": [],
    "allowed_pragmatic_roles": [
      "invite",
      "confirm",
      "friendly_response"
    ],
    "max_duration_seconds": 5.0,
    "max_intensity": 0.8,
    "requires_touch": false,
    "touch_active": false,
    "interruptible": true
  },
  "fallback": {
    "action_code": "M1U0I1E1",
    "use_authored_asset": true
  }
}
```

### 5.1 `request_id`

必须包含会话和决策序号。生成完成时，SBA用它判断结果是否仍属于当前决策，防止迟到结果覆盖新动作。

### 5.2 `intent_text`

只描述已批准动作在当前上下文中的具体表现，不再上传：

- 原始图片。
- 完整ASR历史。
- 用户隐私资料。
- 全部B/C/D原始状态。

示例：

```text
看到用户比心后，开心但不过分夸张地回应
```

### 5.3 `target_eui`

Acting Gene的顺序固定为：

```text
[Energy, Unease, Interaction]
```

SBA动作码顺序为：

```text
M-U-I-E
```

两者不能直接按字符串顺序传递，必须显式转换。

## 6. 连续EUI生成方法

### 6.1 第一版：动作码中心值

ExperienceEngine当前主要输出E/U/I离散位。第一版可以映射为连续中心值：

| 维度 | bit=0 | bit=1 |
|---|---:|---:|
| Energy | 30 | 75 |
| Unease | 20 | 75 |
| Interaction | 25 | 80 |

例如：

```text
M1U0I1E1
```

转换为：

```text
Energy = 75
Unease = 20
Interaction = 80
```

### 6.2 第二版：感知与人格修正

在动作码中心值上叠加有限修正：

```text
双手比心：Interaction +10
用户微笑：Energy +5
角色害羞偏置：Unease +15
距离过近：Unease +10
粗暴触摸：Unease +25，Interaction -30
```

修正后限制到`[0,100]`。

所有修正规则需要：

- 可配置。
- 可记录原因。
- 可单元测试。
- 不能覆盖安全状态。

### 6.3 第三版：连续情绪状态

如果未来重新接入传统连续EUIEngine，应优先使用其连续值，而不是从动作码反推。动作码只作为安全与动作大类约束。

## 7. 动作原子的硬安全约束

Acting Gene当前允许从可靠原子池中自由编排。直接接入SBA可能产生跨动作大类的语义漂移，因此必须增加本地硬约束。

### 7.1 M大类约束

| SBA大类 | 允许原子方向 | 禁止条件 |
|---|---|---|
| M1 | 发现、问候、邀请、主动确认 | 禁止触摸和睡眠原子 |
| M2 | 倾听、回应、语言确认 | 禁止主动贴近和触摸原子 |
| M3 | 接受触碰、享受、回避触碰 | `touch_active=false`时全部禁止 |
| M4 | 待机、陪伴、休息 | 禁止主动接近与触摸原子 |

### 7.2 phase约束

| phase | 可用方向 |
|---|---|
| discovered/greeting | M1为主 |
| listening/responding | M2为主 |
| touching | M3正向或害羞触摸 |
| boundary | 防备、回避、拒绝 |
| waiting/farewell | M4或低强度动作 |

### 7.3 本地验证

Acting Gene的LLM提示词可以包含上述限制，但提示词不是安全措施。返回计划必须在Python中验证：

```text
每个atom_id属于allowed_atom_ids
每个pragmatic_role属于允许集合
所有原子与selected_action的M大类兼容
M3要求touch_active=true
总时长不超过动作卡限制
```

非法计划应自动修复或拒绝，不允许进入轨迹执行层。

## 8. Acting Gene返回契约

```json
{
  "schema_version": 1,
  "status": "ready",
  "request_id": "session-12:decision-85",
  "candidate_id": "candidate-a",
  "trajectory": {
    "joint_names": [
      "pitch_link",
      "roll_link",
      "yaw_link",
      "leftear_pitch_link",
      "leftear_roll_link",
      "rightear_pitch_link",
      "rightear_roll_link"
    ],
    "fps": 30.0,
    "frame_count": 115,
    "duration_seconds": 3.8,
    "positions_rad": []
  },
  "expression_track": {},
  "validation": {
    "controller_eligible": true,
    "position_limits_ok": true,
    "allowed_atoms_ok": true,
    "duration_ok": true,
    "max_velocity_rad_s": {},
    "max_acceleration_rad_s2": {},
    "max_jerk_rad_s3": {}
  },
  "provenance": {
    "motion_dataset_revision": "nod-v1",
    "generator_revision": "acting-gene-v1",
    "source_atom_ids": ["1011_01", "2010_03"],
    "generation_mode": "bounded_interpolation"
  }
}
```

轨迹不建议直接嵌入长期决策快照。正式接口可以返回短期只读资源地址和SHA-256：

```json
{
  "trajectory_url": "/api/v1/motion/result/job-85/trajectory.npz",
  "trajectory_sha256": "..."
}
```

SBA下载后校验摘要并加载到内存，过期结果由Acting Gene清理。

## 9. SBA二次安全校验

SBA收到结果后必须重新检查：

1. `request_id`仍对应当前会话和决策。
2. 当前`selected_action`没有变化。
3. 当前没有急停、跌落或新的边界事件。
4. `controller_eligible=true`。
5. `allowed_atoms_ok=true`。
6. 关节名称和顺序完全匹配SBA的7轴定义。
7. FPS、帧数和时长位于配置范围。
8. 所有位置值为有限数，不含NaN或Inf。
9. 所有关节位置在SBA侧URDF限制内。
10. 起始姿态能够从当前实际姿态安全过渡。

任何检查失败都使用固定动作资源回退。

## 10. 异步生成与固定动作回退

Acting Gene当前会请求LLM产生三个编排候选，再分别生成和评分。该过程不适合阻塞SBA实时决策。

禁止采用：

```text
SBA完成决策
  -> 同步等待Acting Gene数秒
  -> 等待期间机器人没有响应
```

第一版采用双轨执行：

```text
SBA选择动作A
  ├── 立即准备A的固定动作资源
  └── 后台请求Acting Gene增强轨迹
          ↓
       及时完成且通过校验？
          ├── 是：在安全动作边界切换到生成轨迹
          └── 否：继续固定动作
```

建议超时：

```toml
request_timeout_seconds = 1.5
background_timeout_seconds = 5.0
```

- 1.5秒内完成：允许当前动作使用。
- 超过1.5秒：当前动作不等待。
- 5秒内完成：可以存入缓存供下次使用。
- 超过5秒：取消任务并记录超时。

## 11. 动作切换时机

生成结果不能在任意帧直接替换当前轨迹。建议只允许在：

- 动作尚未正式开始时。
- entry结束、loop开始的显式边界。
- 当前动作完整结束后。
- MotionPlayer确认速度和加速度处于安全窗口时。

如果生成结果迟到，不应强制插入当前动作中段。

所有生成轨迹进入播放前，仍需构造：

```text
当前实际姿态 -> 生成轨迹首帧
```

的安全过渡段。

## 12. 缓存与实时化

在线LLM编排适合探索，不适合每次实时交互都重新运行。正式运行应优先查询缓存。

### 12.1 缓存键

```text
character_revision
+ action_code
+ intent_family
+ EUI_bucket
+ motion_dataset_revision
+ generator_revision
```

### 12.2 EUI分桶

第一版使用20点步长：

```text
0 / 20 / 40 / 60 / 80 / 100
```

例如：

```text
[72, 12, 88] -> [80, 20, 80]
```

### 12.3 运行逻辑

```text
motion_directive
  ↓
查缓存
  ├── 命中：加载并校验，目标低于50 ms
  └── 未命中：播放固定动作，后台生成并写缓存
```

缓存记录必须保存provenance和质量报告，不能只按文件名猜测来源。

## 13. 两个LLM的职责与演进

### 13.1 MVP阶段

暂时保留两个模型：

- SBA 4B：看图片和B/C/D，选择合法动作并生成`intent_text`。
- Acting Gene LLM：只把已批准的`intent_text`拆成动作原子。

Acting Gene不再接收原始感知，避免重新解释场景和改变动作方向。

### 13.2 正式实时阶段

让SBA 4B一次输出：

```json
{
  "action_code": "M1U0I1E1",
  "motion_intent": "开心而克制地回应比心",
  "target_eui": [80, 35, 90],
  "choreography_hint": {
    "structure": ["entry", "core", "release"],
    "repeat_budget": 1
  }
}
```

Acting Gene不再调用第二个LLM，而是确定性完成：

- 原子检索。
- phase结构组装。
- EUI参数投影。
- 轨迹与表情生成。
- 安全检查。

这样可以减少延迟、成本和语义漂移。

## 14. 配置设计

SBA新增：

```toml
[acting_gene]
enabled = false
endpoint = "http://127.0.0.1:6010"
request_timeout_seconds = 1.5
background_timeout_seconds = 5.0
cache_enabled = true
cache_directory = "runtime/acting_gene_cache"
execute_generated_motion = false
fallback_to_authored_action = true
require_controller_eligible = true
max_duration_seconds = 8.0
```

第一阶段必须保持：

```toml
execute_generated_motion = false
```

只在日志、API和仿真UI显示生成结果，不进入真实MotionPlayer。

## 15. 需要修改的文件

### 15.1 SBA仓库

建议新增：

```text
src/bangboo_agent/motion_directive.py
src/bangboo_agent/acting_gene_client.py
src/bangboo_agent/generated_motion.py
tests/test_motion_directive.py
tests/test_acting_gene_client.py
tests/test_generated_motion_gate.py
```

建议修改：

```text
src/bangboo_agent/experience.py
src/bangboo_agent/decision_service.py
src/bangboo_agent/motion.py
src/bangboo_agent/api.py
src/bangboo_agent/config.py
config/agent.toml
```

### 15.2 Acting Gene仓库

建议新增：

```text
service.py
schemas/motion_directive.schema.json
schemas/generated_motion.schema.json
tests/test_motion_service.py
```

建议修改：

```text
tools/nod_semantic_choreography_lib.py
tools/nod_sequence_generator_lib.py
```

新增重点不是重写现有生成算法，而是：

- 接受SBA硬约束。
- 提供稳定服务接口。
- 提供任务状态和取消能力。
- 返回可追踪的provenance。
- 隔离运行时输出目录。

## 16. 分阶段实施计划

### 阶段一：契约和观察模式

目标：打通SBA到Acting Gene的数据链，不执行生成动作。

工作：

- 实现`motion_directive`。
- 实现6010服务和客户端。
- 传递动作码、语义、EUI与硬约束。
- UI显示任务状态、候选原子和生成耗时。
- 固定动作照常播放。

验收：

- 决策与生成请求一一对应。
- 迟到结果不会覆盖新决策。
- 服务断开不影响SBA。
- 不允许跨M大类原子。

### 阶段二：仿真执行

目标：生成轨迹进入网页仿真，不进入真机。

工作：

- MotionPlayer增加生成轨迹输入。
- 支持7轴采样和Lottie轨道。
- 实现动作边界切换。
- 对比固定动作与生成动作。

验收：

- 无明显位置跳变。
- 表情与动作phase同步。
- 生成失败立即回退。
- 急停能够打断。

### 阶段三：缓存和实时化

目标：缓存命中时低延迟返回。

工作：

- EUI分桶缓存。
- 角色和数据集revision隔离。
- 缓存失效与清理。
- 记录P50/P90/P99。

验收：

- 缓存命中低于50 ms。
- 未命中不阻塞当前动作。
- 旧版本轨迹不会被错误复用。

### 阶段四：真机灰度

目标：只开放低风险生成动作。

工作：

- 基于真机能力标定q/v/a/jerk限制。
- 增加实际姿态到首帧的安全过渡。
- 先开放低能量M1/M2/M4。
- 最后评估M3和高能动作。

验收：

- 轨迹能被控制器稳定跟踪。
- 断连和急停始终回退。
- Acting Gene不能直接发布控制命令。

## 17. 日志与指标

SBA需要记录：

```text
request_id
selected_action
motion_intent
target_eui
cache_hit
generation_status
generation_latency_ms
selected_candidate_id
source_atom_ids
controller_eligible
fallback_reason
execution_source=generated/authored
```

关键指标：

| 指标 | 目标 |
|---|---:|
| 缓存命中耗时P90 | < 50 ms |
| 未命中请求对SBA决策线程阻塞 | 0 ms |
| 非法原子进入MotionPlayer | 0 |
| 生成失败固定动作回退率 | 100% |
| 急停打断成功率 | 100% |
| 迟到结果覆盖新动作 | 0 |

## 18. 失败场景与回退

| 失败场景 | 处理 |
|---|---|
| 6010不可连接 | 立即使用固定动作 |
| LLM超时 | 当前动作不等待，后台任务取消或缓存 |
| 返回JSON非法 | 拒绝结果并记录 |
| 原子越权 | 拒绝结果，不尝试执行 |
| 轨迹位置越限 | 固定动作回退 |
| 轨迹含NaN/Inf | 固定动作回退并标记严重错误 |
| request_id已过期 | 丢弃结果 |
| 当前动作已变化 | 丢弃结果 |
| 触摸消失但返回M3轨迹 | 丢弃结果 |
| 急停/跌落 | 取消生成任务并执行安全动作 |
| 缓存revision不一致 | 视为未命中，禁止加载 |

## 19. 不建议采用的方案

### 19.1 Acting Gene直接读取B/C/D

会造成两个决策中心，难以解释最终动作由谁决定，也容易绕过SBA安全状态机。

### 19.2 Acting Gene直接输出ROS2命令

生成器不能同时成为控制器。轨迹必须经过SBA和真实控制层安全门。

### 19.3 SBA同步等待三个候选全部生成

会把LLM和轨迹生成延迟直接叠加到交互体感，并可能再次阻塞WebSocket处理。

### 19.4 只靠提示词限制动作原子

提示词不能替代本地白名单校验。LLM输出必须视为不可信输入。

### 19.5 首版直接替换所有固定动作

缺少真机数据和长期测试。固定动作必须长期保留为稳定回退资源。

## 20. 推荐的最终形态

短期：

```text
SBA 4B选择固定动作
  -> Acting Gene后台生成增强轨迹
  -> 只在仿真观察
```

中期：

```text
缓存命中
  -> 使用生成轨迹
缓存未命中/生成失败
  -> 固定动作回退
```

长期：

```text
SBA 4B一次产生：
action_code + motion_intent + target_eui + choreography_hint
              ↓
Acting Gene确定性编译：
原子检索 + 参数化 + C²连接 + 表情轨道 + 安全诊断
              ↓
SBA安全校验 + MotionPlayer + 控制器
```

该方案既保留SBA已经验证的感知、会话、安全候选和回退体系，也能逐步利用Acting Gene的小样本参数化动作空间。最关键的是，任何阶段都不会因为生成服务不可用而失去基础动作能力。
