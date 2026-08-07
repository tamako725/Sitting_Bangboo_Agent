"""
线路E - 基于规则的动作决策引擎（不用LLM，纯规则版）

输入：线路B的VisionState + 线路C的AudioState（含C.5语义意图semantic_intent）
     + 线路D的TouchState/PhysicalState/SafetyState
输出：M行为通道(M1-M4，另有SAFETY_OVERRIDE/COMMAND_STOP两个不参与EUI的特殊通道)
     + E/U/I连续值与离散位 + 最终动作编码(如"M2U0I1E1") + 动作中文名

四层设计：
    1. EUIEngine：E/U/I连续数值更新(目标值平滑追赶) + 事件型信号瞬时跳变 + 离散化迟滞
    2. MResolver：M1/M2/M4判断规则(M3依赖线路D触觉数据，暂未接入，恒不触发)
    3. SemanticTransitionGuard：为睡眠唤醒和入睡降温插入必须完整经过的语义桥接动作
    4. ActionSelector：把M+EUI位组合成最终动作编码，带切换确认延迟+最短播放时长+优先级打断

C.5语义意图(12类)接入方式(按"这个分组在decision_engine里该怎么处理"分成5组)：
    安全直达(command_stop) -> 新增COMMAND_STOP通道，优先级仅次于物理安全事件，
        跳过EUI直接打断，见events["command_stop_just_detected"]和PRIORITY常量。
        没有直接复用safety_state：两者物理来源不同(一个是硬件安全信号，一个是
        用户语音)，分开更方便各自独立调试/加日志，但打断行为(立即抢占+短暂锁定)
        是同一套机制。
    行为指令(command) -> 不解析具体内容，只当成M2的强信号，复用keyword/gesture
        那套"强信号跳过eye_contact要求"机制，见MResolver._is_M2()。
    情绪修饰(greeting/praise/question/comfort_seeking/emotional_disclosure/
        touch_affection/teasing/goodbye) -> 统一走新增的_intent_delta()查表，
        贡献EUI target，跟speech_emotion/face_emotion同一条处理路径。
        (question按"用户在尝试互动"处理，本引擎不做真正问答)
    环境线索(environmental_play) -> 跟beat_detected一样，参与M1的"环境target"
        判断，见events["environmental_play_just_detected"]。
    无信息(unknown) -> 不产生任何贡献，环境线索里的默认兜底也一样不产生贡献。

当前已知限制：
    - M3(接触反馈)恒不触发，等线路D的touch_state接入后补上
    - speech_directed_to_robot 还是C线占位实现，M2判断里用keyword+gesture+command
      意图做强信号，speech_detected+eye_contact做弱信号顶替，等C线做好这个字段后
      应该替换掉弱信号判断
    - 安全反射层(safety_state)是占位参数，等线路D接入后补上真实触发逻辑
    - _intent_delta()里的数值都是占位版本，没有实测校准过
    - M2的强/弱信号需要连续满足M2_CONFIRM_SECONDS(0.5秒)才真正触发，避免手势/关键词
      刚检测到那一帧就立刻抢断当前动作(M2优先级高于M1/M4，会被ActionSelector立即
      放行，不经过正常的切换确认延迟，所以这道确认延迟只能在MResolver这一层自己加)
    - E/U的迟滞阈值已从跟I共用的55/45调整为E:38/33、U:33/23，原因是I的target天花板
      明显高于E/U(primary_user_detected单独就能到60)，共用一套阈值会导致I比E/U
      容易触发得多；这几个数字是按"单一典型信号该不该独立触发"反推出来的起点值，
      还没有实测校准过
    - M3现在由touch_state.touch_detected(D.2手指触摸) 或 physical_state.physical_state
      为"being_carried"/"shaking"(D.3抱起/晃动) 任一触发，两者不区分优先级。
      _physical_state_delta()里being_carried/shaking对EUI的贡献数值也是占位版本，
      没有实测校准过。fall_detected不经过这里，直接接SAFETY_OVERRIDE。
"""

import time
import random


# ========== 配置常量 ==========

# EUI基线（无输入时的静息值）
E_BASELINE, U_BASELINE, I_BASELINE = 36.0, 15.0, 40.0

# 持续信号追赶速度(base分量)：E/U/I分别独立，且上升/下降也分别独立，一共6个参数。
# 现在全部先给一样的初始值(跟之前统一的EUI_PURSUIT_ALPHA相同)，
# 后续根据实际测试效果，各维度、各方向都可以单独调，互不影响。
E_PURSUIT_RISE_ALPHA = 0.0075
E_PURSUIT_FALL_ALPHA = 0.0075
U_PURSUIT_RISE_ALPHA = 0.0075
U_PURSUIT_FALL_ALPHA = 0.0075
I_PURSUIT_RISE_ALPHA = 0.0075
I_PURSUIT_FALL_ALPHA = 0.0075

# 事件跳变后的回落速度(excess分量)：E/U/I分别独立，一共3个参数。
# 同样先给一样的初始值(跟之前统一的EUI_EVENT_DECAY_ALPHA相同)。
E_EVENT_DECAY_ALPHA = 0.15
U_EVENT_DECAY_ALPHA = 0.15
I_EVENT_DECAY_ALPHA = 0.15

# 离散化(0/1)的双阈值迟滞，E/U/I分别独立，一共6个参数。
# E/U已按实测调整：I的target天花板明显高于E/U(primary_user_detected单独就能到60)，
# 之前三个维度共用55/45时，I很容易越过阈值，E/U的典型单一信号却够不到，
# 导致U1/E1两个bit比I1难触发得多。现在E/U分别下调，让各自"一个典型强信号"
# 能独立越过up阈值(E:happy/surprise单独=50；U:fear/disgust单独=35、too_close单独=40)，
# 同时较弱的信号(比如teasing单独只贡献U+10)不会误触发。
E_HYSTERESIS_UP = 38.0
E_HYSTERESIS_DOWN = 36.5
U_HYSTERESIS_UP = 33.0
U_HYSTERESIS_DOWN = 23.0
I_HYSTERESIS_UP = 55.0
I_HYSTERESIS_DOWN = 45.0

# 事件型信号(只在触发的那一帧为True)对当前值的瞬时跳变幅度，跳完之后靠事件回落速度自然回落
LOUD_NOISE_U_BUMP = 30.0
KEYWORD_I_BUMP = 20.0
GESTURE_I_BUMP = 15.0

# 动作切换保护参数
ACTION_SWITCH_CONFIRM_SECONDS = 0.6   # 同/低优先级动作，duration播完之后，新状态还要再稳定这么久才确认切换
                                       # (在“动作播完”这个大门槛之上，再加一道小防抖，避免刚播完那一刻
                                       #  恰好赶上噪声帧，防止误切)
M2_CONFIRM_SECONDS = 0.5   # M2的强/弱信号(关键词/command/挥手/伸手/说话+对视)必须连续满足这么久，
                            # 才真正判定进入M2，而不是一检测到就立刻切换。
                            # 原因：M2优先级高于M1/M4，ActionSelector对"更高优先级"的切换是立即
                            # 生效、不经过任何防抖的(见ActionSelector.update()里的immediate override
                            # 分支)，如果MResolver这边不自己加一道确认延迟，M2会在信号刚出现的
                            # 那一帧瞬间抢断当前动作，显得"抢答"——尤其是挥手/伸手这种手势信号，
                            # 稍微一晃就立刻打断，体验上过于敏感。

# 每个动作的执行时长(秒)。大部分仍是占位值3秒；已有明确动画时长的动作可在这里
# 单独校准，后续替换资产时直接改对应数字即可，不用动其他代码。
# 同优先级/更低优先级的候选动作，必须等当前动作的这个时长播完，才有资格被切换；
# 更高优先级(比如安全反射层)可以无视这个时长立即打断，见ActionSelector.update()。
ACTION_DURATIONS = {
    "M1U0I0E0": 3.0,  # 低能主动环境确认
    "M1U0I0E1": 3.0,  # 主动发现感
    "M1U0I1E0": 3.0,  # 温和找人
    "M1U0I1E1": 3.0,  # 主动邀请关注
    "M1U1I0E0": 3.0,  # 谨慎环境确认
    "M1U1I0E1": 3.0,  # 紧张确认来源
    "M1U1I1E0": 10.46,  # 害羞偷看：251帧 / 约24fps
    "M1U1I1E1": 16.71,  # 害羞主动发起：401帧 / 约24fps
    "M2U0I0E0": 3.0,  # 低强度接收
    "M2U0I0E1": 3.0,  # 短促确认
    "M2U0I1E0": 3.0,  # 温柔回应
    "M2U0I1E1": 3.0,  # 积极回应
    "M2U1I0E0": 3.0,  # 生气回应
    "M2U1I0E1": 3.0,  # 紧张确认来源
    "M2U1I1E0": 3.0,  # 谨慎但想回应
    "M2U1I1E1": 3.0,  # 被cue到的慌张害羞
    "M3U0I0E0": 3.0,  # 接受触碰
    "M3U0I0E1": 3.0,  # 被碰确认
    "M3U0I1E0": 3.0,  # 抚摸融化
    "M3U0I1E1": 3.0,  # 享受互动
    "M3U1I0E0": 3.0,  # 不舒服收缩
    "M3U1I0E1": 3.0,  # 短促回避
    "M3U1I1E0": 3.0,  # 害羞接受
    "M3U1I1E1": 3.0,  # 慌张被摸
    "M4U0I0E0": 3.0,  # 睡觉
    "M4U0I0E1": 3.0,  # 待机
    "M4U0I1E0": 8.0,  # 半梦半醒：覆盖睡觉渐出、完整渐入，并进入一段稳定循环
    "M4U0I1E1": 3.0,  # 安静陪伴
    "M4U1I0E0": 3.0,  # 厌倦休息
    "M4U1I0E1": 3.0,  # 不安待机
    "M4U1I1E0": 3.0,  # 装睡偷看
    "M4U1I1E1": 3.0,  # 犹豫陪伴
}
SAFETY_OVERRIDE_DURATION = 0.5   # 安全反射层不是"动画"，给个很短的最短锁定时间，
                                  # 只为避免安全信号本身闪烁导致跳变，不应该卡在这里太久
COMMAND_STOP_OVERRIDE_DURATION = 0.5   # 语音"停止"指令的最短锁定时间，跟SAFETY_OVERRIDE
                                  # 初始值一样，但独立配置，方便后续分别调优——物理安全
                                  # 事件和用户主动喊停，锁定时间不一定该一样长
DEFAULT_ACTION_DURATION = 3.0    # 兜底默认值，理论上不会用到(32个动作都在表里)

# 优先级(数字越小优先级越高)，高优先级可以立即打断低优先级正在播的动作
PRIORITY = {
    "SAFETY_OVERRIDE": 0,
    "COMMAND_STOP": 1,   # 用户语音明确要求停止，优先级仅次于物理安全事件，
                          # 高于M3(触觉)/M2/M1/M4
    "M3": 2,
    "M2": 3,
    "M1": 4,
    "M4": 5,
}

# 睡眠语义桥接：正常交互不能从睡觉直接进入E1+I1，也不能从高兴奋动作直接睡觉。
# 桥接动作时长直接复用ACTION_DURATIONS，动画时长调整后规则会自动跟随。
SLEEP_ACTION_CODE = "M4U0I0E0"
WAKE_BRIDGE_ACTION_CODE = "M4U0I1E0"       # 半梦半醒：低兴奋唤醒
COOLDOWN_BRIDGE_ACTION_CODE = "M4U0I1E1"   # 安静陪伴：入睡前降温
URGENT_ACTION_CODES = ("SAFETY_OVERRIDE", "COMMAND_STOP")

# ---------- M4空闲随机切换(保留但不打断睡觉) ----------
# 睡觉(M4U0I0E0)是稳定休息态：自然进入后必须一直保持，直到被M1/M2/M3/安全事件/
# 语音停止等真实输入打断。不能为了展示效果自动切回待机，否则动作库会播放睡觉渐出，
# 之后再重新渐入，看起来像在循环"渐入-循环-渐出"。
#
# 下面几个随机切换参数保留给以后若需要"非睡觉M4动作"之间做展示轮换使用；当前
# M4_IDLE_CYCLE_ENABLED 默认为False，M4IdleCycler.update() 会直接返回自然动作码。
M4_IDLE_CYCLE_ENABLED = False
M4_IDLE_CYCLE_MIN_LOOPS = 15   # 重新掷骰子前，当前动作至少要完整循环这么多次(随机范围下限)
M4_IDLE_CYCLE_MAX_LOOPS = 25   # 随机范围上限
                                # (按3秒占位时长算，15-25次约等于45-75秒，落在"分钟级"区间；
                                #  等真实时长替换占位值后，实际等待秒数会自动按比例调整)
M4_IDLE_CYCLE_WEIGHTS = {
    "M4U0I0E0": 0.30,  # 睡觉
    "M4U0I0E1": 0.50,  # 待机
    "M4U0I1E1": 0.20,  # 安静陪伴
}

# 32种动作母型的中文名称(来自产品文档)
ACTION_NAMES = {
    "M1U0I0E0": "低能主动环境确认",
    "M1U0I0E1": "主动发现感",
    "M1U0I1E0": "温和找人",
    "M1U0I1E1": "主动邀请关注",
    "M1U1I0E0": "谨慎环境确认",
    "M1U1I0E1": "紧张确认来源",
    "M1U1I1E0": "害羞偷看",
    "M1U1I1E1": "害羞主动发起",
    "M2U0I0E0": "低强度接收",
    "M2U0I0E1": "短促确认",
    "M2U0I1E0": "温柔回应",
    "M2U0I1E1": "积极回应",
    "M2U1I0E0": "生气回应",
    "M2U1I0E1": "紧张确认来源",
    "M2U1I1E0": "谨慎但想回应",
    "M2U1I1E1": "被cue到的慌张害羞",
    "M3U0I0E0": "接受触碰",
    "M3U0I0E1": "被碰确认",
    "M3U0I1E0": "抚摸融化",
    "M3U0I1E1": "享受互动",
    "M3U1I0E0": "不舒服收缩",
    "M3U1I0E1": "短促回避",
    "M3U1I1E0": "害羞接受",
    "M3U1I1E1": "慌张被摸",
    "M4U0I0E0": "睡觉",
    "M4U0I0E1": "待机",
    "M4U0I1E0": "半梦半醒",
    "M4U0I1E1": "安静陪伴",
    "M4U1I0E0": "厌倦休息",
    "M4U1I0E1": "不安待机",
    "M4U1I1E0": "装睡偷看",
    "M4U1I1E1": "犹豫陪伴",
}


ACTION_AUDIO_ID_MAP = {
    # This table mirrors the first MP3 in each action's MUSIC directory.
    # Actions without an MP3 are intentionally absent and report audio_id=None.
    "M1U0I0E1": 1,
    "M1U0I1E0": 5,
    "M1U0I1E1": 1,
    "M1U1I0E0": 11,
    "M1U1I0E1": 12,
    "M1U1I1E0": 9,
    "M2U0I0E1": 12,
    "M2U0I1E0": 1,
    "M2U0I1E1": 2,
    "M2U1I0E0": 11,
    "M2U1I0E1": 15,
    "M2U1I1E1": 9,
    "M3U0I0E0": 10,
    "M3U0I0E1": 10,
    "M3U0I1E0": 14,
    "M3U0I1E1": 4,
    "M3U1I0E0": 16,
    "M3U1I0E1": 15,
    "M3U1I1E0": 17,
    "M3U1I1E1": 9,
    "M4U0I0E0": 14,
    "M4U0I0E1": 1,
    "M4U0I1E0": 18,
    "M4U0I1E1": 12,
    "M4U1I0E0": 11,
    "M4U1I0E1": 16,
    "M4U1I1E0": 13,
    "M4U1I1E1": 13,
}


def action_code_to_audio_id(action_code: str | None):
    """按动作码映射音频编号。未配置映射则返回 None。"""
    if not isinstance(action_code, str):
        return None
    return ACTION_AUDIO_ID_MAP.get(action_code)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _pursue(current, target, rise_alpha, fall_alpha):
    """
    朝目标值追赶：目标比当前值高，用rise_alpha(上升速度)；
    目标比当前值低，用fall_alpha(下降速度)。两个方向速度可以不一样。
    """
    alpha = rise_alpha if target >= current else fall_alpha
    return current + (target - current) * alpha


def _emotion_delta(emotion):
    """
    情绪类别到(E增量, U增量)的映射，语音情绪(线路C)和表情识别(线路B)共用同一套逻辑，
    两个信号源各自独立调用，效果是叠加的(比如语音和表情都判断出高兴，会比只有一个更强)。

    设计依据：
    - happy/surprise：明显的高激活正面情绪，只推E，不推U
    - sad：低激活负面情绪，E往下拉
    - neutral：平淡/看不出明显情绪，不产生任何贡献——这是"没有信息"，不是"低落"，
      不应该主动把E往下拉
    - angry：既是高激活(推E)，又带负面色彩(推U)——这个原本只在注释里提到过，
      之前的实现只处理了E那一半，这次一并补上U这一半
    - fear/disgust：这两个之前完全没被处理过(既不影响E也不影响U)，
      这次按"不安类情绪"补上，只推U，不推E
    - unknown/其他：不产生任何影响
    """
    if emotion in ("happy", "surprise"):
        return 15, 0
    if emotion == "sad":
        return -10, 0
    if emotion == "angry":
        return 10, 15
    if emotion in ("fear", "disgust"):
        return 0, 20
    return 0, 0


def _intent_delta(semantic_intent):
    """
    语义意图(线路C.5)到(E增量, U增量, I增量)的映射，只覆盖"情绪修饰类"的8个intent：
    greeting/praise/question/comfort_seeking/emotional_disclosure/touch_affection/
    teasing/goodbye。

    command/command_stop不走这里(见MResolver单独处理)；environmental_play/unknown
    不产生任何贡献，跟_emotion_delta()的unknown分支一样，没匹配到就返回全0，不编造数值。

    以下数值都是占位版本，按类别语义直觉写的，没有用真实交互数据校准过：
    - greeting：轻度社交接触，只推I小幅上升
    - praise：正向反馈，I明显上升，E也跟着上升，U略降(被认可，感觉更安全)
    - question：这个引擎不做真正问答，question唯一的价值是"有人在尝试互动"，
      按跟greeting同等的轻度社交信号处理
    - comfort_seeking：用户在寻求安慰，I应该明显上升(要更专注地响应对方)，
      E略降(表现得沉稳而不是兴奋)，U不变
    - emotional_disclosure：用户在倾诉，具体是开心还是难过这个类别本身分不出来
      (那是speech_emotion该管的事)，这里只贡献一个中等的I上升，代表"在认真听"
    - touch_affection：语言上的亲昵表达(配合触摸动作说的话，比如"抱抱我")，
      I和E都上升，U下降(放松、被信任的状态)
    - teasing：调戏/逗弄，"略警觉+想回应"：U小幅上升(警觉)，I也上升(想回应)
    - goodbye：道别，交互要结束了，I下降(收束注意力)，E略降(平静下来)
    """
    if semantic_intent == "greeting":
        return 0, 0, 10
    if semantic_intent == "praise":
        return 10, -5, 15
    if semantic_intent == "question":
        return 0, 0, 10
    if semantic_intent == "comfort_seeking":
        return -5, 0, 15
    if semantic_intent == "emotional_disclosure":
        return 0, 0, 10
    if semantic_intent == "touch_affection":
        return 10, -10, 15
    if semantic_intent == "teasing":
        return 0, 10, 10
    if semantic_intent == "goodbye":
        return -5, 0, -15
    return 0, 0, 0


def _physical_state_delta(physical_state):
    """
    D.3物理状态(线路D的IMU姿态/运动感知)到(E增量, U增量, I增量)的映射，
    只覆盖being_carried/shaking这两个值，fall_detected不走这里(直接接
    SAFETY_OVERRIDE，跳过EUI，见MResolver)，idle不产生任何贡献。

    以下数值都是占位版本，没有用真实抱起/摇晃数据校准过：
    - being_carried(正在被抱起/搬动)：脱离了平稳的地面支撑，带来一定的空间
      不确定感，U小幅上升；同时这是一次明显的身体互动，I也跟着上升；
      E小幅上升(有事情正在发生，稍微更活跃一点)
    - shaking(明显的晃动)：比being_carried更剧烈的扰动，U上升幅度更大
      (更强的物理不安感)，I也上升(更强的刺激)，E同样上升(更高唤醒)
    """
    if physical_state == "being_carried":
        return 5, 10, 10
    if physical_state == "shaking":
        return 10, 20, 15
    return 0, 0, 0


def _duration_of(code):
    """查表得到某个动作编码的执行时长(秒)，SAFETY_OVERRIDE/COMMAND_STOP单独处理"""
    if code == "SAFETY_OVERRIDE":
        return SAFETY_OVERRIDE_DURATION
    if code == "COMMAND_STOP":
        return COMMAND_STOP_OVERRIDE_DURATION
    return ACTION_DURATIONS.get(code, DEFAULT_ACTION_DURATION)


def _weighted_random_choice(weights_dict):
    codes = list(weights_dict.keys())
    weights = list(weights_dict.values())
    return random.choices(codes, weights=weights, k=1)[0]


def _to_bit(value, prev_bit, threshold_up, threshold_down):
    """双阈值迟滞离散化，避免数值在阈值附近来回抖动导致bit跟着抖"""
    if prev_bit == 0 and value >= threshold_up:
        return 1
    if prev_bit == 1 and value <= threshold_down:
        return 0
    return prev_bit


class EUIEngine:
    """
    E/U/I 连续数值引擎。
    最终数值 = base分量 + excess分量，两者各自独立，速度可以分别调，
    且E/U/I三个维度、上升/下降两个方向，全部是独立参数(现在先给一样的初始值，后续分别调)：
    - base分量：朝目标值(target)追赶，速度由 E/U/I_PURSUIT_RISE_ALPHA(上升) 和
      E/U/I_PURSUIT_FALL_ALPHA(下降) 分别控制，管"整体氛围"变化快慢
      (比如有没有人在场、离得远近这类持续信号)。
    - excess分量：事件跳变(比如巨响)时，多出来的部分记在这里，朝0单独衰减，
      速度由 E/U/I_EVENT_DECAY_ALPHA 分别控制，管"一次性刺激的余韵持续多久"。
    一共9个独立速度参数(3维度 × 上升/下降/事件回落)，互不干扰，
    可以配出"整体氛围变化很慢但被吓一下能很快平静"这类不对称效果。
    最后离散化成0/1，用双阈值迟滞防抖。
    """

    def __init__(self):
        self.E_base = float(E_BASELINE)
        self.U_base = float(U_BASELINE)
        self.I_base = float(I_BASELINE)
        self.E_excess = 0.0
        self.U_excess = 0.0
        self.I_excess = 0.0

        E0, U0, I0 = self._combined()
        self.E_bit = 1 if E0 >= E_HYSTERESIS_UP else 0
        self.U_bit = 1 if U0 >= U_HYSTERESIS_UP else 0
        self.I_bit = 1 if I0 >= I_HYSTERESIS_UP else 0

    def _combined(self):
        """base+excess合成后的当前值，仅在输出时clamp到0-100，不约束内部分量本身"""
        return (
            _clamp(self.E_base + self.E_excess, 0, 100),
            _clamp(self.U_base + self.U_excess, 0, 100),
            _clamp(self.I_base + self.I_excess, 0, 100),
        )

    def _compute_targets(self, vision_state, audio_state, physical_state):
        target_E, target_U, target_I = float(E_BASELINE), float(U_BASELINE), float(I_BASELINE)

        # --- I：社交互动兴趣 ---
        if vision_state.get("primary_user_detected"):
            target_I += 20
        if vision_state.get("eye_contact"):
            target_I += 15
        if vision_state.get("distance_trend") == "approaching":
            target_I += 10

        # --- U：不安度 ---
        if vision_state.get("distance_level") == "too_close":
            target_U += 25
        if not vision_state.get("person_present"):
            target_U -= 10  # 独处没有社交压力，U应该更低而不是更高

        # --- E/U：情绪来源，语音情绪(线路C)和表情识别(线路B)各自独立贡献，效果叠加 ---
        speech_e_delta, speech_u_delta = _emotion_delta(audio_state.get("speech_emotion"))
        face_e_delta, face_u_delta = _emotion_delta(vision_state.get("face_emotion"))
        target_E += speech_e_delta + face_e_delta
        target_U += speech_u_delta + face_u_delta

        # --- E/U/I：语义意图(线路C.5)，只有"情绪修饰类"的8个intent会走到这里贡献非零值，
        #     command/command_stop/environmental_play/unknown见_intent_delta()说明 ---
        intent_e_delta, intent_u_delta, intent_i_delta = _intent_delta(audio_state.get("semantic_intent"))
        target_E += intent_e_delta
        target_U += intent_u_delta
        target_I += intent_i_delta

        # --- E/U/I：D.3物理状态(being_carried/shaking)，fall_detected不走这里
        #     (直接接SAFETY_OVERRIDE)，idle不产生贡献 ---
        physical_label = physical_state.get("physical_state") if physical_state else None
        phys_e_delta, phys_u_delta, phys_i_delta = _physical_state_delta(physical_label)
        target_E += phys_e_delta
        target_U += phys_u_delta
        target_I += phys_i_delta

        return (
            _clamp(target_E, 0, 100),
            _clamp(target_U, 0, 100),
            _clamp(target_I, 0, 100),
        )

    def update(self, vision_state, audio_state, events, physical_state=None):
        """
        vision_state: 线路B的VisionState
        audio_state: 线路C的AudioState
        physical_state: 线路D.3的物理状态字典({"physical_state": "idle"/"being_carried"/
            "shaking"/"fallen", ...}），不传则等同于没有D线数据，不产生任何EUI贡献
        events: dict，事件型信号，只在触发的那一帧为True，例如：
            {"loud_noise": bool, "keyword_just_detected": bool, "gesture_just_detected": bool,
             "command_stop_just_detected": bool, "environmental_play_just_detected": bool}
            (后两个是C.5语义意图新增的，只在MResolver里用来判断M，不在EUIEngine这里
            产生任何数值贡献——语义意图对EUI的贡献走的是_intent_delta()查表，
            通过audio_state["semantic_intent"]这个持续状态计算target，不是事件跳变)
        返回当前的E/U/I连续值和离散位
        """
        target_E, target_U, target_I = self._compute_targets(vision_state, audio_state, physical_state)

        # 第一层：base分量朝目标值追赶，E/U/I分别用各自的上升/下降速度
        self.E_base = _pursue(self.E_base, target_E, E_PURSUIT_RISE_ALPHA, E_PURSUIT_FALL_ALPHA)
        self.U_base = _pursue(self.U_base, target_U, U_PURSUIT_RISE_ALPHA, U_PURSUIT_FALL_ALPHA)
        self.I_base = _pursue(self.I_base, target_I, I_PURSUIT_RISE_ALPHA, I_PURSUIT_FALL_ALPHA)

        # 第二层：excess分量朝0单独衰减，E/U/I分别用各自的事件回落速度
        self.E_excess += (0.0 - self.E_excess) * E_EVENT_DECAY_ALPHA
        self.U_excess += (0.0 - self.U_excess) * U_EVENT_DECAY_ALPHA
        self.I_excess += (0.0 - self.I_excess) * I_EVENT_DECAY_ALPHA

        # 第三层：事件型信号，直接加到excess分量上，不等衰减
        if events.get("loud_noise"):
            self.U_excess += LOUD_NOISE_U_BUMP
        if events.get("keyword_just_detected"):
            self.I_excess += KEYWORD_I_BUMP
        if events.get("gesture_just_detected"):
            self.I_excess += GESTURE_I_BUMP

        E, U, I = self._combined()

        # 第四层：离散化，双阈值迟滞
        self.E_bit = _to_bit(E, self.E_bit, E_HYSTERESIS_UP, E_HYSTERESIS_DOWN)
        self.U_bit = _to_bit(U, self.U_bit, U_HYSTERESIS_UP, U_HYSTERESIS_DOWN)
        self.I_bit = _to_bit(I, self.I_bit, I_HYSTERESIS_UP, I_HYSTERESIS_DOWN)

        return {
            "E": round(E, 1), "U": round(U, 1), "I": round(I, 1),
            "E_bit": self.E_bit, "U_bit": self.U_bit, "I_bit": self.I_bit,
        }


class MResolver:
    """
    M行为通道判断。
    优先级：SAFETY_OVERRIDE > COMMAND_STOP(语音停止) > M3(接触反馈) > M2(非接触反馈)
           > M1(主动注意) > M4(休息，默认兜底)
    M3由touch_state(D.2手指触摸) 或 physical_state(D.3抱起/晃动) 任一触发。
    """

    def __init__(self):
        self.prev_beat_detected = False
        self.m2_candidate_since = None  # M2强/弱信号从什么时候开始连续满足，用于M2_CONFIRM_SECONDS确认延迟

    def resolve(self, vision_state, audio_state, touch_state, safety_state, events, now, physical_state=None):
        if safety_state and safety_state.get("is_triggered"):
            return "SAFETY_OVERRIDE"

        # 用户语音明确要求停止，跳过EUI直接打断，优先级仅次于物理安全事件。
        # 用一次性事件标志(跟keyword_just_detected同一个模式)，不检查
        # audio_state["semantic_intent"]这个持续状态本身——避免ASR结果在两次
        # 说话之间还留着"command_stop"这个旧值时，被反复重新触发。
        if events.get("command_stop_just_detected"):
            return "COMMAND_STOP"

        # M3：手指触摸(D.2) 或 D.3判定为"正在被抱起/搬动"或"正在被晃动"，两者任一满足即可。
        # fall_detected不在这里处理(那个已经直接接SAFETY_OVERRIDE了，优先级更高，
        # 走到这里之前就已经return掉了)。
        touch_active = touch_state and touch_state.get("touch_detected")
        physical_label = physical_state.get("physical_state") if physical_state else None
        physical_active = physical_label in ("being_carried", "shaking")
        if touch_active or physical_active:
            return "M3"

        # M2需要强/弱信号连续满足M2_CONFIRM_SECONDS才真正触发，见该常量的注释说明，
        # 避免手势/关键词刚检测到那一帧就立刻抢断当前动作。
        is_m2_signal = self._is_M2(vision_state, audio_state)
        if is_m2_signal:
            if self.m2_candidate_since is None:
                self.m2_candidate_since = now
            if now - self.m2_candidate_since >= M2_CONFIRM_SECONDS:
                return "M2"
            # 信号还没持续够，先不算数，继续往下走M1/M4判断
        else:
            self.m2_candidate_since = None

        beat_detected = audio_state.get("beat_detected", False)
        beat_just_started = beat_detected and not self.prev_beat_detected
        self.prev_beat_detected = beat_detected

        has_target = (
            vision_state.get("primary_user_detected", False)
            or vision_state.get("distance_trend") == "approaching"
            or events.get("loud_noise", False)
            or beat_just_started
            or events.get("environmental_play_just_detected", False)
        )
        if has_target:
            return "M1"

        return "M4"

    def _is_M2(self, vision_state, audio_state):
        if not vision_state.get("primary_user_detected"):
            return False

        # 强信号：本身已经足够明确，不需要眼神接触佐证。
        # semantic_intent=="command"跟keyword/gesture走同一条强信号路径——
        # 不解析command具体说的是什么，只当成"这是一句行为指令"的信号本身。
        strong_cue = (
            audio_state.get("keyword", "none") != "none"
            or vision_state.get("gesture") in ("wave", "reach")
            or audio_state.get("semantic_intent") == "command"
        )
        if strong_cue:
            return True

        # 弱信号：speech_detected本身不知道是不是在跟它说话
        # (speech_directed_to_robot还是C线占位实现)，需要eye_contact辅助佐证
        weak_cue = audio_state.get("speech_detected", False) and vision_state.get("eye_contact", False)
        return weak_cue


def build_action_code(m, eui_bits):
    """把 M + (E_bit,U_bit,I_bit) 拼成动作编码字符串，比如"M2U0I1E1"。
    SAFETY_OVERRIDE/COMMAND_STOP这两个特殊通道不参与EUI，直接原样返回"""
    if m in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
        return m
    return f"{m}U{eui_bits['U_bit']}I{eui_bits['I_bit']}E{eui_bits['E_bit']}"


class M4IdleCycler:
    """
    M4空闲展示轮换器。

    睡觉(M4U0I0E0)不参与展示轮换。只要自然状态是睡觉，就直接保持睡觉，
    让动作库停留在睡觉loop；离开睡觉只能来自上层真实输入导致的动作码变化。
    """

    def __init__(self):
        self.sleep_since = None
        self.cycling_active = False
        self.cycle_started_at = None    # 当前选中的动作从什么时候开始算循环次数
        self.current_override_code = None
        self.loops_target = None        # 这一轮需要循环满几次才重新掷骰子(随机数，每次重掷后重新抽一次)

    def reset(self):
        self.sleep_since = None
        self.cycling_active = False
        self.cycle_started_at = None
        self.current_override_code = None
        self.loops_target = None

    def _reroll(self, now):
        self.current_override_code = _weighted_random_choice(M4_IDLE_CYCLE_WEIGHTS)
        self.cycle_started_at = now
        self.loops_target = random.randint(M4_IDLE_CYCLE_MIN_LOOPS, M4_IDLE_CYCLE_MAX_LOOPS)

    def update(self, m, natural_code, now):
        """
        m: 这一刻resolve出来的M
        natural_code: EUI位算出来的原始动作编码(还没被这里覆盖过)
        返回: 最终应该使用的动作编码(可能是原始的，也可能是随机覆盖后的)
        """
        if m != "M4":
            self.reset()
            return natural_code

        if not M4_IDLE_CYCLE_ENABLED or natural_code == "M4U0I0E0":
            self.reset()
            return natural_code

        if not self.cycling_active:
            # 当前保留给未来非睡觉M4轮换；默认不会从睡觉态触发。
            if self.sleep_since is None:
                self.sleep_since = now
            current_duration = _duration_of(natural_code)
            loops_elapsed = (now - self.sleep_since) / current_duration if current_duration > 0 else 0
            if loops_elapsed < M4_IDLE_CYCLE_MIN_LOOPS:
                return natural_code

            self.cycling_active = True
            self._reroll(now)
            return self.current_override_code

        # 已经在随机模式中，检查当前选中动作是否已经循环满它自己的随机目标次数
        current_duration = _duration_of(self.current_override_code)
        loops_elapsed = (now - self.cycle_started_at) / current_duration if current_duration > 0 else 0
        if loops_elapsed >= self.loops_target:
            self._reroll(now)

        return self.current_override_code


def _is_e1_i1_action(code):
    """E1+I1是需要经过唤醒/降温桥接的高兴奋组合。"""
    return code.startswith("M") and "I1" in code and code.endswith("E1")


class SemanticTransitionGuard:
    """
    在自然目标和ActionSelector之间插入两条语义约束：

    1. 离开睡觉后，必须完整经过一个非E1+I1动作，才能进入E1+I1。
       如果第一个目标已经是E1+I1，则插入“半梦半醒”；否则第一个低兴奋目标
       本身就是唤醒动作，并被保持一个完整配置时长。
    2. 高兴奋动作不能直接进入睡觉，先插入“安静陪伴”。安静陪伴到睡觉是
       同优先级切换，ActionSelector会保证它完整播放到下一循环边界。

    SAFETY_OVERRIDE和COMMAND_STOP始终绕过桥接，保留紧急打断能力。
    """

    def __init__(self):
        self._mode = None
        self._bridge_code = None
        self._bridge_started_at = None

    def reset(self):
        self._mode = None
        self._bridge_code = None
        self._bridge_started_at = None

    def _start(self, mode, bridge_code):
        self._mode = mode
        self._bridge_code = bridge_code
        self._bridge_started_at = None

    def _update_wake_bridge(self, current_code, desired_code, current_started_at, now):
        if desired_code == SLEEP_ACTION_CODE:
            self.reset()
            return desired_code

        if current_code != self._bridge_code:
            return self._bridge_code

        if self._bridge_started_at is None:
            self._bridge_started_at = current_started_at

        bridge_duration = _duration_of(self._bridge_code)
        if now - self._bridge_started_at < bridge_duration:
            return self._bridge_code

        self.reset()
        return desired_code

    def _update_cooldown_bridge(self, current_code, desired_code):
        if desired_code != SLEEP_ACTION_CODE:
            self.reset()
            return desired_code

        if current_code != self._bridge_code:
            return self._bridge_code

        # 从安静陪伴到睡觉是同M、同优先级切换；此处放行后，ActionSelector仍会
        # 等候候选稳定和下一循环边界，因此安静陪伴至少完整播放一轮。
        self.reset()
        return desired_code

    def update(self, current_code, desired_code, current_started_at, now):
        if desired_code in URGENT_ACTION_CODES:
            self.reset()
            return desired_code

        if self._mode == "wake":
            return self._update_wake_bridge(current_code, desired_code, current_started_at, now)
        if self._mode == "cooldown":
            return self._update_cooldown_bridge(current_code, desired_code)

        if current_code == SLEEP_ACTION_CODE and desired_code != SLEEP_ACTION_CODE:
            bridge_code = (
                WAKE_BRIDGE_ACTION_CODE
                if _is_e1_i1_action(desired_code)
                else desired_code
            )
            self._start("wake", bridge_code)
            return bridge_code

        current_is_high_excitation = (
            _is_e1_i1_action(current_code)
            and current_code != COOLDOWN_BRIDGE_ACTION_CODE
        )
        if current_is_high_excitation and desired_code == SLEEP_ACTION_CODE:
            self._start("cooldown", COOLDOWN_BRIDGE_ACTION_CODE)
            return COOLDOWN_BRIDGE_ACTION_CODE

        return desired_code


class ActionSelector:
    """
    接收外部已经算好的目标动作编码(默认就是EUI位算出来的自然动作码)，
    做切换确认+循环边界保护，避免状态抖动/动画在循环播放中途被打断，
    同时允许高优先级立即打断低优先级。

    "循环边界保护"具体是：动作是循环播放的，同/低优先级的切换不能只是"过了一轮时长就行"——
    因为切换确认还需要额外等ACTION_SWITCH_CONFIRM_SECONDS，这段等待很可能落在
    第二轮循环播放到一半的位置，如果这时候真的切换，就把第二轮从中间打断了。
    所以真正切换的时机，必须是"已经完整播完了新一轮循环的那一刻"(循环次数发生进位的那一帧)，
    而不是"随便什么时候，只要已经过了至少一轮时长"。
    """

    def __init__(self):
        self.current_action_code = "M4U0I0E1"  # 默认待机
        self.action_started_at = 0.0
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0  # 当前动作已经完整播完过几轮循环，用于检测"刚跨过一个循环边界"

    def _priority_of(self, code):
        if code in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
            m = code
        else:
            m = code.split("U")[0]
        return PRIORITY.get(m, PRIORITY["M4"])

    def update(self, code, now):
        if code == self.current_action_code:
            self.pending_code = None
            return self._result(now)

        current_priority = self._priority_of(self.current_action_code)
        new_priority = self._priority_of(code)

        # 更高优先级立即打断，不受循环边界/确认延迟限制
        if new_priority < current_priority:
            self._commit(code, now)
            return self._result(now)

        # 记录/更新候选，判断是否已经稳定(防止候选本身在抖动)
        if self.pending_code != code:
            self.pending_code = code
            self.pending_since = now
        candidate_stable = (now - self.pending_since) >= ACTION_SWITCH_CONFIRM_SECONDS

        # 检测这一帧是不是"刚好跨过一个新的循环边界"：
        # 当前已经完整播完的循环次数(向下取整)比上一次检查时更多了，说明这一刻正好是循环刚播完的时机
        current_duration = _duration_of(self.current_action_code)
        elapsed = now - self.action_started_at
        completed_loops = int(elapsed // current_duration) if current_duration > 0 else 0
        just_crossed_boundary = completed_loops > self.last_completed_loops
        self.last_completed_loops = completed_loops

        # 只有"候选已经稳定" 且 "这一刻正好跨过循环边界"，才真正切换，
        # 保证任何一轮已经开始播放的循环都会被完整播完，不会中途被打断
        if candidate_stable and just_crossed_boundary:
            self._commit(code, now)

        return self._result(now)

    def _commit(self, code, now):
        self.current_action_code = code
        self.action_started_at = now
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0  # 新动作从第0轮循环重新开始计数

    def _result(self, now):
        name = ACTION_NAMES.get(self.current_action_code, self.current_action_code)
        return {
            "action_code": self.current_action_code,
            "action_name": name,
            "duration_so_far": round(now - self.action_started_at, 2),
        }


class RuleBasedDecisionEngine:
    """
    整合入口：喂入线路B/C(未来D)的state，输出最终动作决策。
    每次线路B/C数据更新就调用一次update()，内部各层按自己的节奏处理频率/防抖问题，
    不需要调用方关心。
    """

    def __init__(self):
        self.eui_engine = EUIEngine()
        self.m_resolver = MResolver()
        self.m4_idle_cycler = M4IdleCycler()
        self.semantic_transition_guard = SemanticTransitionGuard()
        self.action_selector = ActionSelector()

    def update(self, vision_state, audio_state, touch_state=None, safety_state=None,
               physical_state=None, events=None, now=None):
        now = now if now is not None else time.time()
        events = events or {}

        eui_bits = self.eui_engine.update(vision_state, audio_state, events, physical_state)
        m = self.m_resolver.resolve(vision_state, audio_state, touch_state, safety_state, events, now,
                                     physical_state)

        natural_code = build_action_code(m, eui_bits)
        final_code = self.m4_idle_cycler.update(m, natural_code, now)

        final_code = self.semantic_transition_guard.update(
            current_code=self.action_selector.current_action_code,
            desired_code=final_code,
            current_started_at=self.action_selector.action_started_at,
            now=now,
        )

        action = self.action_selector.update(final_code, now)

        return {
            "M": m,
            "E": eui_bits["E"], "U": eui_bits["U"], "I": eui_bits["I"],
            "E_bit": eui_bits["E_bit"], "U_bit": eui_bits["U_bit"], "I_bit": eui_bits["I_bit"],
            **action,
            "audio_id": action_code_to_audio_id(action["action_code"]),
        }
