"""
线路E - 基于规则的动作决策引擎（不用LLM，纯规则版）

输入：线路B的VisionState + 线路C的AudioState（含C.5语义意图semantic_intent）
     + 线路D的TouchState/PhysicalState/SafetyState
输出：M行为通道(M1-M4，另有SAFETY_OVERRIDE这个不参与EUI的特殊通道)
     + E/U/I连续值与离散位 + 最终动作编码(如"M2U0I1E1") + 动作中文名

六阶段设计：
    1. SpeechAttentionGate：过滤未面向机器人的语音
    2. EUIEngine：E/U/I连续数值更新、事件刺激与离散化迟滞
    3. MResolver：M1/M2/M3/M4判断规则
    4. M4IdleCycler：M4期间的八态随机展示轮换
    5. SemanticTransitionGuard：为睡眠唤醒和入睡降温插入语义桥接动作
    6. ActionSelector：动作切换确认、最短播放时长与优先级打断

==================== 2026-07 EUIEngine重构说明 ====================
旧版EUI机制是"base(慢速氛围追赶) + excess(事件瞬时跳变，固定比例回落)"，用户反馈了两个问题：
    1. 数值变化节奏不对：氛围追赶/事件回落的速度是"每次update()调用固定衰减一个比例"，
       实际回落快慢会跟着主循环调用频率走(调用越频繁，单位时间内衰减次数越多，看起来
       衰减越快)，不同机器/不同负载下同一份参数表现会不一样。
    2. 输入信号到EUI的映射权重比较随意，各个信号的跳变幅度是零散地按直觉写的数字，
       没有统一的分级逻辑。

新版把EUI拆成两层，重新设计：

    【氛围层 ambient】：继续负责"持续型/状态型信号"(有没有人在场、离多近、
        眼神接触、是否被抱着/晃着等)，朝目标值追赶，但追赶速度从"每次调用衰减固定比例"
        改成"基于真实经过时间(dt)的半衰期"(单位直接是秒，语义是"离目标值的差距缩小
        一半需要多久")，不再受主循环调用频率影响。

    【事件层 impulse】：负责"离散/边沿触发型信号"(巨响、关键词、手势、语义意图、
        表情/语音情绪变化、刚被抱起/刚被晃动等)。新的行为模型是"刺激-习惯化-饱和"：
        - 刺激第一次出现：先建立一个明显的刺激目标，再按统一上升半衰期
          平滑追向目标，避免EUI瞬间跳变。
        - 同一类型的刺激在还没来得及恢复之前反复出现：每一次的跳变幅度依次递减
          (不是每次都跳一样大)。
        - 递减不是无止境地叠加，而是有一个严格的饱和上限(ceiling)：无论同类刺激触发
          多少次，这一类刺激对E/U/I的贡献都不会超过它自己的ceiling，不同类型的刺激
          各自独立饱和，互不挤占额度。
        - 刺激停止后，这个饱和状态按真实经过时间指数衰减，衰退到接近0之后再触发，
          又能拿到接近满幅度的响应。
        实现上，每个刺激类型维护一个"已消耗额度"目标t_c(初始0)：每次触发时
        `t_c += (ceiling - t_c) * EVENT_STIMULUS_STEP_RATIO`(离ceiling的差距每次
        缩小固定比例，t_c永远不会越过ceiling，天然满足"递减+有界")。
        可见贡献s_c按EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS追向t_c；t_c在不触发时按恢复
        半衰期衰减向0。所有刺激类型的s_c直接相加，就是impulse层这一刻对E/U/I的总贡献。

    剧烈晃动判定(原U_shake_bonus)2026-07起归并进上面的事件层：判定成立期间，
    每帧都重新触发一次shaking_intense这个刺激类型，靠"刺激-习惯化-饱和"模型本身的
    收敛特性维持在接近ceiling的水平，不再是独立维护一个"快升/慢降"分量。

    32种动作编码、M1-M4判断规则、M4空闲随机子状态、动作切换确认+优先级打断这几层
    这次没有改动，只是重新导入了新版EUIEngine算出来的E/U/I，其余部分行为跟旧版一致。
    旧版实现完整备份在 decision_engine_legacy.py。
=====================================================================

C.5语义意图(11类)接入方式(按"这个分组在decision_engine里该怎么处理"分组)：
    行为指令(command) -> 不解析具体内容，只当成M2的强信号，复用keyword/gesture
        那套"强信号跳过eye_contact要求"机制，见MResolver._is_M2()。
    情绪修饰(greeting/praise/question/comfort_seeking/emotional_disclosure/
        touch_affection/teasing/goodbye) -> 统一走事件层的intent:*刺激类型，
        跟speech_emotion/face_emotion同一套"刺激-习惯化-饱和"机制处理。
        (question按"用户在尝试互动"处理，本引擎不做真正问答)
    环境线索(environmental_play) -> 跟beat_detected一样，参与M1的"环境target"
        判断，见events["environmental_play_just_detected"]。
    无信息(unknown) -> 不产生任何贡献，环境线索里的默认兜底也一样不产生贡献。

当前已知限制：
    - M3(接触反馈)由touch_state.touch_detected(D.2)、physical_state为
      being_carried/shaking(D.3)、或持续遮挡摄像头够久，任一触发。
    - speech_directed_to_robot 还是C线占位实现，M2判断里用keyword+gesture+command
      意图做强信号，speech_detected+eye_contact做弱信号顶替，等C线做好这个字段后
      应该替换掉弱信号判断
    - 安全反射层(safety_state)是占位参数，等线路D接入后补上真实触发逻辑
    - 事件层里各刺激类型的ceiling数值都是按类别语义直觉写的占位版本，没有用真实
      交互数据校准过；氛围层的目标值贡献、半衰期参数同样是占位版本。
    - 除thumbs_down直达负反馈动作外，M2的强/弱信号需要连续满足
      M2_CONFIRM_SECONDS(0.5秒)才真正触发，避免手势/关键词
      刚检测到那一帧就立刻抢断当前动作(M2优先级高于M1/M4，会被ActionSelector立即
      放行，不经过正常的切换确认延迟，所以这道确认延迟只能在MResolver这一层自己加)
    - M3内部的手指触摸、抱起/晃动和持续遮挡三个来源不分优先级、不分强弱。
"""

import time
import random
import math


# ========== 配置常量 ==========

# ---------- EUI基线（无输入时的静息值） ----------
E_BASELINE, U_BASELINE, I_BASELINE = 36.0, 15.0, 40.0

# ---------- 氛围层(ambient)：持续/状态型信号，朝目标值慢速追赶 ----------
# 追赶速度用"基于真实经过时间的半衰期"表示(单位:秒)，语义是"离目标值的差距缩小
# 一半需要多久"，不再是旧版那种"每次update()调用固定衰减一个比例"(那样回落快慢
# 会跟着主循环调用频率走，同一份参数在不同调用频率下表现不一致)。
# 上升/下降分别独立。2026-08起所有维度及事件层统一使用1.6秒上升半衰期。
# 2026-08更新：三个RISE半衰期与事件层上升半衰期统一为1.6秒；
# 三个FALL半衰期与所有事件恢复半衰期统一为18秒。
EUI_RISE_HALF_LIFE_SECONDS = 1.6
EUI_FALL_HALF_LIFE_SECONDS = 18.0
E_AMBIENT_RISE_HALF_LIFE_SECONDS = EUI_RISE_HALF_LIFE_SECONDS
E_AMBIENT_FALL_HALF_LIFE_SECONDS = EUI_FALL_HALF_LIFE_SECONDS
U_AMBIENT_RISE_HALF_LIFE_SECONDS = EUI_RISE_HALF_LIFE_SECONDS
U_AMBIENT_FALL_HALF_LIFE_SECONDS = EUI_FALL_HALF_LIFE_SECONDS
I_AMBIENT_RISE_HALF_LIFE_SECONDS = EUI_RISE_HALF_LIFE_SECONDS
I_AMBIENT_FALL_HALF_LIFE_SECONDS = EUI_FALL_HALF_LIFE_SECONDS

# 氛围层各信号对target的贡献幅度(占位值，未实测校准)：
# eye_contact本身仍然不贡献EUI(纯感知信号，只参与M判定)。
AMBIENT_I_PRIMARY_USER = 10.0      # 主用户刚出现/近期互动时的兴趣加成上限
AMBIENT_I_APPROACHING = 15.0       # 用户正在靠近
AMBIENT_U_TOO_CLOSE = 25.0         # 距离过近
# 2026-07更新：持续被抱着不再影响U，只保留I的贡献；"持续被晃着"这个氛围贡献
# 整体删除(剧烈晃动改到事件层的shaking_intense，见下方STIMULUS_CEILINGS)。
AMBIENT_I_BEING_CARRIED_HOLD = 4.0     # 持续被抱着(不含刚抱起那一下的跳变，那个走事件层)

# 主用户在场不等于一直在互动：用户刚出现或刚产生有效互动后，
# I+10保持15秒；随后30秒内线性降到0；45秒后主用户在场本身不再提高I目标。
# 只有边沿或正在发生的真实互动会刷新计时；每帧持续为True的
# primary_user_detected不会刷新，否则超时永远无法生效。
PRIMARY_USER_INTERACTION_HOLD_SECONDS = 15.0
PRIMARY_USER_INTERACTION_FADE_END_SECONDS = 45.0

# 2026-07新增：主用户在场但一直不看机器人(眼神接触持续为False)超过
# NO_EYE_CONTACT_MIN_SECONDS，判定为"被冷落/无视"，U缓慢升高，目标叠加
# AMBIENT_U_NO_EYE_CONTACT。只要有一帧眼神接触，计时就清零重新开始。
NO_EYE_CONTACT_MIN_SECONDS = 10.0
AMBIENT_U_NO_EYE_CONTACT = 15.0  # 2026-07更新：从+30调低到+15

# 2026-07新增：氛围层每个信号自己的"回基线速度"可以单独覆盖。氛围层已经改成"每个
# 信号独立追赶自己的目标"(见EUIEngine._update_ambient_signal_states())，key是
# _ambient_contributions()里用的信号标签，值是这个信号回落到0(基线)方向的半衰期
# (秒)。留空/不写某个key时，默认沿用它所在维度统一的*_AMBIENT_FALL_HALF_LIFE_SECONDS，
# 不影响现有行为。需要单独调某个信号的回基线速度时，在这里加一条即可，例如：
#   AMBIENT_FALL_HALF_LIFE_OVERRIDES = {"no_eye_contact>=10s": 30.0}
# 现在还是空的，所有信号都用各自维度的默认下降半衰期。
AMBIENT_FALL_HALF_LIFE_OVERRIDES = {}

# 摄像头遮挡(vision_state["gesture"]=="cover_camera")：持续状态，只要没松手就一直成立，
# 只推U，不动E/I(遮挡本身意图模糊，强行猜测E/I方向容易跟实际情况相反，只反映"确实看
# 不见了"这个客观事实)。
COVER_CAMERA_U_TARGET_BUMP = 30.0
# 遮挡摄像头持续够久，直接触发M3(跟touch_detected/being_carried/shaking同一优先级)。
COVER_CAMERA_M3_MIN_SECONDS = 0.5

# ---------- 事件层(impulse)：离散/边沿触发型信号 ----------
# 行为模型："刺激-习惯化-饱和"，见文件头部说明。每个刺激类型的贡献用一个三元组
# (E_ceiling, U_ceiling, I_ceiling)描述——这一类刺激在完全饱和(反复触发、来不及恢复)
# 时，最多能把E/U/I推多远。刺激目标由EUIEngine按下面的迭代公式算出，
# 可见EUI贡献再按统一的1.6秒上升半衰期平滑追向它，
# 永远不会超过这个ceiling。
EVENT_STIMULUS_STEP_RATIO = 0.6   # 每次触发朝ceiling"迈出"的比例：0.6意味着第一次触发
                                   # 先把刺激目标推到ceiling的60%，第二次(还没恢复时)
                                   # 再推剩余40%的60%；可见EUI再按1.6秒半衰期追向该目标。
EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS = EUI_RISE_HALF_LIFE_SECONDS
STIMULUS_RECOVERY_HALF_LIFE_SECONDS = EUI_FALL_HALF_LIFE_SECONDS
# 默认事件使用18秒恢复半衰期；倒拇指的负反馈需要更快平复。
STIMULUS_RECOVERY_HALF_LIFE_OVERRIDES = {
    "gesture:thumbs_down": 12.0,
}

# 幅度分级，方便统一口径地给每个刺激类型定ceiling，而不是各写各的随意数字：
CEILING_STRONG = 30.0
CEILING_MEDIUM = 18.0
CEILING_WEAK = 10.0

# 各刺激类型的ceiling表：(E, U, I)，均为占位版本，未实测校准。
STIMULUS_CEILINGS = {
    # 事件型信号(events dict里"只在触发那一帧为True"的标志)
    "loud_noise": (0.0, CEILING_STRONG, 0.0),
    "keyword": (0.0, 0.0, CEILING_MEDIUM),

    # 静态手型(线路B.9, vision_state["hand_gesture"])，"刚出现"边沿触发一次。
    # fist/pointing_up含义模糊，暂不接入EUI，只作为识别结果输出。
    # 2026-07更新：thumbs_up/victory/love_you/open_palm这4个"友好"手势的E/U幅度
    # 统一对齐(E+15/U-5)；thumbs_down使用E-18/U+40/I-20的专属上限。这5个手势
    # 现在也都能触发M2(见MResolver._is_M2())。再更新：thumbs_up/victory/love_you/
    # open_palm这4个不再影响I(原来各自16/16/28/22，现在都改成0)。
    "gesture:thumbs_up": (15.0, -5.0, 0.0),       # 点赞：友好
    "gesture:victory": (15.0, -5.0, 0.0),         # 比耶：友好
    "gesture:love_you": (15.0, -5.0, 0.0),        # 爱心手势：强烈友好
    "gesture:thumbs_down": (-18.0, 40.0, -20.0),  # 倒竖大拇指：不友好
    "gesture:open_palm": (15.0, -5.0, 0.0),       # 张开手掌：承担原挥手/伸手互动信号角色

    # 语义意图(线路C.5)"情绪修饰类"8个intent，语义变化(含从别的intent切回来)边沿触发一次。
    # command不走这里(直接接M2强信号)，environmental_play/
    # unknown不产生贡献。
    "intent:greeting": (0.0, 0.0, 14.0),
    "intent:praise": (20.0, -10.0, 30.0),  # 2026-07更新：E/I幅度调大(原16/22)
    "intent:question": (0.0, 0.0, 0.0),  # 2026-07更新：不再引起任何EUI变化(原I+12)
    "intent:comfort_seeking": (-8.0, 0.0, 20.0),
    "intent:emotional_disclosure": (0.0, 0.0, 14.0),
    "intent:touch_affection": (16.0, -14.0, 22.0),
    "intent:teasing": (0.0, 50.0, -30.0),  # 调侃/戏弄：U远超CEILING_STRONG档，I大幅降低
                                             # (2026-07更新，先后从U+14/I+14 -> U+30/I-14
                                             # -> U+50/I-14 -> U+50/I-30)
    "intent:goodbye": (0.0, 0.0, -20.0),  # 2026-07更新：E不再降低(原-8)，只降I

    # 语音情绪(线路C)与表情识别(线路B)各自独立触发(两路同时判断出同类情绪时，两个刺激
    # 类型分别饱和，效果叠加，跟旧版"两路独立贡献"的语义一致)。neutral/unknown不产生贡献。
    # 2026-07更新：语音情绪(emotion:speech:*)全部归零，不再影响EUI——SenseVoice自带的
    # 情绪标签是"白捡的"、没有像B线表情识别那样过一道置信度阈值把关(见line_c_dev.py
    # C.2配置区说明)，可靠性没有独立验证过；按要求先整体关闭这条贡献路径，只保留
    # emotion:face:*(表情识别)继续生效。这几行故意保留(而不是直接删掉stimulus触发
    # 逻辑)，方便以后想恢复时只改这几个数字，不用再去改update()里的触发代码。
    "emotion:speech:happy": (0.0, 0.0, 0.0),
    "emotion:speech:surprise": (0.0, 0.0, 0.0),
    "emotion:speech:sad": (0.0, 0.0, 0.0),
    "emotion:speech:angry": (0.0, 0.0, 0.0),
    "emotion:speech:fear": (0.0, 0.0, 0.0),
    "emotion:speech:disgust": (0.0, 0.0, 0.0),
    "emotion:face:happy": (22.0, 0.0, 0.0),
    "emotion:face:surprise": (0.0, 0.0, 16.0),  # 2026-07更新：不再改变E/U，只改变I(原22/0/0 -> 0/0/16)
    "emotion:face:sad": (-16.0, 0.0, 0.0),
    "emotion:face:angry": (0.0, 20.0, 0.0),  # 2026-07更新：不再改变E，只改变U(原16/22 -> 0/20)
    "emotion:face:fear": (0.0, 20.0, 0.0),  # 2026-07更新：U幅度调小(原28 -> 20)
    "emotion:face:disgust": (0.0, 20.0, -8.0),  # 2026-07更新：U幅度调小(原28 -> 20)，新增I-8

    # D.3物理状态刚变化的那一下"冲击感"(跟氛围层的AMBIENT_*_HOLD分开：这里是"刚发生"
    # 的一次性跳变，AMBIENT_*_HOLD是"持续处于该状态"的慢速氛围)。fall_detected不走
    # 这里(直接接SAFETY_OVERRIDE)，idle不产生贡献。2026-07更新幅度：
    # being_carried不再影响U(原+14)；shaking不再影响E/U(原+14/+26)。
    "physical_edge:being_carried": (8.0, 0.0, 10.0),
    "physical_edge:shaking": (0.0, 0.0, 10.0),

    # 2026-07新增：剧烈晃动判定(原来独立的U_shake_bonus机制)归并进事件层。
    # D线的shake_intensity_active成立期间，每帧都重新
    # 触发一次这个刺激类型，靠"刺激-习惯化-饱和"模型本身的收敛特性维持在接近ceiling
    # 的水平；条件消失后统一按18秒恢复半衰期衰减，见EUIEngine.update()。
    "shaking_intense": (-30.0, 80.0, -30.0),

    # 2026-07新增：线路D.2触觉信号首次接入EUI。head/hand/belly三个部位、
    # tap/pat/hold三种时序模式，只要touch_detected刚变成True(不区分具体是哪个
    # 部位/哪种模式，统一算一次"被摸了")，就触发这个刺激类型。见EUIEngine.update()
    # 里touch_state的处理。
    "touch": (20.0, -10.0, 8.0),
    # 连续触摸超过5秒时，如果当前U仍处于高位，再追加一次明显的安抚效果。
    # 事件层第一次朝-30 ceiling迈进60%，中立好感度下建立U-18目标，
    # 再按1.6秒上升半衰期平滑产生实际安抚贡献。
    "touch:long_soothing": (0.0, -30.0, 0.0),
}

# 个别刺激首次出现时可以覆盖默认的ceiling*60%目标。None表示该维度
# 仍使用EVENT_STIMULUS_STEP_RATIO。触摸的I首次目标为+6，反复触摸后最多饱和到+8。
STIMULUS_FIRST_TARGET_OVERRIDES = {
    "touch": (None, None, 6.0),
}

# 倒拇指不走通用1.6秒上升追赶：每次新的稳定手势边沿都立即把
# 可见贡献和积分目标同时写入E-18、U+32（U+40饱和上限的80%）、I-20。
# 这组精确数值不受好感度幅度/半衰期调制，只按上面专属的12秒半衰期恢复。
STIMULUS_INSTANT_RESPONSE_OVERRIDES = {
    "gesture:thumbs_down": (-18.0, 32.0, -20.0),
}

# 剧烈摇晃一旦由D线确认，就必须先把本次EUI影响应用到可见值，再采样动作，
# 不能等通用1.6秒上升过程，否则第一帧会错误采到未受惊状态的M3动作。这里仍按
# 好感度缩放幅度，且停止后继续使用相应的恢复半衰期；只覆盖“立即生效”这一点。
STIMULUS_SCALED_INSTANT_RESPONSE_KEYS = {"shaking_intense"}

# ---------- B.13(可选)：好感度对事件层刺激响应的调制 ----------
# 用户设计：好感度(user_library.py的friendliness_score，1.0~5.0，3.0中立)偏离
# 中立值时，事件层("刺激-习惯化-饱和"那套机制)对同一个人的响应会跟着变化，好感度
# =3.0(中立)时完全不改变现有行为，等价于这个开关不存在。
#
# 规则(按用户原话)：
#   - 好感度<3(越偏离3)：E/I受"上升信息"(ceiling>0的刺激，比如praise/thumbs_up)
#     刺激幅度越小、回归基准值(0)的速度越快；E/I受"下降信息"(ceiling<0的刺激，
#     比如teasing/thumbs_down)刺激幅度越大、回归基准值的速度越慢。
#     U则完全相反：受"上升信息"(比如shaking_intense/teasing，ceiling>0)刺激
#     幅度越大、回归越慢；受"下降信息"(比如thumbs_up/praise带来的U下降，
#     ceiling<0)刺激幅度越小、回归越快。
#   - 好感度>3：跟上面完全相反。
# 直觉：越不喜欢机器人的人，正面互动越难讨好机器人、效果也很快消退，负面互动却
# 伤得更深、久久不能平复，机器人对这个人也保持更久的警惕(U不容易降下来)；越喜欢
# 机器人的人反过来，正面互动效果更明显更持久，负面互动不痛不痒、很快翻篇，机器人
# 对这个人也更容易安下心来。
#
# 只作用于事件层(STIMULUS_CEILINGS这套"刺激"机制)，不影响氛围层(ambient，
# primary_user_detected/距离/持续被抱着等状态型信号自己的追赶速度不受好感度
# 影响)——用户原话用的是"上升信息的刺激幅度"这种事件层已有的术语(对应
# STIMULUS_CEILINGS/STIMULUS_RECOVERY_HALF_LIFE_SECONDS)，氛围层是完全不同的
# 一套"持续状态朝目标追赶"机制，语义上不适用同一套"信息/刺激"的说法。
FRIENDLINESS_EUI_MODULATION_ENABLED = True

# 好感度偏离中立值达到最大(1.0分或5.0分，|dev|=2.0)时，被放大方向的幅度/半衰期
# 变成(1+SENSITIVITY)倍，被压制方向变成(1-SENSITIVITY)倍，中间按偏离比例线性
# 插值。两个方向分开调，互不影响：AMPLITUDE管"刺激幅度"(对应ceiling的缩放)，
# HALF_LIFE管"回归基准值的速度"(对应STIMULUS_RECOVERY_HALF_LIFE的缩放，半衰期
# 越大，数值回落到0越慢，也就是"回归基准值的速度越慢")。
FRIENDLINESS_EUI_AMPLITUDE_SENSITIVITY = 0.5
FRIENDLINESS_EUI_HALF_LIFE_SENSITIVITY = 0.8


def _friendliness_deviation_ratio(friendliness_score):
    """
    好感度分数(1.0~5.0)转成[-1, 1]的偏离比例：3.0(中立)对应0，1.0对应-1，
    5.0对应+1。friendliness_score为None时(没有已识别用户/用户库未启用/调用方
    没有接入这个机制)按中立处理返回0——后续算出来的所有调制因子都会是1.0，
    等价于完全不生效，调用方不强制要求一定要传这个参数。
    """
    if friendliness_score is None:
        return 0.0
    return _clamp((friendliness_score - 3.0) / 2.0, -1.0, 1.0)


def _friendliness_scale_factors(friendliness_score, dimension):
    """
    返回(amp_rising, amp_falling, half_life_rising, half_life_falling)四元组：
    rising指该维度ceiling>=0的刺激("上升信息")该用的缩放系数，falling指
    ceiling<0的刺激("下降信息")该用的缩放系数。E/I两个维度用同一套极性，U维度
    极性相反(见模块顶部B.13小节说明)，dimension传"E"/"I"/"U"三选一。
    FRIENDLINESS_EUI_MODULATION_ENABLED=False时直接返回全1.0，等价于关闭整个
    B.13机制、行为完全回到调制之前的样子。
    """
    if not FRIENDLINESS_EUI_MODULATION_ENABLED:
        return 1.0, 1.0, 1.0, 1.0
    t = _friendliness_deviation_ratio(friendliness_score)
    t_eff = -t if dimension == "U" else t
    # 下限保护：极端好感度(1.0或5.0分)+较大的SENSITIVITY理论上可能把某个方向的
    # 系数压到0甚至负数(幅度变号/半衰期变成非正数都没有意义)，clamp住一个很小
    # 的正数下限，不会真的触发(当前SENSITIVITY取值下限恰好卡在合理范围)，纯粹是
    # 防御性保险，避免以后有人把SENSITIVITY调大导致数值异常。
    amp_rising = max(0.05, 1.0 + FRIENDLINESS_EUI_AMPLITUDE_SENSITIVITY * t_eff)
    amp_falling = max(0.05, 1.0 - FRIENDLINESS_EUI_AMPLITUDE_SENSITIVITY * t_eff)
    half_life_rising = max(0.1, 1.0 + FRIENDLINESS_EUI_HALF_LIFE_SENSITIVITY * t_eff)
    half_life_falling = max(0.1, 1.0 - FRIENDLINESS_EUI_HALF_LIFE_SENSITIVITY * t_eff)
    return amp_rising, amp_falling, half_life_rising, half_life_falling


# 会触发"情绪修饰类"intent刺激的8个语义意图标签
EMOTIVE_INTENTS = {
    "greeting", "praise", "question", "comfort_seeking",
    "emotional_disclosure", "touch_affection", "teasing", "goodbye",
}
# 会触发emotion:*刺激的情绪标签(语音情绪、表情识别共用同一套标签集合)
EMOTIVE_EMOTIONS = {"happy", "surprise", "sad", "angry", "fear", "disgust"}

# 2026-07新增：能触发M2强信号的静态手型集合(见MResolver._is_M2())。fist/pointing_up
# 含义模糊，不在此列，跟它们不接入EUI的处理一致。
M2_STRONG_GESTURES = {"open_palm", "thumbs_up", "victory", "love_you", "thumbs_down"}

# 倒拇指的语义比普通M2手势更明确：识别器已经经过0.6置信度门槛和0.5秒多数投票，
# 稳定输出后直接选择固定的负反馈动作，不再等待通用M2确认或EUI位跨阈值。
# EUIEngine仍照常触发gesture:thumbs_down刺激；这里只覆盖动作选择。
THUMBS_DOWN_GESTURE = "thumbs_down"
THUMBS_DOWN_FEEDBACK_ACTION_CODE = "M2U1I0E0"

# 离散化(0/1)的双阈值迟滞，E/U/I分别独立，一共6个参数，沿用旧版数值(离散化机制
# 本身这次没有改动，只是输入的连续值来自新的EUIEngine)。
E_HYSTERESIS_UP = 55.0
E_HYSTERESIS_DOWN = 50.0
U_HYSTERESIS_UP = 35.0
U_HYSTERESIS_DOWN = 30.0
I_HYSTERESIS_UP = 55.0
I_HYSTERESIS_DOWN = 45.0

# 长触摸安抚：只在当前U达到高位阈值、连续触摸严格超过5秒时触发。同一次连续触摸
# 最多触发一次；松手后才重新允许下一次长触摸触发。
LONG_TOUCH_SOOTHING_MIN_DURATION_MS = 5000
LONG_TOUCH_SOOTHING_HIGH_U_THRESHOLD = U_HYSTERESIS_UP

# ---------- 剧烈晃动：D线完成持续时间与迟滞判定，EUI直接消费结果 ----------
# 以前这是U维度独有的第三个分量。现在D线以pitch实际位置与同周期控制目标的
# 误差完成唯一判定，成立期间反复触发事件层的shaking_intense刺激。

# 动作切换保护参数
ACTION_SWITCH_CONFIRM_SECONDS = 0.6   # 同/低优先级动作，duration播完之后，新状态还要再稳定这么久才确认切换
M2_CONFIRM_SECONDS = 0.5   # 普通M2强/弱信号确认时间；thumbs_down稳定识别后单独直达
M1_MAX_DURATION_SECONDS = 20.0   # M1连续主动注意窗口；M2/M3会把窗口刷新到当前时刻

# 每个动作的执行时长(秒)。大部分仍是占位值3秒；已有明确动画时长的动作可在这里
# 单独校准，后续替换资产时直接改对应数字即可，不用动其他代码。
# 同优先级/更低优先级的候选动作，必须等当前动作的这个时长播完，才有资格被切换；
# 更高优先级(比如安全反射层)可以无视这个时长立即打断，见ActionSelector.update()。
ACTION_DURATIONS = {
    "M1U0I0E0": 3.0,  # 低能主动环境确认
    "M1U0I0E1": 10.46,  # 主动发现感：251帧 / 约24fps
    "M1U0I1E0": 3.0,  # 温和找人
    "M1U0I1E1": 3.0,  # 主动邀请关注
    "M1U1I0E0": 10.46,  # 谨慎环境确认：251帧 / 约24fps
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
    "M3U0I0E0": 10.46,  # 接受触碰：251帧 / 约24fps（正面、背面相同）
    "M3U0I0E1": 3.0,  # 被碰确认
    "M3U0I1E0": 3.0,  # 抚摸融化
    "M3U0I1E1": 3.0,  # 享受互动
    "M3U1I0E0": 3.0,  # 不舒服收缩
    "M3U1I0E1": 3.0,  # 短促回避
    "M3U1I1E0": 3.0,  # 害羞接受
    "M3U1I1E1": 3.0,  # 慌张被摸
    "M4U0I0E0": 3.0,  # 睡觉
    "M4U0I0E1": 3.0,  # 待机
    "M4U0I1E0": 8.0,  # 入睡门控用半梦半醒：完整渐入，并进入一段稳定循环
    "M4U0I1E1": 3.0,  # 安静陪伴
    "M4U1I0E0": 3.0,  # 厌倦休息
    "M4U1I0E1": 3.0,  # 不安待机
    "M4U1I1E0": 3.0,  # 装睡偷看
    "M4U1I1E1": 3.0,  # 犹豫陪伴
}
SAFETY_OVERRIDE_DURATION = 0.5   # 安全反射层不是"动画"，给个很短的最短锁定时间，
                                  # 只为避免安全信号本身闪烁导致跳变，不应该卡在这里太久
COMMAND_STOP_OVERRIDE_DURATION = 0.5   # 保留给Output决策过期等非语音失效保护
DEFAULT_ACTION_DURATION = 3.0    # 兜底默认值，理论上不会用到(32个动作都在表里)

# 优先级(数字越小优先级越高)，高优先级可以立即打断低优先级正在播的动作
PRIORITY = {
    "SAFETY_OVERRIDE": 0,
    "COMMAND_STOP": 1,
    "M3": 2,
    "M2": 3,
    "M1": 4,
    "M4": 5,
}

# 睡眠语义桥接：正常交互不能从睡觉直接进入E1+I1，也不能从高兴奋动作直接睡觉。
# 桥接动作时长直接复用ACTION_DURATIONS，动画时长调整后规则会自动跟随。
SLEEP_ACTION_CODE = "M4U0I0E0"
IDLE_ACTION_CODE = "M4U0I0E1"
WAKE_BRIDGE_ACTION_CODE = "M4U0I1E0"       # 半梦半醒：低兴奋唤醒
COOLDOWN_BRIDGE_ACTION_CODE = "M4U0I1E1"   # 安静陪伴：入睡前降温
URGENT_ACTION_CODES = ("SAFETY_OVERRIDE", "COMMAND_STOP")
# 睡觉被语音/触摸唤醒时只播放半梦半醒的287~354帧渐出段。
# 该BVH共68帧、约24fps；不能改ACTION_DURATIONS中的8秒，因为入睡门控仍需完整半梦半醒。
SLEEP_WAKE_EXIT_DURATION_SECONDS = 2.833356

# ---------- M4空闲随机切换(展示功能) ----------
M4_IDLE_CYCLE_MIN_LOOPS = 15   # 重新掷骰子前，当前动作至少要完整循环这么多次(随机范围下限)
M4_IDLE_CYCLE_MAX_LOOPS = 25   # 随机范围上限
M4_SLEEP_WEIGHT = 0.40
M4_NON_SLEEP_RELATIVE_WEIGHTS = {
    "M4U0I0E1": 0.55,  # 待机
    "M4U0I1E0": 0.08,  # 半梦半醒
    "M4U0I1E1": 0.12,  # 安静陪伴
    "M4U1I0E0": 0.06,  # 厌倦休息
    "M4U1I0E1": 0.06,  # 不安待机
    "M4U1I1E0": 0.04,  # 装睡偷看
    "M4U1I1E1": 0.01,  # 犹豫陪伴
}
_M4_NON_SLEEP_TOTAL = sum(M4_NON_SLEEP_RELATIVE_WEIGHTS.values())
M4_IDLE_CYCLE_WEIGHTS = {
    SLEEP_ACTION_CODE: M4_SLEEP_WEIGHT,
    **{
        code: weight / _M4_NON_SLEEP_TOTAL * (1.0 - M4_SLEEP_WEIGHT)
        for code, weight in M4_NON_SLEEP_RELATIVE_WEIGHTS.items()
    },
}
M4_SLEEP_SUPPRESS_SECONDS = 40.0
M4_SLEEP_GATE_IDLE_PROBABILITY = 0.50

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


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _pursue_half_life(current, target, rise_half_life, fall_half_life, dt):
    """
    朝目标值追赶，速度用"基于真实经过时间dt的半衰期"表示：dt秒内，current与target的
    差距会缩小到原来的0.5**(dt/half_life)。目标比当前值高用rise_half_life(上升半衰期)，
    目标比当前值低用fall_half_life(下降半衰期)，两个方向可以不一样。
    dt<=0时(比如第一次调用还没有上一次时间戳)原样返回，不做任何改变。
    """
    if dt <= 0:
        return current
    half_life = rise_half_life if target >= current else fall_half_life
    if half_life <= 0:
        return target
    decay_factor = 0.5 ** (dt / half_life)
    return target + (current - target) * decay_factor


def _pursue_decaying_target(current, target, rise_half_life, recovery_half_life, dt):
    """让可见贡献追向一个同时按recovery_half_life衰减的刺激目标。

    使用两个一阶指数过程的解析解，而不是按每次update()做一步近似；
    因此同样经过dt秒，无论中间被分成多少次调用，结果都一致。当可见
    贡献追上已经开始回落的目标时，直接跟随目标，不再额外叠加一层回落延迟。
    返回(new_visible, new_target)。
    """
    if dt <= 0:
        return current, target
    if recovery_half_life <= 0:
        return 0.0, 0.0

    recovery_rate = math.log(2.0) / recovery_half_life
    recovery_factor = math.exp(-recovery_rate * dt)
    new_target = target * recovery_factor
    if rise_half_life <= 0:
        return new_target, new_target
    if target == 0.0 or (current != 0.0 and current * target < 0.0):
        return new_target, new_target

    rise_rate = math.log(2.0) / rise_half_life
    rise_factor = math.exp(-rise_rate * dt)
    if abs(rise_rate - recovery_rate) < 1e-12:
        candidate = rise_factor * (current + rise_rate * target * dt)
    else:
        candidate = (
            current * rise_factor
            + rise_rate * target * (recovery_factor - rise_factor)
            / (rise_rate - recovery_rate)
        )

    # 追上目标后就跟随目标的恢复半衰期，避免可见值超过刺激目标。
    if candidate * new_target < 0.0 or abs(candidate) > abs(new_target):
        candidate = new_target
    return candidate, new_target


def _format_deltas(dE, dU, dI):
    """把(dE,dU,dI)格式化成"E+10 U-5 I+15"这样的简短字符串，0贡献的维度不显示"""
    parts = []
    if abs(dE) >= 0.05:
        parts.append(f"E{dE:+.0f}")
    if abs(dU) >= 0.05:
        parts.append(f"U{dU:+.0f}")
    if abs(dI) >= 0.05:
        parts.append(f"I{dI:+.0f}")
    return " ".join(parts) if parts else "—"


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


def _weighted_random_choice_excluding(weights_dict, exclude_keys):
    """
    跟_weighted_random_choice一样按权重随机选，但先排除掉exclude_keys里的key。
    exclude_keys为空集合时效果等同于普通的_weighted_random_choice。
    """
    filtered = {code: w for code, w in weights_dict.items() if code not in exclude_keys}
    if not filtered:
        filtered = weights_dict
    return _weighted_random_choice(filtered)


def _to_bit(value, prev_bit, threshold_up, threshold_down):
    """双阈值迟滞离散化，避免数值在阈值附近来回抖动导致bit跟着抖"""
    if prev_bit == 0 and value >= threshold_up:
        return 1
    if prev_bit == 1 and value <= threshold_down:
        return 0
    return prev_bit


class SpeechAttentionGate:
    """
    2026-07新增："用户没有面对机器人时，检测到的speech全部不算数"。

    判定"算不算数"的信号是eye_contact(线路B.7对视检测，本引擎里唯一现成的"是否在
    看/面对机器人"代理指标)，但不能直接用"这一刻的eye_contact"去卡keyword/
    semantic_intent/speech_emotion这些字段——线路C的ASR是在VAD判断"这段话说完了"
    之后才跑完的(有一段处理耗时)，等keyword/semantic_intent/speech_emotion这些
    字段真正更新的时候，audio_state.speech_detected往往已经变回False，用户很可能
    已经把头转开了。如果只看"ASR结果出来那一刻的eye_contact"，这条规则会因为
    时序错位而形同虚设，几乎永远判定成"没有对视"。

    所以这里跟踪的是"这一段话(从VAD判断开始说话，到下一段话开始之前)期间，有没有
    任意一帧同时满足speech_detected+eye_contact"，只要说话期间对视过一次就算数，
    不要求ASR结果落地的那一刻恰好也在对视。

    影响范围(见调用方RuleBasedDecisionEngine.update()如何使用speech_counts)：
    - MResolver._is_M2()：keyword/semantic_intent=="command"这两个"强信号"、以及
      speech_detected+对视的"弱信号"，全部需要speech_counts为True才算数；
      hand_gesture=="open_palm"是视觉信号，不受这条规则约束。
    - EUIEngine：keyword事件跳变、semantic_intent"情绪修饰类"intent跳变、
      speech_emotion跳变，全部需要speech_counts为True才会真正触发；
      face_emotion(表情)是视觉信号，不受这条规则约束。

    例外：environmental_play(环境声音/音乐线索)不算"用户对机器人说的话"，
    同样不受这条规则约束(且按已有测试设计，允许在完全无人时也能触发M1)。
    """

    def __init__(self):
        self._prev_speech_detected = False
        self._eye_contact_seen_this_utterance = False

    def update(self, vision_state, audio_state):
        """
        每帧调用一次(由RuleBasedDecisionEngine.update()统一调用)。
        返回speech_counts: 这一刻是否应该采纳语音相关信号(keyword/semantic_intent/
        speech_emotion)，True表示"这段话期间曾经对视过，算数"。
        """
        speech_detected = bool(audio_state.get("speech_detected", False))

        if speech_detected and not self._prev_speech_detected:
            # 新一段话刚开始(VAD从"没在说话"变成"在说话")，重新计一次
            # "这段话里有没有对视过"，不沿用上一段话的结果。
            self._eye_contact_seen_this_utterance = False

        if speech_detected and vision_state.get("eye_contact"):
            self._eye_contact_seen_this_utterance = True

        self._prev_speech_detected = speech_detected
        return self._eye_contact_seen_this_utterance


class EUIEngine:
    """
    E/U/I 连续数值引擎(2026-07重构版)。

    最终数值 = ambient分量 + impulse分量：
    - ambient：持续/状态型信号(有没有人在场、离多近、是否被抱着等)，每个信号独立
      朝自己的目标慢速追赶，速度用真实时间半衰期表示，不受调用频率影响。
      见_ambient_contributions() / _update_ambient_signal_states() / _pursue_half_life()。
    - impulse：离散/边沿触发型信号(巨响、关键词、手势、语义意图、情绪变化、
      刚被抱起/刚被晃动、剧烈晃动、触觉touch等)，"刺激-习惯化-饱和"模型：第一次触发建立
      明显目标，可见EUI按1.6秒半衰期追向目标；同类刺激反复触发的目标增量依次递减
      且严格不超过各自的ceiling，停止触发后按真实
      时间半衰期衰减、下次触发又能拿回接近满幅度的响应。见_fire_stimulus() /
      _decay_impulse_categories()。剧烈晃动(原独立的U_shake_bonus分量)
      由D线判定后归并进这一层，见update()里的说明。

    最后离散化成0/1，用双阈值迟滞防抖(逻辑未变)。
    """

    def __init__(self):
        self.E_ambient = float(E_BASELINE)
        self.U_ambient = float(U_BASELINE)
        self.I_ambient = float(I_BASELINE)

        # 2026-07重构：氛围层每个信号(primary_user_detected/distance_trend=approaching/
        # distance_level=too_close/cover_camera/no_eye_contact/being_carried等)
        # 自己独立维护{"E","U","I"}贡献值，各自朝目标追赶，取代原来"所有信号先加总成
        # 一个target，再整体追一个值"的做法——这样每个信号的"回基线速度"可以通过
        # AMBIENT_FALL_HALF_LIFE_OVERRIDES单独覆盖。E_ambient/U_ambient/I_ambient
        # 现在是baseline+这些信号状态之和，见_update_ambient_signal_states()。
        # ("持续被晃着"这个氛围信号2026-07已删除，剧烈晃动改走事件层的shaking_intense)
        self._ambient_signal_states = {}  # {signal_label: {"E": float, "U": float, "I": float}}

        # impulse层：每类刺激同时保存对外可见的E/U/I贡献和_target_E/U/I
        # 刺激目标。目标承载"习惯化+饱和+回落"，可见贡献以1.6秒半衰期平滑
        # 追向目标。只有触发过的刺激类型才会出现，两者都衰减到可忽略后清理。
        self._impulse_categories = {}

        # 2026-07新增：记录"这一帧究竟触发了哪些事件层刺激"，供update()返回值里的
        # fired_stimuli字段使用。这是B.12友好度打分(user_library.py)复用的钩子——
        # 友好度需要监听跟EUI完全相同的一批边沿触发事件(gesture:*/intent:*/touch/
        # physical_edge:*/emotion:face:*等)，但走一套完全独立的、不衰减的长期累积
        # 模型，不是EUI这种会自动回落的短期情绪。与其在调用方(bombu_live_demo.py)
        # 里重新写一遍"手势变了没/意图变了没"这些边沿检测逻辑(重复一遍容易两边
        # 慢慢不一致)，不如让EUIEngine把"这一帧实际触发过哪些key"如实上报出去，
        # 调用方只需要按需消费，不需要关心这些key是怎么被判定出"刚出现"的。
        # 只在_fire_stimulus()这一个入口里维护，因为update()里所有事件层触发
        # 最终都会走这个方法，这里改一处就能覆盖全部事件类型。
        self._fired_stimuli_this_frame = []

        E0, U0, I0 = self._combined()
        self.E_bit = 1 if E0 >= E_HYSTERESIS_UP else 0
        self.U_bit = 1 if U0 >= U_HYSTERESIS_UP else 0
        self.I_bit = 1 if I0 >= I_HYSTERESIS_UP else 0

        self._last_update_now = None  # 统一的dt来源，ambient追赶/impulse衰减共用

        # 各类"刚出现"边沿检测用的上一帧记录
        self._prev_hand_gesture = None
        self._prev_semantic_intent = None
        self._prev_speech_emotion = None
        self._prev_face_emotion = None
        self._prev_physical_label = None
        self._prev_touch_detected = False  # 2026-07新增，见update()里touch_state的处理
        self._long_touch_soothing_applied = False

        # 主用户的I加成改为“近期互动”驱动。用户刚出现时建立计时，
        # 之后只有有效互动刷新；单纯持续检测到主用户不刷新。
        self._last_primary_user_interaction_at = None
        self._prev_primary_user_detected = False
        self._prev_interest_eye_contact = False
        self._prev_interest_distance_trend = None

        # 2026-07新增："主用户在场但一直不看机器人"计时起点，None表示当前没有在计时
        # (要么没有主用户，要么刚有过眼神接触)，见_update_no_eye_contact_timer()。
        self._no_eye_contact_since = None

    def _combined(self):
        """ambient+impulse合成后的当前值，仅在输出时clamp到0-100"""
        impulse_e, impulse_u, impulse_i = self._sum_impulse()
        return (
            _clamp(self.E_ambient + impulse_e, 0, 100),
            _clamp(self.U_ambient + impulse_u, 0, 100),
            _clamp(self.I_ambient + impulse_i, 0, 100),
        )

    def _sum_impulse(self):
        e = sum(state["E"] for state in self._impulse_categories.values())
        u = sum(state["U"] for state in self._impulse_categories.values())
        i = sum(state["I"] for state in self._impulse_categories.values())
        return e, u, i

    def _update_no_eye_contact_timer(self, vision_state, now):
        """
        2026-07新增："主用户在场但一直不看机器人"计时。primary_user_detected为False，
        或者这一帧检测到眼神接触，都视为"重新开始"，计时清零；否则从第一次"有主用户
        但没眼神接触"的那一帧开始计时，供_ambient_contributions()判断是否已经持续
        超过NO_EYE_CONTACT_MIN_SECONDS。
        """
        primary_present = vision_state.get("primary_user_detected", False)
        eye_contact = vision_state.get("eye_contact", False)
        if not primary_present or eye_contact:
            self._no_eye_contact_since = None
        elif self._no_eye_contact_since is None:
            self._no_eye_contact_since = now

    def _update_primary_user_interaction_timer(
        self,
        vision_state,
        audio_state,
        events,
        physical_state,
        touch_state,
        speech_counts,
        now,
    ):
        """更新主用户最近一次有效互动时间。

        主用户刚出现、眼神接触刚开始、开始靠近、有效语音、新的已接入手势/
        语义/表情、正在触摸，以及刚被抱起/晃动都算互动。持续不变的人脸、
        眼神、手势或靠近状态不重复刷新；持续语音和持续触摸则视为互动仍在进行。
        """
        primary_present = bool(vision_state.get("primary_user_detected", False))
        eye_contact = bool(vision_state.get("eye_contact", False))
        distance_trend = vision_state.get("distance_trend")

        appeared = primary_present and not self._prev_primary_user_detected
        eye_contact_started = (
            primary_present and eye_contact and not self._prev_interest_eye_contact
        )
        approaching_started = (
            primary_present
            and distance_trend == "approaching"
            and self._prev_interest_distance_trend != "approaching"
        )

        hand_gesture = vision_state.get("hand_gesture")
        hand_gesture_started = (
            primary_present
            and hand_gesture != self._prev_hand_gesture
            and f"gesture:{hand_gesture}" in STIMULUS_CEILINGS
        )
        semantic_intent = audio_state.get("semantic_intent")
        semantic_started = (
            primary_present
            and speech_counts
            and semantic_intent in EMOTIVE_INTENTS
            and semantic_intent != self._prev_semantic_intent
        )
        speech_emotion = audio_state.get("speech_emotion")
        speech_emotion_started = (
            primary_present
            and speech_counts
            and speech_emotion in EMOTIVE_EMOTIONS
            and speech_emotion != self._prev_speech_emotion
        )
        face_emotion = vision_state.get("face_emotion")
        face_emotion_started = (
            primary_present
            and face_emotion in EMOTIVE_EMOTIONS
            and face_emotion != self._prev_face_emotion
        )
        keyword_started = (
            primary_present and speech_counts and events.get("keyword_just_detected")
        )
        speech_active = (
            primary_present and speech_counts and audio_state.get("speech_detected", False)
        )
        touch_active = (
            primary_present and bool(touch_state and touch_state.get("touch_detected"))
        )
        physical_label = physical_state.get("physical_state") if physical_state else None
        physical_started = (
            primary_present
            and physical_label in ("being_carried", "shaking")
            and physical_label != self._prev_physical_label
        )

        if not primary_present:
            self._last_primary_user_interaction_at = None
        elif any((
            appeared,
            eye_contact_started,
            approaching_started,
            hand_gesture_started,
            semantic_started,
            speech_emotion_started,
            face_emotion_started,
            keyword_started,
            speech_active,
            touch_active,
            physical_started,
        )):
            self._last_primary_user_interaction_at = now

        self._prev_primary_user_detected = primary_present
        self._prev_interest_eye_contact = eye_contact
        self._prev_interest_distance_trend = distance_trend

    def _primary_user_interest_bonus(self, now):
        """按最近互动时间返回主用户对I target的当前加成。"""
        if self._last_primary_user_interaction_at is None:
            return 0.0
        idle_seconds = max(0.0, now - self._last_primary_user_interaction_at)
        if idle_seconds <= PRIMARY_USER_INTERACTION_HOLD_SECONDS:
            return AMBIENT_I_PRIMARY_USER
        if idle_seconds >= PRIMARY_USER_INTERACTION_FADE_END_SECONDS:
            return 0.0
        fade_duration = (
            PRIMARY_USER_INTERACTION_FADE_END_SECONDS
            - PRIMARY_USER_INTERACTION_HOLD_SECONDS
        )
        remaining = (
            PRIMARY_USER_INTERACTION_FADE_END_SECONDS - idle_seconds
        ) / fade_duration
        return AMBIENT_I_PRIMARY_USER * remaining

    def _ambient_contributions(self, vision_state, audio_state, physical_state, now):
        """
        持续/状态型信号(不含离散事件/边沿触发型，那些走_fire_stimulus())对ambient
        target的贡献，返回[(label, dE, dU, dI), ...]——每一项是当前成立的一条氛围层
        信号及其贡献量。这份列表既用来给每个信号各自的目标(见
        _update_ambient_signal_states())，也用来给get_active_reasons()展示"现在是
        什么在影响氛围"，两处共用同一份判断逻辑，不会出现"算出来的target"和
        "展示的原因"对不上的情况。
        now: 当前时间戳，仅用于判断_no_eye_contact_since计时是否已经超过
        NO_EYE_CONTACT_MIN_SECONDS(计时状态本身由update()里的
        _update_no_eye_contact_timer()维护，这里只读不写)。
        """
        contributions = []

        # --- I：社交互动兴趣 ---
        # 主用户刚出现/近期互动贡献最多I+10；0~15秒保持，
        # 15~45秒线性降到0。eye_contact本身仍不直接贡献EUI，只有它的
        # 刚开始边沿会刷新“最近互动”计时。
        if vision_state.get("primary_user_detected"):
            primary_interest = self._primary_user_interest_bonus(now)
            if primary_interest > 0.0:
                contributions.append(("primary_user_detected", 0.0, 0.0, primary_interest))
        if vision_state.get("distance_trend") == "approaching":
            contributions.append(("distance_trend=approaching", 0.0, 0.0, AMBIENT_I_APPROACHING))

        # --- U：不安度 ---
        if vision_state.get("distance_level") == "too_close":
            contributions.append(("distance_level=too_close", 0.0, AMBIENT_U_TOO_CLOSE, 0.0))
        # 没有人在场时，U不再往下拉：独处应该保持在静息基线，而不是比基线更低，所以这里
        # 没有对应的"独处"贡献项。
        if vision_state.get("gesture") == "cover_camera":
            contributions.append(("cover_camera", 0.0, COVER_CAMERA_U_TARGET_BUMP, 0.0))
        # 2026-07新增：主用户在场但一直不看机器人超过10秒，判定为"被冷落"，U缓慢升高。
        if (self._no_eye_contact_since is not None
                and now - self._no_eye_contact_since >= NO_EYE_CONTACT_MIN_SECONDS):
            contributions.append(("no_eye_contact>=10s", 0.0, AMBIENT_U_NO_EYE_CONTACT, 0.0))

        # --- I：持续处于being_carried的慢速氛围(不含刚发生那一下的冲击感，那个走
        #     事件层physical_edge:*，见update())。2026-07更新：只保留I的贡献，不再
        #     影响U；"持续被晃着"这个氛围贡献整体删除，剧烈晃动改到事件层的
        #     shaking_intense(见STIMULUS_CEILINGS和update()里的说明)。 ---
        physical_label = physical_state.get("physical_state") if physical_state else None
        if physical_label == "being_carried":
            contributions.append(("being_carried(持续)", 0.0, 0.0, AMBIENT_I_BEING_CARRIED_HOLD))

        return contributions

    def _update_ambient_signal_states(self, contributions, dt):
        """
        2026-07重构：氛围层每个信号独立维护自己的{"E","U","I"}贡献值，各自朝目标
        追赶——active(出现在contributions里)时目标是常量表定义的那个贡献量，
        不再active时目标是0。取代原来"所有信号先加总成一个target，再整体追一个值"
        的做法(旧版_ambient_targets_from()已移除)。

        上升方向仍然共用每个维度(E/U/I)统一的*_AMBIENT_RISE_HALF_LIFE_SECONDS；
        下降方向(回落到0/基线)默认也用该维度统一的*_AMBIENT_FALL_HALF_LIFE_SECONDS，
        但可以在AMBIENT_FALL_HALF_LIFE_OVERRIDES里按信号名单独覆盖——这样每个氛围
        信号"回基线"的速度可以互相独立调节，不用共用同一个每维度只有一个的下降半衰期。

        更新完成后直接写回self.E_ambient/U_ambient/I_ambient(=baseline+所有信号
        状态之和，clamp到0-100)，调用方不需要再自己求和。
        """
        active = {label: (dE, dU, dI) for label, dE, dU, dI in contributions}
        all_keys = set(self._ambient_signal_states) | set(active)

        for key in all_keys:
            target_e, target_u, target_i = active.get(key, (0.0, 0.0, 0.0))
            state = self._ambient_signal_states.setdefault(key, {"E": 0.0, "U": 0.0, "I": 0.0})
            fall_override = AMBIENT_FALL_HALF_LIFE_OVERRIDES.get(key)
            e_fall = E_AMBIENT_FALL_HALF_LIFE_SECONDS if fall_override is None else fall_override
            u_fall = U_AMBIENT_FALL_HALF_LIFE_SECONDS if fall_override is None else fall_override
            i_fall = I_AMBIENT_FALL_HALF_LIFE_SECONDS if fall_override is None else fall_override
            state["E"] = _pursue_half_life(state["E"], target_e, E_AMBIENT_RISE_HALF_LIFE_SECONDS, e_fall, dt)
            state["U"] = _pursue_half_life(state["U"], target_u, U_AMBIENT_RISE_HALF_LIFE_SECONDS, u_fall, dt)
            state["I"] = _pursue_half_life(state["I"], target_i, I_AMBIENT_RISE_HALF_LIFE_SECONDS, i_fall, dt)

        # 已经不再active、且状态值已经衰减到可忽略的信号，从dict里清理掉，避免无限增长
        stale_keys = [
            key for key, state in self._ambient_signal_states.items()
            if key not in active
            and abs(state["E"]) < 0.05 and abs(state["U"]) < 0.05 and abs(state["I"]) < 0.05
        ]
        for key in stale_keys:
            del self._ambient_signal_states[key]

        e_sum = sum(state["E"] for state in self._ambient_signal_states.values())
        u_sum = sum(state["U"] for state in self._ambient_signal_states.values())
        i_sum = sum(state["I"] for state in self._ambient_signal_states.values())
        self.E_ambient = _clamp(float(E_BASELINE) + e_sum, 0, 100)
        self.U_ambient = _clamp(float(U_BASELINE) + u_sum, 0, 100)
        self.I_ambient = _clamp(float(I_BASELINE) + i_sum, 0, 100)

    def _fire_stimulus(self, key, friendliness_score=None):
        """
        触发一次key对应的刺激：已消耗额度目标t_c朝ceiling迈出
        EVENT_STIMULUS_STEP_RATIO比例的一步。t_c离ceiling的差距每次触发都缩小
        固定比例，永远不会越过ceiling；对外可见的s_c再用统一的1.6秒
        上升半衰期追向t_c，避免瞬时跳变。列入
        STIMULUS_INSTANT_RESPONSE_OVERRIDES的刺激例外，会同帧直接写入目标和可见值。
        key不在STIMULUS_CEILINGS表里时直接忽略(容错，不报错)。

        friendliness_score：B.13(可选)——触发这个刺激的人当前的好感度分数
        (1.0~5.0，None表示中立/不参与调制)，用来按_friendliness_scale_factors()
        缩放这次实际生效的ceiling(不修改STIMULUS_CEILINGS表本身，只在这一次
        计算里用缩放后的值)。每个维度(E/U/I)按自己的ceiling正负号("上升信息"
        还是"下降信息")分别决定用哪个缩放系数，不是三个维度共用一个系数。
        friendliness_score=None或FRIENDLINESS_EUI_MODULATION_ENABLED=False时，
        _friendliness_scale_factors()返回全1.0，效果等同于完全不调制。
        """
        # 不管key在不在STIMULUS_CEILINGS表里，都如实记录"这一帧确实触发过这个事件"——
        # fired_stimuli字段的消费方(比如友好度打分)可能有自己的一套key表，不应该被
        # EUI这边的STIMULUS_CEILINGS覆盖范围限制住。
        self._fired_stimuli_this_frame.append(key)

        ceiling = STIMULUS_CEILINGS.get(key)
        if ceiling is None:
            return
        is_first_trigger = key not in self._impulse_categories
        state = self._impulse_categories.setdefault(key, {
            "E": 0.0, "U": 0.0, "I": 0.0,
            "_target_E": 0.0, "_target_U": 0.0, "_target_I": 0.0,
        })
        instant_response = STIMULUS_INSTANT_RESPONSE_OVERRIDES.get(key)
        if instant_response is not None:
            for dim, value in zip(("E", "U", "I"), instant_response):
                state[dim] = value
                state[f"_target_{dim}"] = value
            return

        if key in STIMULUS_SCALED_INSTANT_RESPONSE_KEYS:
            for dim, base_ceiling in zip(("E", "U", "I"), ceiling):
                amp_rising, amp_falling, _, _ = _friendliness_scale_factors(
                    friendliness_score, dim
                )
                scale = amp_rising if base_ceiling >= 0 else amp_falling
                value = base_ceiling * scale
                state[dim] = value
                state[f"_target_{dim}"] = value
            return

        first_targets = STIMULUS_FIRST_TARGET_OVERRIDES.get(key, (None, None, None))
        for dim, base_ceiling, first_target in zip(("E", "U", "I"), ceiling, first_targets):
            amp_rising, amp_falling, _, _ = _friendliness_scale_factors(friendliness_score, dim)
            scale = amp_rising if base_ceiling >= 0 else amp_falling
            effective_ceiling = base_ceiling * scale
            target_key = f"_target_{dim}"
            if is_first_trigger and first_target is not None:
                state[target_key] = first_target * scale
            else:
                state[target_key] += (
                    effective_ceiling - state[target_key]
                ) * EVENT_STIMULUS_STEP_RATIO

    def _decay_impulse_categories(self, dt, friendliness_score=None):
        """
        每个已触发过的刺激类型，先让刺激目标按自己的恢复半衰期朝0衰减，
        再让对外可见贡献以EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS追向目标。全部基于
        真实经过时间dt，不受调用频率影响。目标和可见贡献都衰减到可忽略后清理。

        friendliness_score：B.13(可选)，跟_fire_stimulus()同一个参数，语义见那里
        的文档。这里用来缩放"回归基准值的速度"——每个维度按自己在STIMULUS_CEILINGS
        表里的原始ceiling正负号("上升信息"/"下降信息")分别决定用哪个半衰期缩放
        系数，所以同一个刺激类型的E/U/I三个维度现在可能按不同的有效半衰期衰减
        (在这个调制生效之前，三个维度是共用同一个衰减因子的)。
        """
        if dt <= 0:
            return
        stale_keys = []
        for key, state in self._impulse_categories.items():
            base_half_life = STIMULUS_RECOVERY_HALF_LIFE_OVERRIDES.get(key, STIMULUS_RECOVERY_HALF_LIFE_SECONDS)
            ceiling = STIMULUS_CEILINGS.get(key, (0.0, 0.0, 0.0))
            for dim, base_ceiling in zip(("E", "U", "I"), ceiling):
                if key in STIMULUS_INSTANT_RESPONSE_OVERRIDES:
                    hl_scale = 1.0
                else:
                    _, _, hl_rising, hl_falling = _friendliness_scale_factors(
                        friendliness_score, dim)
                    hl_scale = hl_rising if base_ceiling >= 0 else hl_falling
                effective_half_life = base_half_life * hl_scale
                target_key = f"_target_{dim}"
                state[dim], state[target_key] = _pursue_decaying_target(
                    state[dim],
                    state[target_key],
                    EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS,
                    effective_half_life,
                    dt,
                )
            visible_small = all(abs(state[dim]) < 0.05 for dim in ("E", "U", "I"))
            targets_small = all(abs(state[f"_target_{dim}"]) < 0.05 for dim in ("E", "U", "I"))
            if visible_small and targets_small:
                stale_keys.append(key)
        for key in stale_keys:
            del self._impulse_categories[key]

    def update(self, vision_state, audio_state, events, physical_state=None, now=None, speech_counts=True,
               touch_state=None, friendliness_score=None):
        """
        vision_state: 线路B的VisionState
        audio_state: 线路C的AudioState
        physical_state: 线路D.3的物理状态字典，不传则等同于没有D线数据，不产生任何EUI贡献
        events: dict，事件型信号，只在触发的那一帧为True，例如：
            {"loud_noise": bool, "keyword_just_detected": bool,
             "environmental_play_just_detected": bool}
            (environmental_play事件只在MResolver里用来判断M，不在EUIEngine这里产生数值贡献)
        now: 当前时间戳(秒)，不传则用time.time()。由调用方(RuleBasedDecisionEngine.update())
            统一传入，保证跟M层用的是同一个时间基准。
        speech_counts: 由调用方的SpeechAttentionGate算出，"用户没面对机器人时，
            speech不算数"这条规则是否生效。为True(默认，兼容单独构造EUIEngine测试
            时不传这个参数的旧用法)时，keyword/semantic_intent/speech_emotion三类
            "语音相关"的事件跳变正常触发；为False时全部跳过(不触发也不清空已有的
            饱和状态，只是不再新增)。face_emotion(表情，视觉信号)不受这个参数影响。
        touch_state: 线路D.2的触觉状态字典(touch_detected/touch_type/touch_area/
            duration_ms)，不传则等同于没有触摸数据，不产生任何EUI贡献。2026-07新增：
            不区分具体是head/hand/belly哪个部位、也不区分tap/pat/hold哪种模式，
            只要touch_detected刚变成True(边沿触发，见_prev_touch_detected)，
            就统一触发"touch"这一个刺激类型，见STIMULUS_CEILINGS["touch"]。若一次
            连续触摸严格超过5秒且当前U>=35，还会额外触发一次
            "touch:long_soothing"；同一次触摸不会重复，松手后重置。
        friendliness_score: B.13(可选)——当前这个人(user_library.py里的
            friendliness_score，1.0~5.0)，用来调制事件层刺激的响应幅度/回落速度，
            见模块顶部"B.13(可选)：好感度对事件层刺激响应的调制"小节和
            _friendliness_scale_factors()的文档。不传/传None按中立(3.0)处理，
            等价于完全不调制，兼容不关心这个机制的旧调用方。
        返回当前的E/U/I连续值和离散位
        """
        now = now if now is not None else time.time()
        if self._last_update_now is None:
            dt = 0.0
        else:
            dt = max(0.0, now - self._last_update_now)
        self._last_update_now = now
        self._fired_stimuli_this_frame = []  # 每帧重新统计，见__init__里的字段说明

        # ---- 氛围层：每个信号独立朝自己的目标追赶(见_update_ambient_signal_states()) ----
        self._update_primary_user_interaction_timer(
            vision_state,
            audio_state,
            events,
            physical_state,
            touch_state,
            speech_counts,
            now,
        )
        self._update_no_eye_contact_timer(vision_state, now)
        ambient_contributions = self._ambient_contributions(vision_state, audio_state, physical_state, now)
        self._update_ambient_signal_states(ambient_contributions, dt)

        # ---- 事件层：先衰减已有的饱和状态，再处理这一帧新触发的刺激 ----
        self._decay_impulse_categories(dt, friendliness_score)

        if events.get("loud_noise"):
            self._fire_stimulus("loud_noise", friendliness_score)

        # 线路D.2触觉：head/hand/belly三个部位、tap/pat/hold三种模式统一算一次"被摸了"，
        # 不区分具体部位/模式。只在touch_detected刚变成True的那一帧触发一次(边沿触发)，
        # 避免同一次触摸在"维持True展示"的那几帧里被重复计次。
        touch_detected = bool(touch_state.get("touch_detected")) if touch_state else False
        if touch_detected and not self._prev_touch_detected:
            self._fire_stimulus("touch", friendliness_score)
        if not touch_detected:
            self._long_touch_soothing_applied = False
        self._prev_touch_detected = touch_detected

        # keyword是ASR识别出来的关键词，属于"语音相关"信号，用户没面对机器人时不算数
        # (见SpeechAttentionGate的说明)。
        # 2026-07新增：如果这句话同时被分类成teasing(调侃/戏弄)，keyword本身不再对
        # EUI产生任何贡献，只让下面的intent:teasing刺激生效——避免同一句调侃的话
        # 被keyword和intent:teasing重复计两次分。
        if (events.get("keyword_just_detected") and speech_counts
                and audio_state.get("semantic_intent") != "teasing"):
            self._fire_stimulus("keyword", friendliness_score)

        # 静态手型(线路B.9)：视觉信号，不受speech_counts影响。只在"刚出现"这一帧
        # 触发，同一手势持续多帧不重复触发。
        hand_gesture = vision_state.get("hand_gesture")
        if hand_gesture and hand_gesture != self._prev_hand_gesture:
            self._fire_stimulus(f"gesture:{hand_gesture}", friendliness_score)
        self._prev_hand_gesture = hand_gesture

        # 语义意图(线路C.5)"情绪修饰类"：只在intent变化(切到一个新值，含从其他intent
        # 切回同一个值)时触发一次，避免ASR在多帧里持续输出同一个intent时被重复计次。
        # 语义意图是ASR文本分类结果，用户没面对机器人时不算数；_prev_semantic_intent
        # 仍然照常更新(不管这次算不算数)，避免gate状态切换后错过后续真正的边沿。
        semantic_intent = audio_state.get("semantic_intent")
        if (semantic_intent in EMOTIVE_INTENTS
                and semantic_intent != self._prev_semantic_intent
                and speech_counts):
            self._fire_stimulus(f"intent:{semantic_intent}", friendliness_score)
        self._prev_semantic_intent = semantic_intent

        # 语音情绪(线路C)与表情识别(线路B)：分别独立做"刚变化"边沿检测，两路各自
        # 触发各自的刺激类型(emotion:speech:* / emotion:face:*)，效果自然叠加。
        # speech_emotion是语音信号，受speech_counts约束；face_emotion是视觉信号，不受影响。
        speech_emotion = audio_state.get("speech_emotion")
        if (speech_emotion in EMOTIVE_EMOTIONS
                and speech_emotion != self._prev_speech_emotion
                and speech_counts):
            self._fire_stimulus(f"emotion:speech:{speech_emotion}", friendliness_score)
        self._prev_speech_emotion = speech_emotion

        face_emotion = vision_state.get("face_emotion")
        if (face_emotion in EMOTIVE_EMOTIONS
                and face_emotion != self._prev_face_emotion):
            self._fire_stimulus(f"emotion:face:{face_emotion}", friendliness_score)
        self._prev_face_emotion = face_emotion

        # D.3物理状态刚变化为being_carried/shaking的那一下冲击感(边沿触发一次)，
        # 跟氛围层的AMBIENT_*_HOLD(持续处于该状态)是两条独立叠加的路径。
        # fall_detected不走这里(直接接SAFETY_OVERRIDE)。
        physical_label = physical_state.get("physical_state") if physical_state else None
        if (physical_label in ("being_carried", "shaking")
                and physical_label != self._prev_physical_label):
            self._fire_stimulus(f"physical_edge:{physical_label}", friendliness_score)
        self._prev_physical_label = physical_label

        # ---- D线已经按pitch平均误差、1秒窗口和迟滞完成剧烈摇晃判定；
        # 条件持续成立期间每帧都重新
        # 触发一次"shaking_intense"，享受"刺激-习惯化-饱和"模型本身的收敛行为——
        # 饱和目标更新比例跟其他事件一致(EVENT_STIMULUS_STEP_RATIO)，可见贡献
        # 按EVENT_STIMULUS_RISE_HALF_LIFE_SECONDS上升；条件消失后按
        # 统一的18秒恢复半衰期衰减，不再是独立维护的U_shake_bonus分量。 ----
        shake_intensity_active = physical_state.get("shake_intensity_active") if physical_state else None
        is_shaking_intensely = bool(shake_intensity_active)
        if is_shaking_intensely:
            self._fire_stimulus("shaking_intense", friendliness_score)

        # 长触摸安抚放在本帧其他刺激之后判断，让“当前U>=35”反映这一帧所有已经生效
        # 的信息。低U时不会消耗本次机会；如果保持触摸期间U后来升到高位，仍可触发。
        try:
            touch_duration_ms = int(touch_state.get("duration_ms", 0)) if touch_state else 0
        except (TypeError, ValueError):
            touch_duration_ms = 0
        current_u = self._combined()[1]
        if (
            touch_detected
            and touch_duration_ms > LONG_TOUCH_SOOTHING_MIN_DURATION_MS
            and current_u >= LONG_TOUCH_SOOTHING_HIGH_U_THRESHOLD
            and not self._long_touch_soothing_applied
        ):
            self._fire_stimulus("touch:long_soothing", friendliness_score)
            self._long_touch_soothing_applied = True

        E, U, I = self._combined()

        # ---- 离散化，双阈值迟滞(逻辑未变) ----
        self.E_bit = _to_bit(E, self.E_bit, E_HYSTERESIS_UP, E_HYSTERESIS_DOWN)
        self.U_bit = _to_bit(U, self.U_bit, U_HYSTERESIS_UP, U_HYSTERESIS_DOWN)
        self.I_bit = _to_bit(I, self.I_bit, I_HYSTERESIS_UP, I_HYSTERESIS_DOWN)

        # ambient层"还没追上target"的残留差距：即使这一帧ambient_contributions是空的
        # (没有任何持续型信号成立，target已经回到基准)，ambient的显示值也不会瞬间
        # 跳到target，还要按半衰期继续追一段时间——这段差距不属于任何"当前成立的
        # 条件"，光看ambient_contributions看不出来，所以单独算一遍，见_ambient_gap_entries()。
        ambient_gaps = self._ambient_gap_entries(ambient_contributions)

        reasons = self._build_reasons(ambient_contributions, ambient_gaps)
        reasons_by_dimension = self._build_reasons_by_dimension(ambient_contributions, ambient_gaps)

        return {
            "E": round(E, 1), "U": round(U, 1), "I": round(I, 1),
            "E_bit": self.E_bit, "U_bit": self.U_bit, "I_bit": self.I_bit,
            "reasons": reasons,
            "reasons_by_dimension": reasons_by_dimension,
            # 2026-07新增：这一帧实际触发过的事件层刺激key列表(可能重复，比如
            # shaking_intense持续成立时每帧都会出现一次)，供友好度打分等下游
            # 消费方使用，见__init__里_fired_stimuli_this_frame字段的说明。
            "fired_stimuli": list(self._fired_stimuli_this_frame),
        }

    def _ambient_gap_entries(self, ambient_contributions):
        """
        2026-07重构：现在氛围层是"每个信号独立追赶自己的目标"(见
        _update_ambient_signal_states())，"还没追上"的残留差距也按信号分别给，
        而不是整个维度笼统给一个数——哪个信号还没退干净一眼就能看出来，这一点在
        不同信号可以有不同回落速度(AMBIENT_FALL_HALF_LIFE_OVERRIDES)之后更重要，
        笼统的单一差距会看不出是谁还没退。

        只统计"这个信号现在已经不在ambient_contributions里了(条件已经不成立)，
        但self._ambient_signal_states里的状态值还没衰减到可忽略"的情况——条件
        仍然成立的信号，直接由ambient_contributions本身展示，不重复出现在这里。

        返回: [(dim, magnitude, text), ...]，magnitude是残留值的绝对值，
        小于0.3时不返回(避免已经基本追平时还挂着一条没有意义的提示)。
        """
        active_keys = {label for label, _dE, _dU, _dI in ambient_contributions}
        entries = []
        for key, state in self._ambient_signal_states.items():
            if key in active_keys:
                continue
            for dim in ("E", "U", "I"):
                value = state[dim]
                if abs(value) < 0.3:
                    continue
                if value > 0:
                    text = f"{key} 已停止，还需回落{value:.1f}"
                else:
                    text = f"{key} 已停止，还需上升{-value:.1f}"
                entries.append((dim, abs(value), text))
        return entries

    def _build_reasons(self, ambient_contributions, ambient_gaps):
        """
        汇总"当前正在影响EUI"的原因，按对E/U/I的影响力(|E|+|U|+|I|)从大到小排序，
        返回字符串列表，供外部展示用(比如bombu_live_demo.py左上角的调试面板)，
        纯只读，不影响任何内部状态。三类来源：
        - [氛围] 当前成立的持续型信号(ambient_contributions，由调用方传入，
          跟这一帧实际用来算target的贡献列表完全一致)
        - [氛围] ambient层还没追上target的残留差距(ambient_gaps，见_ambient_gap_entries()，
          即使没有任何条件成立也可能非空——这是"数值还在变但看不出条件"的常见原因)
        - [事件] 还没衰减到可忽略的刺激类型(self._impulse_categories)，附带这个
          刺激类型"余下多少%还没恢复"(相对它自己的ceiling)。剧烈晃动(shaking_intense)
          2026-07起也走这里，不再单独有一个"[晃动]"类别。
        """
        entries = []  # (magnitude, text)

        for label, dE, dU, dI in ambient_contributions:
            magnitude = abs(dE) + abs(dU) + abs(dI)
            if magnitude < 0.05:
                continue
            entries.append((magnitude, f"[氛围] {label} ({_format_deltas(dE, dU, dI)})"))

        for dim, magnitude, text in ambient_gaps:
            entries.append((magnitude, f"[氛围] {dim}维度: {text}"))

        for key, state in self._impulse_categories.items():
            magnitude = abs(state["E"]) + abs(state["U"]) + abs(state["I"])
            if magnitude < 0.5:
                continue
            ceiling = STIMULUS_CEILINGS.get(key, (0.0, 0.0, 0.0))
            ceiling_magnitude = abs(ceiling[0]) + abs(ceiling[1]) + abs(ceiling[2])
            remaining_pct = (magnitude / ceiling_magnitude * 100) if ceiling_magnitude > 0 else 0.0
            entries.append((
                magnitude,
                f"[事件] {key} ({_format_deltas(state['E'], state['U'], state['I'])}, 余{remaining_pct:.0f}%)"
            ))

        entries.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in entries]

    def _build_reasons_by_dimension(self, ambient_contributions, ambient_gaps):
        """
        跟_build_reasons()汇总的是同一份数据，只是换一种整理方式：按维度(E/U/I)分别
        给出"氛围"来源列表和"事件"来源列表，每个维度正好两行，供外部按"E/U/I各两行"
        的方式展示(bombu_live_demo.py左上角面板)。纯只读，不影响任何内部状态。

        返回: {"E": {"ambient": [str,...], "impulse": [str,...]}, "U": {...}, "I": {...}}
        每个维度内部按贡献量绝对值从大到小排序，列表为空时表示这个维度当前没有对应
        来源的贡献。

        字符串格式：
        - 氛围来源："label+值"，值是这一帧算target时该条件对这个维度的delta(3.1节)。
          "signal_key 已停止，还需回落/上升N"（来自ambient_gaps，见
          _ambient_gap_entries()）则是另一种氛围来源：即使这一刻某个信号已经不
          成立了，它自己的状态值也可能还没衰减到0，这条提示专门覆盖"面板里条件
          消失了但数值还在变"的情况，而且是按信号分别给的，不是笼统的一个数。
        - 事件来源："key值(余NN%)"，值是这个刺激类型当前对这个维度的贡献量，
          "余NN%"是这个值相对该刺激类型在这个维度上的ceiling的百分比——也就是
          "这次触发在这个维度上的效果还剩多少没有衰减回去"，不是概率/置信度。
          剧烈晃动(shaking_intense)2026-07起也走这里，不再单独展示成"剧烈晃动+N"。
        """
        dims = ("E", "U", "I")
        result = {dim: {"ambient": [], "impulse": []} for dim in dims}

        for label, dE, dU, dI in ambient_contributions:
            for dim, delta in (("E", dE), ("U", dU), ("I", dI)):
                if abs(delta) >= 0.05:
                    result[dim]["ambient"].append((abs(delta), f"{label}{delta:+.0f}"))

        for dim, magnitude, text in ambient_gaps:
            result[dim]["ambient"].append((magnitude, text))

        for key, state in self._impulse_categories.items():
            ceiling = STIMULUS_CEILINGS.get(key, (0.0, 0.0, 0.0))
            for dim, delta, ceil_val in (
                    ("E", state["E"], ceiling[0]),
                    ("U", state["U"], ceiling[1]),
                    ("I", state["I"], ceiling[2])):
                if abs(delta) < 0.5:
                    continue
                pct = (abs(delta) / abs(ceil_val) * 100) if ceil_val else 0.0
                result[dim]["impulse"].append((abs(delta), f"{key}{delta:+.0f}(余{pct:.0f}%)"))

        for dim in dims:
            for category in ("ambient", "impulse"):
                items = result[dim][category]
                items.sort(key=lambda pair: pair[0], reverse=True)
                result[dim][category] = [text for _, text in items]

        return result


class MResolver:
    """
    M行为通道判断。
    优先级：SAFETY_OVERRIDE > 剧烈摇晃M3 > 触摸/其他物理M3 > M2(非接触反馈)
           > M1(主动注意) > M4(休息，默认兜底)
    M3由touch_state(D.2手指触摸) 或 physical_state(D.3抱起/晃动) 或 vision_state
    (持续遮挡摄像头够久)任一触发。
    """

    def __init__(self):
        self.prev_beat_detected = False
        self.m2_candidate_since = None  # M2强/弱信号从什么时候开始连续满足，用于M2_CONFIRM_SECONDS确认延迟
        self.cover_camera_since = None  # gesture=="cover_camera"从什么时候开始连续成立，
                                         # 用于COVER_CAMERA_M3_MIN_SECONDS确认延迟

    def resolve(self, vision_state, audio_state, touch_state, safety_state, events, now, physical_state=None,
                speech_counts=True):
        """
        speech_counts: 由调用方的SpeechAttentionGate算出，"用户没面对机器人时，
            speech不算数"这条规则是否生效，传给_is_M2()决定keyword/semantic_intent
            =="command"/speech_detected这几个"语音相关"信号算不算数。

        2026-07新增：返回值从单纯的M字符串改成(m, reason)二元组，reason是一句
        人类可读的文本，说明具体是哪个信号触发了这个M判定，供调试/可视化展示用
        (bombu_live_demo.py画面里M=xx后面显示的原因)。reason纯粹是展示用途，
        不影响判定本身的任何逻辑。
        """
        if safety_state and safety_state.get("is_triggered"):
            return "SAFETY_OVERRIDE", "safety_state.is_triggered"

        # 遮挡摄像头需要连续满足COVER_CAMERA_M3_MIN_SECONDS才算数，避免手滑一晃而过
        # 摄像头就立刻触发M3。
        if vision_state.get("gesture") == "cover_camera":
            if self.cover_camera_since is None:
                self.cover_camera_since = now
        else:
            self.cover_camera_since = None
        cover_camera_confirmed = (
            self.cover_camera_since is not None
            and now - self.cover_camera_since >= COVER_CAMERA_M3_MIN_SECONDS
        )

        # 剧烈摇晃是高于普通触摸的M3来源。两者同时出现时必须保留摇晃理由，
        # 让后续触摸长按编排知道不能覆盖这一物理事件。
        intense_shaking = bool(
            physical_state and physical_state.get("shake_intensity_active")
        )
        if intense_shaking:
            return "M3", "neck_tracking_error=intense_shaking"

        # 其他M3：手指触摸(D.2)、D.3判定为"正在被抱起/搬动"或"正在被晃动"，
        # 或持续遮挡摄像头够久，任一满足即可。
        touch_active = touch_state and touch_state.get("touch_detected")
        physical_label = physical_state.get("physical_state") if physical_state else None
        physical_active = physical_label in ("being_carried", "shaking")
        if touch_active or physical_active or cover_camera_confirmed:
            if touch_active:
                m3_reason = f"touch_detected({touch_state.get('touch_type', '?')})"
            elif physical_active:
                m3_reason = f"physical_state={physical_label}"
            else:
                m3_reason = "cover_camera(持续遮挡)"
            return "M3", m3_reason

        # 普通M2需要强/弱信号连续满足M2_CONFIRM_SECONDS才真正触发。
        # thumbs_down的固定负反馈直达由整合层在保留这里的优先级结果后处理。
        is_m2_signal = self._is_M2(vision_state, audio_state, speech_counts)
        if is_m2_signal:
            if self.m2_candidate_since is None:
                self.m2_candidate_since = now
            if now - self.m2_candidate_since >= M2_CONFIRM_SECONDS:
                return "M2", self._m2_reason(vision_state, audio_state, speech_counts)
        else:
            self.m2_candidate_since = None

        beat_detected = audio_state.get("beat_detected", False)
        beat_just_started = beat_detected and not self.prev_beat_detected
        self.prev_beat_detected = beat_detected

        if vision_state.get("primary_user_detected", False):
            return "M1", "primary_user_detected"
        if vision_state.get("distance_trend") == "approaching":
            return "M1", "distance_trend=approaching"
        if events.get("loud_noise", False):
            return "M1", "loud_noise"
        if beat_just_started:
            return "M1", "beat_detected(刚开始)"
        if events.get("environmental_play_just_detected", False):
            return "M1", "environmental_play_just_detected"

        return "M4", "无信号(默认兜底)"

    def _m2_reason(self, vision_state, audio_state, speech_counts=True):
        """
        返回触发M2的具体原因文本，只在_is_M2()已经判定为True的前提下调用才有意义，
        判断顺序跟_is_M2()内部完全一致(强信号优先于弱信号)。
        """
        if speech_counts and audio_state.get("keyword", "none") != "none":
            return f"keyword={audio_state.get('keyword')}"
        if speech_counts and audio_state.get("semantic_intent") == "command":
            return "semantic_intent=command"
        hand_gesture = vision_state.get("hand_gesture")
        if hand_gesture in M2_STRONG_GESTURES:
            return f"hand_gesture={hand_gesture}"
        if speech_counts and audio_state.get("speech_detected", False):
            return "speech_detected(弱信号)"
        return "M2"

    def _is_M2(self, vision_state, audio_state, speech_counts=True):
        """
        speech_counts: SpeechAttentionGate算出的"这段话期间是否对视过"，见该类文档。
        2026-07更新：以前keyword/command这两个"强信号"不需要眼神接触佐证；现在
        统一按"用户没面对机器人时，speech全部不算数"处理，keyword/command也需要
        speech_counts为True。手势(M2_STRONG_GESTURES)是视觉信号，不受此约束。
        2026-07再更新：能触发M2的手势从只有open_palm一个，扩展成
        open_palm/thumbs_up/victory/love_you/thumbs_down共5个(见M2_STRONG_GESTURES)。
        """
        if not vision_state.get("primary_user_detected"):
            return False

        # 语音相关的强信号：keyword/command本身已经足够明确，但仍然要求"这段话期间
        # 对视过机器人"才采纳，不然用户没在跟机器人说话(比如在跟旁边的人聊天)时
        # 恰好提到关键词/被误分类成command，也会被当真。
        speech_strong_cue = speech_counts and (
            audio_state.get("keyword", "none") != "none"
            or audio_state.get("semantic_intent") == "command"
        )
        # 视觉强信号：手势是看得见的，跟"是不是在对机器人说话"无关，不受speech_counts约束。
        gesture_strong_cue = vision_state.get("hand_gesture") in M2_STRONG_GESTURES
        if speech_strong_cue or gesture_strong_cue:
            return True

        # 弱信号：speech_detected本身不知道是不是在跟它说话，以前用"这一刻的eye_contact"
        # 佐证，现在统一改成speech_counts(这段话期间是否对视过)，逻辑更一致，也不会
        # 因为ASR结果延迟到达、用户说完就转头而被误判成"没对视"。
        weak_cue = audio_state.get("speech_detected", False) and speech_counts
        return weak_cue


class M1DurationLimiter:
    """
    把M1限制在20秒互动窗口内。M2/M3持续期间每帧把窗口刷新到当前时刻；
    超时后持续存在的同一M1信号不能立刻重新触发，必须先出现M2/M3，或者原始
    M判断自然回到M4（例如人物离开），或者发生一次新的目光对视上升沿后才能
    重新武装。持续为True的旧对视不算新条件，避免绕过20秒上限。
    """

    def __init__(self):
        self.window_started_at = None
        self.timed_out = False

    def update(self, m, reason, now, rearm_on_m4=True,
               rearm_on_eye_contact=False):
        rearmed_by_eye_contact = self.timed_out and rearm_on_eye_contact
        if rearmed_by_eye_contact:
            self.window_started_at = None
            self.timed_out = False

        if m in ("M2", "M3"):
            self.window_started_at = now
            self.timed_out = False
            return m, reason, False

        if m == "M4":
            if rearm_on_m4:
                self.window_started_at = None
                self.timed_out = False
            return m, reason, False

        if m != "M1":
            return m, reason, False

        if self.timed_out:
            return (
                "M4",
                "M1已超时锁定，等待M2/M3、人物重新出现或新的目光对视",
                False,
            )

        if self.window_started_at is None:
            self.window_started_at = now
        if now - self.window_started_at < M1_MAX_DURATION_SECONDS:
            if rearmed_by_eye_contact:
                reason = "新的目光对视，解除M1超时锁定"
            return m, reason, False

        self.timed_out = True
        return "M4", "M1持续时间达到20秒，进入M4", True


def build_action_code(m, eui_bits):
    """把 M + (E_bit,U_bit,I_bit) 拼成动作编码字符串，比如"M2U0I1E1"。
    SAFETY_OVERRIDE/COMMAND_STOP这两个特殊通道不参与EUI，直接原样返回"""
    if m in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
        return m
    return f"{m}U{eui_bits['U_bit']}I{eui_bits['I_bit']}E{eui_bits['E_bit']}"


def hold_touch_action_code(eui_bits):
    """Map live E/U/I bits to one of the four sustained-touch M3 actions."""
    u = int(bool(eui_bits["U_bit"]))
    i = int(bool(eui_bits["I_bit"]))
    e = int(bool(eui_bits["E_bit"]))
    if not u:
        return "M3U0I1E1"  # 享受互动
    if not i:
        return "M3U1I0E0"  # 不舒服收缩
    if not e:
        return "M3U1I1E0"  # 害羞接受
    return "M3U1I1E1"      # 慌张被摸


class HoldTouchActionSequencer:
    """Run the initial M3 once, then enter a latched sustained-touch action."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.initial_code = None
        self.hold_code = None
        self.phase = "idle"

    def update(self, touch_state, eui_bits, desired_code, current_code,
               current_started_at, now):
        detected = bool(touch_state and touch_state.get("touch_detected"))
        if not detected:
            self.reset()
            return desired_code, False

        # Safety/stop always retain their immediate interrupt semantics.
        if desired_code in URGENT_ACTION_CODES:
            return desired_code, False

        if self.initial_code is None and desired_code.startswith("M3"):
            self.initial_code = desired_code
            self.phase = "initial"

        if touch_state.get("touch_type") == "hold" and self.hold_code is None:
            self.hold_code = hold_touch_action_code(eui_bits)

        if self.phase == "sustained":
            return self.hold_code, False

        # Do not let later E/U/I drift replace the first M3 before it finishes.
        if self.initial_code is not None:
            elapsed = (
                now - current_started_at
                if current_code == self.initial_code and current_started_at is not None
                else 0.0
            )
            if self.hold_code and elapsed >= _duration_of(self.initial_code):
                self.phase = "sustained"
                return self.hold_code, True
            return self.initial_code, False

        return desired_code, False


class M4IdleCycler:
    """
    M4期间按权重在八个子状态间轮换。进入M4后的前40秒排除睡眠；之后睡眠
    候选占40%。抽中睡眠候选时先完整播放半梦半醒，再以50/50进入待机或睡觉。
    真正进入睡觉后保持锁存，直到语音、触摸或紧急输入让M离开M4。
    """

    def __init__(self):
        self.m4_entered_at = None       # 这一次从别的M状态进入M4的时间点，离开M4就清空
        self.cycling_active = False
        self.cycle_started_at = None    # 当前选中的动作从什么时候开始算循环次数
        self.current_override_code = None
        self.loops_target = None        # 这一轮需要循环满几次才重新掷骰子(随机数，每次重掷后重新抽一次)
        self.sleep_gate_pending = False
        self.sleep_gate_requested_at = None
        self.sleep_bridge_started_at = None
        self.sleep_latched = False

    def reset(self):
        self.m4_entered_at = None
        self.cycling_active = False
        self.cycle_started_at = None
        self.current_override_code = None
        self.loops_target = None
        self.sleep_gate_pending = False
        self.sleep_gate_requested_at = None
        self.sleep_bridge_started_at = None
        self.sleep_latched = False

    def _sleep_suppressed(self, now):
        return (
            self.m4_entered_at is not None
            and now - self.m4_entered_at < M4_SLEEP_SUPPRESS_SECONDS
        )

    def _start_regular_cycle(self, code, now):
        self.current_override_code = code
        self.cycle_started_at = now
        self.loops_target = random.randint(M4_IDLE_CYCLE_MIN_LOOPS, M4_IDLE_CYCLE_MAX_LOOPS)

    def _start_sleep_gate(self, now):
        self.current_override_code = WAKE_BRIDGE_ACTION_CODE
        self.cycle_started_at = now
        self.loops_target = None
        self.sleep_gate_pending = True
        self.sleep_gate_requested_at = now
        self.sleep_bridge_started_at = None

    def _reroll(self, now):
        exclude = {"M4U0I0E0"} if self._sleep_suppressed(now) else set()
        selected = _weighted_random_choice_excluding(M4_IDLE_CYCLE_WEIGHTS, exclude)
        if selected == SLEEP_ACTION_CODE:
            self._start_sleep_gate(now)
        else:
            self._start_regular_cycle(selected, now)

    def _update_sleep_gate(self, now, active_code, active_started_at):
        if active_code != WAKE_BRIDGE_ACTION_CODE or active_started_at is None:
            return WAKE_BRIDGE_ACTION_CODE

        actual_start = max(float(active_started_at), float(self.sleep_gate_requested_at))
        if self.sleep_bridge_started_at is None:
            self.sleep_bridge_started_at = actual_start
        if now - self.sleep_bridge_started_at < _duration_of(WAKE_BRIDGE_ACTION_CODE):
            return WAKE_BRIDGE_ACTION_CODE

        self.sleep_gate_pending = False
        self.sleep_gate_requested_at = None
        self.sleep_bridge_started_at = None
        if random.random() < M4_SLEEP_GATE_IDLE_PROBABILITY:
            self._start_regular_cycle(IDLE_ACTION_CODE, now)
            return IDLE_ACTION_CODE

        self.current_override_code = SLEEP_ACTION_CODE
        self.cycle_started_at = now
        self.loops_target = None
        self.sleep_latched = True
        return SLEEP_ACTION_CODE

    def update(self, m, natural_code, now, active_code=None, active_started_at=None):
        """
        m: 这一刻resolve出来的M
        natural_code: EUI位算出来的原始动作编码，M4期间会被这里的随机结果整体覆盖
        返回: 最终应该使用的动作编码
        """
        if m != "M4":
            self.reset()
            return natural_code

        if self.m4_entered_at is None:
            self.m4_entered_at = now

        if self.sleep_latched:
            return SLEEP_ACTION_CODE

        if self.sleep_gate_pending:
            return self._update_sleep_gate(now, active_code, active_started_at)

        if not self.cycling_active:
            self.cycling_active = True
            self._reroll(now)
            return self.current_override_code

        current_duration = _duration_of(self.current_override_code)
        loops_elapsed = (now - self.cycle_started_at) / current_duration if current_duration > 0 else 0
        if self.loops_target is not None and loops_elapsed >= self.loops_target:
            self._reroll(now)

        return self.current_override_code


def _is_e1_i1_action(code):
    """E1+I1是需要经过唤醒/降温桥接的高兴奋组合。"""
    return code.startswith("M") and "I1" in code and code.endswith("E1")


class SemanticTransitionGuard:
    """
    在自然目标和ActionSelector之间插入两条语义约束：

    1. 语音或触摸唤醒时直接播放“半梦半醒”的渐出段，并锁存唤醒瞬间对应
       的M2/M3目标，避免短输入在渐出期间消失。
    2. 高兴奋动作不能直接进入睡觉，先插入“安静陪伴”。安静陪伴到睡觉是
       同优先级切换，ActionSelector会保证它完整播放到下一循环边界。

    SAFETY_OVERRIDE和COMMAND_STOP始终绕过桥接，保留紧急打断能力。
    """

    def __init__(self):
        self._mode = None
        self._bridge_code = None
        self._bridge_started_at = None
        self._bridge_duration = None
        self._target_code = None

    def reset(self):
        self._mode = None
        self._bridge_code = None
        self._bridge_started_at = None
        self._bridge_duration = None
        self._target_code = None

    def _start(self, mode, bridge_code, target_code=None, bridge_duration=None):
        self._mode = mode
        self._bridge_code = bridge_code
        self._bridge_started_at = None
        self._bridge_duration = bridge_duration
        self._target_code = target_code

    def _update_wake_bridge(self, current_code, current_started_at, now):
        if current_code != self._bridge_code:
            return self._bridge_code

        if self._bridge_started_at is None or self._bridge_started_at != current_started_at:
            self._bridge_started_at = current_started_at

        bridge_duration = (
            self._bridge_duration
            if self._bridge_duration is not None
            else _duration_of(self._bridge_code)
        )
        if now - self._bridge_started_at < bridge_duration:
            return self._bridge_code

        target_code = self._target_code
        self.reset()
        return target_code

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
            return self._update_wake_bridge(current_code, current_started_at, now)
        if self._mode == "cooldown":
            return self._update_cooldown_bridge(current_code, desired_code)

        if current_code == SLEEP_ACTION_CODE and desired_code != SLEEP_ACTION_CODE:
            self._start(
                "wake", WAKE_BRIDGE_ACTION_CODE, desired_code,
                bridge_duration=SLEEP_WAKE_EXIT_DURATION_SECONDS,
            )
            return WAKE_BRIDGE_ACTION_CODE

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
    """

    def __init__(self):
        self.current_action_code = "M4U0I0E1"  # 默认待机
        self.action_started_at = None
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0  # 当前动作已经完整播完过几轮循环，用于检测"刚跨过一个循环边界"

    def _priority_of(self, code):
        if code in ("SAFETY_OVERRIDE", "COMMAND_STOP"):
            m = code
        else:
            m = code.split("U")[0]
        return PRIORITY.get(m, PRIORITY["M4"])

    def update(self, code, now, force=False):
        if self.action_started_at is None:
            self.action_started_at = now

        if code == self.current_action_code:
            self.pending_code = None
            return self._result(now)

        if force:
            self._commit(code, now)
            return self._result(now)

        direct_sleep_bridge = (
            self.current_action_code == SLEEP_ACTION_CODE
            and code == WAKE_BRIDGE_ACTION_CODE
        )
        direct_sleep_loop = (
            self.current_action_code == WAKE_BRIDGE_ACTION_CODE
            and code == SLEEP_ACTION_CODE
        )
        if direct_sleep_bridge or direct_sleep_loop:
            self._commit(code, now)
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

        # 检测这一帧是不是"刚好跨过一个新的循环边界"
        current_duration = _duration_of(self.current_action_code)
        elapsed = now - self.action_started_at
        completed_loops = int(elapsed // current_duration) if current_duration > 0 else 0
        just_crossed_boundary = completed_loops > self.last_completed_loops
        self.last_completed_loops = completed_loops

        if candidate_stable and just_crossed_boundary:
            self._commit(code, now)

        return self._result(now)

    def _commit(self, code, now):
        self.current_action_code = code
        self.action_started_at = now
        self.pending_code = None
        self.pending_since = None
        self.last_completed_loops = 0

    def _result(self, now):
        name = ACTION_NAMES.get(self.current_action_code, self.current_action_code)
        return {
            "action_code": self.current_action_code,
            "action_name": name,
            "duration_so_far": round(now - self.action_started_at, 2),
        }


class RuleBasedDecisionEngine:
    """
    整合入口：喂入线路B/C/D的state，输出最终动作决策。
    每次线路B/C/D数据更新就调用一次update()，内部各层按自己的节奏处理频率/防抖问题，
    不需要调用方关心。
    """

    def __init__(self):
        self.eui_engine = EUIEngine()
        self.m_resolver = MResolver()
        self.m1_duration_limiter = M1DurationLimiter()
        self.m4_idle_cycler = M4IdleCycler()
        self.semantic_transition_guard = SemanticTransitionGuard()
        self.action_selector = ActionSelector()
        self.hold_touch_sequencer = HoldTouchActionSequencer()
        self.speech_attention_gate = SpeechAttentionGate()
        self._prev_eye_contact = False
        self._prev_intense_shaking = False

    def update(self, vision_state, audio_state, touch_state=None, safety_state=None,
               physical_state=None, events=None, now=None, friendliness_score=None):
        """
        friendliness_score: B.13(可选)——当前这个人的好感度分数(1.0~5.0，None为
        中立/不参与调制)，原样透传给EUIEngine.update()，用来调制事件层刺激的
        响应幅度/回落速度，见decision_engine.py模块顶部"B.13(可选)"小节说明。
        调用方(bombu_live_demo.py)应该传"当前已识别用户的friendliness_score"，
        没有已识别用户/用户库未启用时不传(按中立处理)。
        """
        now = now if now is not None else time.time()
        events = events or {}
        sleeping = self.action_selector.current_action_code == SLEEP_ACTION_CODE
        eye_contact = bool(vision_state.get("eye_contact", False)) if not sleeping else False
        eye_contact_just_started = eye_contact and not self._prev_eye_contact
        self._prev_eye_contact = eye_contact
        decision_vision_state = {} if sleeping else vision_state
        decision_events = dict(events)
        if sleeping:
            decision_events["gesture_just_detected"] = False
            friendliness_score = None
        intense_shaking = bool(
            physical_state and physical_state.get("shake_intensity_active")
        )
        intense_shaking_just_started = (
            intense_shaking and not self._prev_intense_shaking
        )
        self._prev_intense_shaking = intense_shaking
        effective_touch_state = None if intense_shaking else touch_state

        # "用户没面对机器人时，speech全部不算数"：先算出这一帧的speech_counts，
        # 再统一传给EUIEngine和MResolver，两边判定标准保持一致。见SpeechAttentionGate。
        # 睡觉时视觉线路被决策层屏蔽，但任意speech_detected仍允许作为唤醒信号。
        speech_counts = (
            bool(audio_state.get("speech_detected", False))
            if sleeping else self.speech_attention_gate.update(vision_state, audio_state)
        )

        eui_bits = self.eui_engine.update(decision_vision_state, audio_state, decision_events,
                                           physical_state, now,
                                           speech_counts=speech_counts,
                                           touch_state=effective_touch_state,
                                           friendliness_score=friendliness_score)
        if sleeping:
            if safety_state and safety_state.get("is_triggered"):
                m, m_reason = "SAFETY_OVERRIDE", "safety_state.is_triggered"
            elif intense_shaking:
                m, m_reason = "M3", "neck_tracking_error=intense_shaking(sleep_wake)"
            elif touch_state and touch_state.get("touch_detected"):
                m = "M3"
                m_reason = f"touch_detected({touch_state.get('touch_type', '?')};sleep_wake)"
            elif audio_state.get("speech_detected", False):
                m, m_reason = "M2", "speech_detected(sleep_wake)"
            else:
                m, m_reason = "M4", "睡眠锁存(视觉输入已屏蔽)"
        else:
            m, m_reason = self.m_resolver.resolve(
                vision_state, audio_state, touch_state, safety_state, events, now,
                physical_state, speech_counts=speech_counts)

        # 安全/停止/M3仍优先。其余状态下，稳定识别到倒拇指就直接进入固定的
        # M2负反馈动作；EUI刺激已在上面的eui_engine.update()中照常触发。
        thumbs_down_feedback = (
            not sleeping
            and bool(decision_vision_state.get("primary_user_detected"))
            and decision_vision_state.get("hand_gesture") == THUMBS_DOWN_GESTURE
            and m not in {"SAFETY_OVERRIDE", "COMMAND_STOP", "M3"}
        )
        if thumbs_down_feedback:
            m = "M2"
            m_reason = "hand_gesture=thumbs_down(direct_negative_feedback)"

        m, m_reason, force_action_switch = self.m1_duration_limiter.update(
            m, m_reason, now, rearm_on_m4=not sleeping,
            rearm_on_eye_contact=eye_contact_just_started)
        natural_code = build_action_code(m, eui_bits)
        if thumbs_down_feedback:
            natural_code = THUMBS_DOWN_FEEDBACK_ACTION_CODE
        final_code = self.m4_idle_cycler.update(
            m, natural_code, now,
            active_code=self.action_selector.current_action_code,
            active_started_at=self.action_selector.action_started_at,
        )

        if intense_shaking_just_started and final_code not in URGENT_ACTION_CODES:
            # Physical shaking is already confirmed upstream. Apply the EUI
            # result above and interrupt directly, including from sleep or an
            # in-progress same-priority M3 action; do not insert a wake bridge.
            self.semantic_transition_guard.reset()
        else:
            final_code = self.semantic_transition_guard.update(
                current_code=self.action_selector.current_action_code,
                desired_code=final_code,
                current_started_at=self.action_selector.action_started_at,
                now=now,
            )

        final_code, hold_force_switch = self.hold_touch_sequencer.update(
            touch_state=effective_touch_state,
            eui_bits=eui_bits,
            desired_code=final_code,
            current_code=self.action_selector.current_action_code,
            current_started_at=self.action_selector.action_started_at,
            now=now,
        )

        action = self.action_selector.update(
            final_code,
            now,
            force=(
                force_action_switch
                or hold_force_switch
                or thumbs_down_feedback
                or intense_shaking_just_started
            ),
        )

        return {
            "M": m,
            "m_reason": m_reason,  # 触发这次M判定的具体原因，供UI展示("M=xx"后面显示的那句话)
            "E": eui_bits["E"], "U": eui_bits["U"], "I": eui_bits["I"],
            "E_bit": eui_bits["E_bit"], "U_bit": eui_bits["U_bit"], "I_bit": eui_bits["I_bit"],
            "eui_reasons": eui_bits["reasons"],  # 当前正在影响EUI的原因，按影响力排序，供UI展示
            "eui_reasons_by_dimension": eui_bits["reasons_by_dimension"],  # 同一份数据按E/U/I拆开，每维度氛围+事件两行
            # 2026-07新增：这一帧EUIEngine内部实际触发过的事件层刺激key列表，
            # 原样透传，供B.12友好度打分等下游消费方使用，见EUIEngine.update()里
            # fired_stimuli字段的说明。
            "fired_stimuli": eui_bits["fired_stimuli"],
            "hold_touch_phase": self.hold_touch_sequencer.phase,
            "hold_touch_action_code": self.hold_touch_sequencer.hold_code,
            "touch_input_suppressed_by_intense_shaking": intense_shaking,
            "vision_input_suppressed": sleeping,
            **action,
        }
