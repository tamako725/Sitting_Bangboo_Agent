"""
线路C - 主文件（C.1 - C.5，Pipeline已打通，阶段性收尾）

已实现：
    C.1 语音起止检测
        speech_detected: 基于VAD(Silero VAD)的持续检测开关信号
        起点：连续多帧确认为人声才触发(约60-100ms)，过滤瞬时噪声误触发
        终点：静音容忍(约500-800ms)，避免说话中间的自然停顿被切碎
        最大录音时长上限(10秒)，防止异常情况下永不触发结束
        近场语音过滤：VAD判断是人声 且 音量达到近场门槛，两者都满足才采纳，
                     用于降低远处旁人说话被误触发的概率(单声道麦克风只能用
                     音量做近似判断，不是真正的空间定位，见NEAR_FIELD_MIN_RMS注释)
    ASR：语音转文本
        用SenseVoice(通过FunASR调用)，说话结束(speech_end)后转成文字。
    C.2 语音情绪识别(angry/happy/sad/neutral/fear/disgust/surprise/unknown)
        复用SenseVoice的原始输出标签，不需要额外模型、不增加耗时。
    C.3 关键词检测(场景二：基于ASR文本匹配，不是常驻低功耗监听)
        在识别出的文本里查找"邦布"/"伊艾斯"及其同音字/音近字变体。
    C.4 特殊声音事件检测
        巨响检测(loud_noise)：能量(RMS)突变 + 基线(带预热期和下限保护)，纯信号处理。
        音乐节拍检测(beat_detected)：librosa.beat.beat_track + 前后窗口一致性
                     (容忍倍频/半频歧义) + onset尖锐度，双判据防误判。
        两者都独立于VAD说话状态机运行(巨响/音乐不属于"说话"范畴)。
    C.5 语义意图分类(semantic_intent)
        用bge-small-zh-v1.5做embedding相似度匹配(最近邻检索)，
        输出12类枚举之一：unknown/greeting/praise/question/command/
        command_stop/goodbye/comfort_seeking/emotional_disclosure/
        touch_affection/teasing/environmental_play。
        方案的核心优点：输出空间结构上就是这12个类别，不需要额外写校验/兜底逻辑，
        跟command_stop这种直接接safety_state的安全关键类别搭配起来风险更低。
        这5大类的分组信息(安全直达/行为指令/情绪修饰/环境线索/无信息)只是给
        decision_engine接入时参考，本文件只负责产出12类标签本身，不做分组路由。

========== 已知问题清单(阶段性收尾，暂不继续深挖，后续按需回来处理) ==========

    1. C.3 关键词检测准确率不理想
       同音字变体覆盖不全，且用户已提供的扩展变体表里有几个高风险条目
       ("帮助"/"斑"/"y"/"Yes"/"ES"/"BS")，字符太短或太常见，
       实测已验证"帮助"这类词会在日常对话里被误触发。
       后续方向：收集更多真实误识别样本扩充变体表；或考虑给关键词加上下文约束
       (比如只在句首/句尾匹配，或要求前后有语气停顿)，减少子串匹配的误报面。

    2. speech_directed_to_robot 仍是占位实现，恒返回"unknown"
       需要方向/音量/语气等更多信号综合判断，本阶段未展开。

    3. 近场语音过滤(NEAR_FIELD_MIN_RMS)是纯音量近似方案，非真正空间定位
       远处大声说话可能比近处小声说话音量还大，这种情况会判断错误。
       如果后续误判率不可接受，可能需要考虑麦克风阵列+声源定位/波束成形方案，
       这是当前单声道硬件条件下能做到的最实际近似。

    4. 巨响/节拍检测的所有阈值均为占位或初步校准值，尚未在真实使用环境
       (实际机器人摆放位置、实际背景噪声水平)下充分调优，仅完成了合成数据的
       单元测试验证，真实场景效果需要进一步实测调整。

    5. C.5语义意图分类的ANCHOR_EXAMPLES(每类的锚点例句)和MIN_SIMILARITY_THRESHOLD
       都是占位版本，例句是按类别语义直觉写的，没有用真实用户语料校准过。
       另外"question"这一类在之前讨论5大分组时被漏掉了，没有归到"安全直达/
       行为指令/情绪修饰/环境线索/无信息"这5组里的任何一组——这不影响这次先把
       12类分类器本身做出来，但接入decision_engine前需要单独确认question该归哪组。

运行方式：
    pip install sounddevice numpy silero-vad torch funasr librosa
    pip install sentence-transformers modelscope

    (如果 pip install sounddevice 报错缺 portaudio，Mac上先
     brew install portaudio 再重试)

    首次运行会自动从ModelScope下载SenseVoice模型权重(几百MB)和
    bge-small-zh-v1.5模型权重(约100MB量级)，下载一次后本地缓存，
    之后运行不会重复下载。

    python line_c_dev.py
        跑完整pipeline(需要麦克风、需要联网下载模型)。

    python line_c_dev.py --selftest
        只跑C.5语义意图分类器的离线逻辑自测(用假编码器，不需要真实模型/麦克风)，
        只验证最近邻检索+低置信度兜底+空文本处理这部分代码逻辑本身，
        不验证bge模型的真实语义效果——真实效果需要在能联网下载模型的环境下，
        用真实说话样本实测校准MIN_SIMILARITY_THRESHOLD。

按 Ctrl+C 退出。
"""

import argparse
import math
import os
import time
import queue
import re
import sys
from collections import deque

try:
    import coverage
    if not hasattr(coverage, "types") or not hasattr(coverage.types, "Tracer"):
        sys.modules["coverage"] = None
except ImportError:
    pass

import numpy as np
import librosa
try:
    import sounddevice as sd
    _SOUNDDEVICE_IMPORT_ERROR = None
except (ImportError, OSError) as error:
    # The production adapter captures with ALSA/arecord and only reuses the
    # signal-processing classes in this legacy module. Keep that path usable
    # on hosts without the optional PortAudio runtime.
    sd = None
    _SOUNDDEVICE_IMPORT_ERROR = error
import torch
from scipy.signal import resample_poly
from silero_vad import load_silero_vad
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from sentence_transformers import SentenceTransformer
from modelscope import snapshot_download

# ---------- C.1 配置区 ----------
SAMPLE_RATE = 16000   # Silero VAD要求的采样率(支持8000/16000)，SenseVoice也支持16kHz输入
FRAME_SIZE = 512       # Silero VAD在16kHz下要求每次输入正好512个样本，不能随便改
FRAME_DURATION_MS = FRAME_SIZE / SAMPLE_RATE * 1000  # 由FRAME_SIZE反推，约32ms

VAD_THRESHOLD = 0.45           # 与引导校准链路的实测起点一致
VAD_CONTINUE_THRESHOLD = 0.33  # 已开始后使用较低门槛，避免句中轻声被切断
SPEECH_START_CONFIRM_MS = 64   # 2帧（约64ms）确认，保留短称呼的句首
SPEECH_END_SILENCE_MS = 600    # 优先保证实时体感；现场若出现句中误切可再调高
MAX_RECORDING_SECONDS = 10     # 最大录音时长上限，防止异常情况下永不触发结束

# 近场语音过滤：单声道麦克风没有方向信息，没法做真正的"声源定位/离得多近"判断，
# 只能用音量当代理指标——离麦克风近的人声音量通常明显大于远处的人。
# 这不是精确的空间定位方案，是有局限的(比如远处大声说话可能比近处小声说话音量还大)，
# 但没有麦克风阵列/声源定位硬件的情况下，这是能做到的最实际的近似方案。
#
# 重要：近场过滤只用于"要不要开始录一段话"的起点判断(这一步宁可严格一点，
# 过滤掉远处的人)，不应该用来判断"这段话有没有说完"——一旦已经确认在录某人的话，
# 说话过程中音量的自然起伏(轻声的字、换气前后)不该被误判成"这人不说话了"，
# 终点判断只看纯VAD结果，不再叠加近场门槛，否则长句子容易被提前切断。
NEAR_FIELD_MIN_RMS = 0.006  # 校准链路的启动值；生产链路会再根据环境底噪自适应

SPEECH_START_CONFIRM_FRAMES = max(1, round(SPEECH_START_CONFIRM_MS / FRAME_DURATION_MS))
SPEECH_END_SILENCE_FRAMES = max(1, round(SPEECH_END_SILENCE_MS / FRAME_DURATION_MS))
MAX_RECORDING_FRAMES = round(MAX_RECORDING_SECONDS * 1000 / FRAME_DURATION_MS)


class AdaptiveVADThresholds:
    """从环境底噪校准近场RMS门槛，并为语音延续判断提供滞回。"""

    def __init__(self, calibration_seconds=2.5, vad_threshold=VAD_THRESHOLD):
        self.calibration_frames = max(
            1, round(float(calibration_seconds) * SAMPLE_RATE / FRAME_SIZE)
        )
        self.vad_threshold = float(vad_threshold)
        self.rms_threshold = NEAR_FIELD_MIN_RMS
        self.noise_rms = 0.0
        self._samples = []

    @property
    def calibrating(self):
        return len(self._samples) < self.calibration_frames

    def update(self, rms):
        if self.calibrating:
            self._samples.append(float(rms))
            self.noise_rms = float(np.median(self._samples))
            self.rms_threshold = float(np.clip(self.noise_rms * 2.5, 0.002, 0.03))
        return self.calibrating

    def classify(self, probability, rms):
        start = probability >= self.vad_threshold and rms >= self.rms_threshold
        continuing = probability >= max(0.08, min(0.9, self.vad_threshold - 0.12))
        return start, continuing


def get_audio_input_device():
    """
    允许现场联调时用 BOMBU_AUDIO_DEVICE 指定麦克风设备。
    sounddevice 既接受整数设备号，也接受设备名字符串；空值则使用系统默认输入。
    """
    raw_device = os.environ.get("BOMBU_AUDIO_DEVICE")
    if not raw_device:
        return None
    try:
        return int(raw_device)
    except ValueError:
        return raw_device


def get_audio_stream_config():
    """
    返回 sounddevice 输入流配置。
    麦克风硬件不一定支持16kHz直采，因此按硬件默认采样率打开，再重采样到SAMPLE_RATE。
    """
    if sd is None:
        raise RuntimeError(
            "sounddevice requires the optional PortAudio runtime; "
            "the production arecord adapter does not require it"
        ) from _SOUNDDEVICE_IMPORT_ERROR
    audio_input_device = get_audio_input_device()
    raw_sample_rate = os.environ.get("BOMBU_AUDIO_SAMPLE_RATE")
    if raw_sample_rate:
        input_sample_rate = int(raw_sample_rate)
    else:
        query_device = audio_input_device
        if query_device is None:
            default_device = sd.default.device
            if isinstance(default_device, (list, tuple)):
                query_device = default_device[0]
            else:
                query_device = default_device
        input_sample_rate = int(round(sd.query_devices(query_device, "input")["default_samplerate"]))

    input_blocksize = max(1, round(FRAME_SIZE * input_sample_rate / SAMPLE_RATE))
    return audio_input_device, input_sample_rate, input_blocksize


def convert_input_audio_frame(frame_audio, input_sample_rate):
    """把麦克风输入帧转换成16kHz、FRAME_SIZE长度，供VAD/ASR管线使用。"""
    frame_audio = frame_audio.astype(np.float32, copy=False)
    if input_sample_rate != SAMPLE_RATE:
        gcd = math.gcd(input_sample_rate, SAMPLE_RATE)
        frame_audio = resample_poly(
            frame_audio,
            SAMPLE_RATE // gcd,
            input_sample_rate // gcd,
        ).astype(np.float32, copy=False)

    if len(frame_audio) > FRAME_SIZE:
        return frame_audio[:FRAME_SIZE]
    if len(frame_audio) < FRAME_SIZE:
        return np.pad(frame_audio, (0, FRAME_SIZE - len(frame_audio))).astype(np.float32, copy=False)
    return frame_audio


class SpeechEndpointDetector:
    """
    对应文档 C.1：语音起止检测。
    维护一个简单的状态机：
        IDLE(静音) --连续N帧判定为人声--> SPEAKING(说话中) --静音持续够久--> IDLE

    起点确认：避免瞬时噪声(比如一声咳嗽、椅子响)被误判成"开始说话"。
    终点的静音容忍：避免说话中间的自然停顿(换气、想词)被切成好几段。

    重要：起点和终点用的"是不是人声"信号不是同一个，见update()参数说明。
    """

    def __init__(self):
        self.state = "IDLE"                   # IDLE / SPEAKING
        self.consecutive_speech_frames = 0     # 用于起点确认计数
        self.consecutive_silence_frames = 0    # 用于终点确认(静音容忍)计数
        self.speech_frame_count = 0            # 当前这段语音已经录了多少帧，用于最大时长限制
        self.audio_buffer = []                 # 当前这段语音的音频数据缓冲区
        self.pre_buffer = []                   # 起点确认期间的音频，确认后一并计入，避免开头丢字

    def update(self, frame_audio, is_speech_frame_for_start, is_speech_frame_for_continue):
        """
        每个音频块(512样本)调用一次。
        frame_audio: 这一帧的原始音频数据(numpy float32 array，长度512)
        is_speech_frame_for_start: 用于起点确认的信号，建议是"VAD且近场"(严格)，
                                    避免远处的人随口说句话就把录音启动了
        is_speech_frame_for_continue: 用于终点判断(是否还在继续说话)的信号，
                                    建议只用纯VAD结果(宽松)，不要叠加近场门槛——
                                    已经在录某人的话了，中途音量的自然起伏不该被
                                    误判成"这人不说话了"，否则长句子容易被提前切断

        返回事件字符串: "speech_start" / "speech_continue" / "speech_end" /
                        "speech_end_forced" / "silence"
        """
        if self.state == "IDLE":
            if is_speech_frame_for_start:
                self.consecutive_speech_frames += 1
                self.pre_buffer.append(frame_audio)
                if self.consecutive_speech_frames >= SPEECH_START_CONFIRM_FRAMES:
                    # 正式确认开始说话，把起点确认期间攒的音频一并计入，避免开头被截断
                    self.state = "SPEAKING"
                    self.audio_buffer = list(self.pre_buffer)
                    self.pre_buffer = []
                    self.speech_frame_count = len(self.audio_buffer)
                    self.consecutive_silence_frames = 0
                    return "speech_start"
                return "silence"
            else:
                self.consecutive_speech_frames = 0
                self.pre_buffer = []
                return "silence"

        else:  # SPEAKING
            self.speech_frame_count += 1
            self.audio_buffer.append(frame_audio)  # 静音容忍期内的音频也保留，避免掐头去尾

            if is_speech_frame_for_continue:
                self.consecutive_silence_frames = 0
            else:
                self.consecutive_silence_frames += 1

            if self.consecutive_silence_frames >= SPEECH_END_SILENCE_FRAMES:
                return self._finish_speech()

            if self.speech_frame_count >= MAX_RECORDING_FRAMES:
                return self._finish_speech(forced=True)

            return "speech_continue"

    def _finish_speech(self, forced=False):
        self.state = "IDLE"
        self.consecutive_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.speech_frame_count = 0
        return "speech_end_forced" if forced else "speech_end"

    def get_buffered_audio(self):
        """返回当前累积的完整语音片段音频数据(numpy array)，供后续ASR等模块使用"""
        if not self.audio_buffer:
            return np.array([], dtype=np.float32)
        return np.concatenate(self.audio_buffer)


def judge_speech_directed_to_robot():
    """
    占位实现。对应文档：speech_directed_to_robot 需要综合方向/音量/语气等线索判断，
    置信度不够时要保守输出，避免机器人对着环境里的对话/电话声莫名其妙搭话。
    C.1阶段先不做这个判断，后续单独实现，暂时统一返回unknown。
    """
    return "unknown"


# ---------- C.3 关键词检测配置区(场景二：基于ASR文本匹配) ----------
# 键: 关键词的"标准形式"(命中后统一返回这个，不管具体是哪个变体命中的)
# 值: 所有需要匹配的读音变体(含标准写法本身)，用于覆盖不同人发音在ASR识别后
#     可能出现的同音字/音近字偏差，已按实测反馈更新。
#
# 高风险提醒(务必看)：下面标了*的几个变体是常见词/单字符/短英文片段，
# 用"子串匹配"的方式很容易在正常聊天里被误触发，等你实测后如果发现日常对话
# 频繁被误判成"检测到关键词"，优先怀疑并移除这几个：
#   "帮助" —— 是极常见的日常词("我需要帮助")，几乎必然导致大量误触发
#   "斑"   —— 单字符，会命中"斑马""斑点"等大量无关词
#   "y" / "Yes" / "ES" / "BS" —— 太短的英文片段，容易在无关内容里偶然出现
KEYWORD_VARIANTS = {
    "邦布": [
        "邦布", "帮布", "帮不", "帮部", "帮步",
        "邦不", "邦部", "邦步", "棒布", "梆布",
        "汪助", "斑", "裆布", "帮助", "浜部",
        "半布", "安す", "光布", "帮户", "帆布",
    ],
    "伊艾斯": [
        "伊艾斯", "伊爱斯", "依爱斯", "衣爱斯", "医爱斯",
        "伊艾丝", "伊爱丝", "依艾斯", "衣艾斯", "y",
        "Yes", "ES", "BS",
        "一爱斯", "一艾斯", "一艾丝", "一爱丝",
        "一爱死", "一艾死", "一爱思", "一艾思",
        "一爱司", "一艾司", "イ斯",
    ],
}



def detect_keyword(asr_text):
    """
    对应文档 C.3 场景二：基于ASR文本的关键词匹配。
    在识别出的文本里查找目标关键词及其同音变体，命中任意一个变体都统一返回
    关键词的标准形式，下游不需要关心具体是哪个变体命中的。

    返回: 匹配到的标准关键词("邦布"/"伊艾斯")，都没匹配到返回"none"
    """
    if not asr_text:
        return "none"
    for standard_form, variants in KEYWORD_VARIANTS.items():
        if any(variant in asr_text for variant in variants):
            return standard_form
    return "none"


# ---------- C.4 巨响检测配置区 ----------
# 纯信号处理，不需要模型，逐帧(约32ms一次)运行，不受VAD说话状态影响
LOUD_NOISE_ENERGY_RATIO = 100.0        # 当前帧RMS超过基线这个倍数，判定为巨响
LOUD_NOISE_BASELINE_EMA_ALPHA = 0.05   # 能量基线的指数滑动平均系数，只在非巨响时更新
LOUD_NOISE_COOLDOWN_SECONDS = 1.0      # 巨响触发后的冷却时间，避免同一声巨响的余振被重复触发
LOUD_NOISE_WARMUP_FRAMES = 20          # 用最初这么多帧的RMS均值初始化基线(而不是只用第一帧)，
                                        # 避免音频设备刚打开时第一帧可能是静音/异常值，把基线锚定在接近0的位置
LOUD_NOISE_BASELINE_FLOOR = 0.003      # 基线不会低于这个值，避免长时间安静后基线趋近0，
                                        # 导致后面任何声音相对基线都显得像"无穷倍"的巨响(占位，需实测)


class LoudNoiseDetector:
    """
    对应文档 C.4：巨响检测。
    监测音频能量(RMS)的瞬时突变，基于一个持续更新的基线判断，纯信号处理，不需要模型。
    跟线路B遮挡摄像头检测里"亮度基线"的设计思路是同一套：只在没触发时更新基线，
    避免异常事件本身的数据污染了"正常"基线。

    已知问题及修复：如果直接用"第一帧"初始化基线，音频设备刚打开时第一帧有时是静音
    (RMS≈0)，会把基线锚定在接近0的位置，之后任何声音相对这个基线都是"无穷倍"，
    不管LOUD_NOISE_ENERGY_RATIO设多高都拦不住(实测过，设成100依然会首次必然误报)。
    修复：用最初LOUD_NOISE_WARMUP_FRAMES帧的RMS均值来初始化基线，并给基线设一个下限，
    双重保险避免基线被异常低值污染。
    """

    def __init__(self):
        self.energy_baseline = None
        self.warmup_samples = []
        self.last_trigger_time = None  # None代表"从未触发过"，不用0.0，避免跟真实时间戳0点混淆

    def update(self, frame_audio, now):
        """
        每个音频块(512样本)调用一次。
        返回 (is_loud_noise_bool, debug_info_dict)
        预热阶段(还没攒够LOUD_NOISE_WARMUP_FRAMES帧)始终返回False，不做判断。
        """
        rms = float(np.sqrt(np.mean(frame_audio ** 2)))

        if self.energy_baseline is None:
            self.warmup_samples.append(rms)
            if len(self.warmup_samples) < LOUD_NOISE_WARMUP_FRAMES:
                return False, {"rms": rms, "baseline": None}  # 预热中，不做判断
            self.energy_baseline = max(float(np.mean(self.warmup_samples)), LOUD_NOISE_BASELINE_FLOOR)
            self.warmup_samples = []

        in_cooldown = (
            self.last_trigger_time is not None
            and now - self.last_trigger_time < LOUD_NOISE_COOLDOWN_SECONDS
        )

        is_loud = (
            not in_cooldown
            and rms > self.energy_baseline * LOUD_NOISE_ENERGY_RATIO
        )

        if is_loud:
            self.last_trigger_time = now
        else:
            # 只在没有巨响时更新基线，避免巨响本身的能量污染了"正常"基线；同时不让基线低于下限
            alpha = LOUD_NOISE_BASELINE_EMA_ALPHA
            updated_baseline = (1 - alpha) * self.energy_baseline + alpha * rms
            self.energy_baseline = max(updated_baseline, LOUD_NOISE_BASELINE_FLOOR)

        debug_info = {"rms": rms, "baseline": self.energy_baseline}
        return is_loud, debug_info


# ---------- C.4 音乐节拍检测配置区 ----------
# 需要滚动缓冲区攒够几秒数据才能判断，不能逐帧跑，librosa这块计算量不小，
# 节拍规律性本来也需要看几秒的数据才有意义
BEAT_ANALYSIS_WINDOW_SECONDS = 4.0     # 节拍分析用的滚动窗口长度
BEAT_ANALYSIS_INTERVAL_SECONDS = 1.0   # 每隔多久跑一次节拍分析
BEAT_MIN_COUNT = 4                     # 窗口内至少检测到这么多个拍子，才有意义判断"存在稳定节拍"
BEAT_MIN_TEMPO = 40                    # 估出的BPM在这个范围内才算合理的音乐节拍(过滤掉噪声导致的离谱估计)
BEAT_MAX_TEMPO = 220
BEAT_TEMPO_CONSISTENCY_TOLERANCE_BPM = 12.0  # 前后两半窗口独立估出的tempo(已做倍频归一化后)，
                                        # 相差不能超过这个值
BEAT_ONSET_PEAKINESS_THRESHOLD = 9.0   # onset envelope的"尖锐度"(峰值/均值)超过这个值，
                                        # 才认为有明显的节奏性起伏，否则大概率是平坦的环境噪音(占位，需实测)


def _tempo_ratio_consistent(tempo_a, tempo_b, tolerance_bpm):
    """
    判断两个tempo估计是否"一致"，同时容忍倍频/半频歧义
    (节拍估计算法的经典已知问题：同一段音乐，不同窗口有时会把节奏理解成
    "一倍速"还是"两倍速"，比如90BPM和180BPM可能是同一个节奏的两种合理表述，
    数值上差异很大，但实际上是"一致"的，不应该被当成"没有稳定节拍")
    """
    if tempo_a <= 0 or tempo_b <= 0:
        return False
    for ratio in (1.0, 2.0, 0.5):
        if abs(tempo_a * ratio - tempo_b) <= tolerance_bpm:
            return True
    return False


class BeatDetector:
    """
    对应文档 C.4：音乐节拍检测(beat_detected)。
    用librosa.beat.beat_track做节拍追踪，而不是简单的onset_detect：
    beat_track内部用动态规划找一个自洽的稳定拍子序列，比"把所有声音起始点方差算一下"
    要鲁棒得多——单纯用onset_detect容易把一次敲击声的起音和尾音都当成独立的两个事件，
    干扰真正的节拍间隔判断。

    已知问题及修复(共两轮)：
    第一轮问题：beat_track本身没有"这里到底有没有节拍"的判断能力，喂给它纯环境噪音，
    也会强行算出一个看起来合理的BPM。修复：前后两半窗口独立估tempo，要求基本一致。

    第二轮问题：真实音乐测试时发现，即使是真的在放音乐，前后两半窗口的tempo估计
    有时差异很大——这是节拍估计算法的经典"倍频/半频歧义"，同一个节奏，不同窗口
    可能被理解成不同的"倍速"(比如90BPM vs 180BPM)，数值上差很多，但其实是一致的。
    同时环境噪音仍然偶尔能凑出前后一致的虚假节奏。
    修复：① 一致性判断时容忍倍频/半频关系；② 额外加一个独立判据——onset envelope
    的"尖锐度"(峰值/均值)，真实音乐的节奏起伏有清晰尖锐的峰值，环境噪音的起伏更平坦，
    两个判据都满足才认为存在稳定节拍，双重防线，不单独依赖数值巧合。
    """

    def __init__(self):
        self.audio_buffer = deque()  # [(timestamp, frame_audio), ...]
        self.last_analysis_time = 0.0
        self.beat_detected = False

    def update(self, frame_audio, now):
        """
        每个音频块调用一次，持续累积滚动缓冲区；按节流间隔才真正跑一次节拍分析。
        返回 beat_detected(bool)，未到分析时机时返回上一次的结果(不是每帧都是新结果)。
        """
        self.audio_buffer.append((now, frame_audio))
        while self.audio_buffer and now - self.audio_buffer[0][0] > BEAT_ANALYSIS_WINDOW_SECONDS:
            self.audio_buffer.popleft()

        if now - self.last_analysis_time < BEAT_ANALYSIS_INTERVAL_SECONDS:
            return self.beat_detected

        self.last_analysis_time = now

        min_samples_needed = int(BEAT_ANALYSIS_WINDOW_SECONDS * SAMPLE_RATE * 0.5)
        buffered_samples = len(self.audio_buffer) * FRAME_SIZE
        if buffered_samples < min_samples_needed:
            self.beat_detected = False  # 缓冲区数据还不够多，不做判断
            return self.beat_detected

        audio_data = np.concatenate([f for _, f in self.audio_buffer])

        try:
            tempo, beat_frames = librosa.beat.beat_track(y=audio_data, sr=SAMPLE_RATE, units="time")
            tempo_value = float(np.asarray(tempo).reshape(-1)[0])
            num_beats = len(beat_frames)

            # 判据1：前后两半窗口独立估tempo，容忍倍频/半频关系
            half = len(audio_data) // 2
            tempo_first, _ = librosa.beat.beat_track(y=audio_data[:half], sr=SAMPLE_RATE)
            tempo_second, _ = librosa.beat.beat_track(y=audio_data[half:], sr=SAMPLE_RATE)
            tempo_first_value = float(np.asarray(tempo_first).reshape(-1)[0])
            tempo_second_value = float(np.asarray(tempo_second).reshape(-1)[0])
            tempo_consistent = _tempo_ratio_consistent(
                tempo_first_value, tempo_second_value, BEAT_TEMPO_CONSISTENCY_TOLERANCE_BPM
            )

            # 判据2：onset envelope尖锐度，独立于tempo数值，专门防噪声误判
            onset_env = librosa.onset.onset_strength(y=audio_data, sr=SAMPLE_RATE)
            peakiness = float(onset_env.max() / (onset_env.mean() + 1e-8))
            has_clear_rhythm = peakiness >= BEAT_ONSET_PEAKINESS_THRESHOLD

            self.beat_detected = (
                BEAT_MIN_TEMPO <= tempo_value <= BEAT_MAX_TEMPO
                and num_beats >= BEAT_MIN_COUNT
                and tempo_consistent
                and has_clear_rhythm
            )
        except Exception as e:
            print(f"节拍检测出错(跳过这一次): {e}")
            self.beat_detected = False

        return self.beat_detected


# ---------- ASR 配置区 ----------
ASR_DEVICE = "cpu"  # SenseVoice通过FunASR调用，device可选"cpu"/"cuda:0"，
                     # Apple Silicon下如果装了支持mps的torch，也可以尝试改成"mps"看是否更快，
                     # 不确定是否兼容时先用"cpu"保证能跑通
MIN_ASR_AUDIO_SECONDS = 0.3  # 音频片段太短(可能是误触发的极短噪声)就不送去ASR，省一次无意义的推理

# ---------- C.2 语音情绪识别配置区(复用SenseVoice原始输出，不需要额外模型) ----------
# SenseVoice原始输出格式类似: <|zh|><|HAPPY|><|Speech|><|withitn|>今天天气怎么样？
# 标签依次是: 语种 / 情绪 / 声音事件 / 是否做了标点数字格式化
# 映射到线路B/C统一使用的7类标准情绪词表(angry/happy/sad/neutral/fear/disgust/surprise/unknown)
SENSEVOICE_EMOTION_TAG_MAP = {
    "HAPPY": "happy",
    "SAD": "sad",
    "ANGRY": "angry",
    "NEUTRAL": "neutral",
    "FEARFUL": "fear",
    "DISGUSTED": "disgust",
    "SURPRISED": "surprise",
}


def extract_emotion_from_raw_text(raw_text):
    """
    从SenseVoice的原始输出(rich_transcription_postprocess清洗之前)里解析情绪标签。
    遍历所有标签找第一个能匹配情绪词表的，不硬编码标签出现的位置顺序，更稳妥。
    没找到匹配的情绪标签(比如模型判断不确定)时返回unknown，不编造结果。
    """
    tags = re.findall(r"<\|([^|]+)\|>", raw_text)
    for tag in tags:
        mapped = SENSEVOICE_EMOTION_TAG_MAP.get(tag.upper())
        if mapped:
            return mapped
    return "unknown"


def load_asr_model():
    """
    加载SenseVoice模型(通过FunASR的AutoModel加载)。
    不传vad_model参数：因为C.1已经自己做了VAD和端点检测，喂给SenseVoice的已经是
    切好的单段语音，不需要它再做一次VAD分段，避免重复处理。
    """
    return AutoModel(model="iic/SenseVoiceSmall", device=ASR_DEVICE, disable_update=True)


def transcribe_audio(asr_model, audio_segment):
    """
    对应"ASR：语音转文本" + "C.2语音情绪识别"两部分。
    SenseVoice的原始输出本身就带情绪标签(在rich_transcription_postprocess清洗掉之前)，
    这里顺手把它解析出来，不需要额外推理、不增加任何耗时，等于免费拿到C.2的结果。

    输入: audio_segment，C.1切好的一段完整语音(numpy float32 array, 16kHz)
    返回: (clean_text, speech_emotion)
        clean_text: 识别出的干净文本(字符串)，识别失败或音频太短时为空字符串
        speech_emotion: angry/happy/sad/neutral/fear/disgust/surprise/unknown，
                         跟线路B表情识别的类别体系保持一致
    """
    duration_s = len(audio_segment) / SAMPLE_RATE
    if duration_s < MIN_ASR_AUDIO_SECONDS:
        return "", "unknown"

    try:
        result = asr_model.generate(
            input=audio_segment,
            cache={},
            language="auto",  # 自动语种检测("zh"/"en"/"yue"/"ja"/"ko"等)
            use_itn=True,      # 输出带标点和数字格式化，更适合直接展示/下游语义理解用
        )
        raw_text = result[0]["text"]
        clean_text = rich_transcription_postprocess(raw_text)
        speech_emotion = extract_emotion_from_raw_text(raw_text)
        return clean_text, speech_emotion
    except Exception as e:
        print(f"ASR识别出错(跳过这一次): {e}")
        return "", "unknown"


# ---------- C.5 语义意图分类配置区(embedding相似度匹配) ----------
#
# 12类枚举，归成5大类，分组依据是"decision_engine应该怎么处理这类intent"，
# 不是纯语义分类——这样接入decision_engine时，同一组内的intent处理方式是一致的。
#
#   安全直达类：command_stop
#       用户明确要求停止/中断。跳过EUI，直接接safety_state，借用安全打断机制，
#       不能走慢速追赶。这是12类里唯一一个"分类错了会有安全后果"的类别，
#       实测阶段要重点验证这一类的召回率(宁可误报也不能漏报)。
#   行为指令类：command
#       用户提出具体行为要求("过来""开灯")，不是情绪表达。可能需要影响M判断本身
#       (比如触发特定的M2子状态)，不是简单查EUI映射表，这块留给decision_engine接入时细化。
#   情绪修饰类：greeting / praise / comfort_seeking / emotional_disclosure /
#              touch_affection / teasing / goodbye
#       表达情感/建立社交连接，不要求具体行为。统一走EUI映射表，贡献EUI target，
#       跟face_emotion/speech_emotion同一条处理路径。
#   环境线索类：environmental_play
#       不是针对机器人的直接意图表达，是"环境里发生了什么"的语义化描述，
#       性质上更接近loud_noise/beat_detected这类事件信号，可能该走M1的
#       "环境target"判断，不走情绪修饰类那条路。
#   无信息类：unknown
#       分类器判断不出来/置信度不够。不产生任何贡献，纯兜底。
#
# 遗留问题：question这一类当时讨论分组时漏掉了，没有归到上面5组里的任何一组，
# 接入decision_engine前需要单独确认它该归哪组(先猜测大概率也是"情绪修饰类"或者
# 需要单独处理走LLM问答，不能直接假设)。这次先只把分类器本身做出来，不影响这一步。

INTENT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 每类的锚点例句，都是占位版本(按类别语义直觉写的，没有用真实用户语料校准过)。
# unknown不在这里面——不存在"典型的unknown句子"这种东西，它是最高相似度低于
# MIN_SIMILARITY_THRESHOLD时的兜底结果，不是一个真正的锚点类别，见IntentClassifier说明。
ANCHOR_EXAMPLES = {
    "greeting": [
        "你好呀", "嗨", "早上好", "邦布你在吗", "在不在呀",
    ],
    "praise": [
        "你真聪明", "做得真棒", "太厉害了", "好可爱呀", "你真乖",
    ],
    "question": [
        "你叫什么名字", "现在几点了", "你喜欢什么颜色", "今天天气怎么样", "你是谁做的",
    ],
    "command": [
        "过来", "去客厅", "跟我走", "把灯打开", "转个圈",
    ],
    "command_stop": [
        "停下", "别动了", "住手", "停", "不要再动了",
    ],
    "goodbye": [
        "再见", "我走了", "晚安", "拜拜", "先这样吧",
    ],
    "comfort_seeking": [
        "我今天好累", "有点难过", "抱抱我", "陪陪我好不好", "我不太开心",
    ],
    "emotional_disclosure": [
        "今天上班好烦", "跟朋友吵架了", "我升职了", "考试没考好", "今天心情特别好",
    ],
    "touch_affection": [
        "让我摸摸你", "乖，抱一下", "过来让我抱抱", "摸摸头", "亲一下",
    ],
    "teasing": [
        "你是不是傻呀", "笨蛋机器人", "哈哈你好笨", "逗你的啦", "小笨蛋",
    ],
    "environmental_play": [
        "我们来玩游戏吧", "这是什么玩具", "放首歌吧", "一起跳舞好不好", "这个球好好玩",
    ],
}

MIN_SIMILARITY_THRESHOLD = 0.55  # 占位，需实测校准：最高相似度低于这个值就判unknown，
                                  # 不勉强凑一个可能不对的类别(跟C.2/C.3遵循的
                                  # "低置信度诚实输出unknown"原则一致)


def load_intent_model():
    """
    加载C.5语义意图分类用的bge-small-zh-v1.5句向量模型。
    走ModelScope下载(跟C.2用的SenseVoice是同一个平台，国内不用额外配代理)，
    下载后本地缓存；bge系列官方提供了sentence-transformers兼容的配置文件，
    下载到本地目录后可以直接用SentenceTransformer加载，不需要手写pooling逻辑。
    """
    model_dir = snapshot_download(INTENT_MODEL_NAME)
    return SentenceTransformer(model_dir)


class IntentClassifier:
    """
    对应C.5：语义意图分类。

    做法：把ANCHOR_EXAMPLES里所有类别的所有例句都编码成向量，输入文本也编码成向量，
    找全部锚点例句里跟输入文本最相似(余弦相似度最高)的一条，返回它所属的类别标签
    (最近邻检索，1-NN)。

    这个方案的关键优点：输出空间结构上就是ANCHOR_EXAMPLES里定义的这些类别，
    不可能输出集合外的词——对command_stop这种直接接safety_state的类别，
    这个"结构上就安全"的保证，比生成式(小LLM)方案更重要，不需要额外写输出校验。

    unknown不是一个真正的锚点类别，是最高相似度低于MIN_SIMILARITY_THRESHOLD时
    的兜底结果，低置信度诚实输出unknown，不勉强凑一个可能不对的类别。
    """

    def __init__(self, model, anchor_examples=None, min_similarity_threshold=MIN_SIMILARITY_THRESHOLD):
        """
        model: 已加载的SentenceTransformer模型(或任何提供
               .encode(texts, normalize_embeddings=True)接口的对象，
               自测时可以传入假模型，不需要真实bge权重)
        anchor_examples: 不传则用模块级的ANCHOR_EXAMPLES；自测时可以传入
               一个更小的假样本表，跟真实的12类配置解耦，方便单元测试
        """
        self.model = model
        self._min_similarity_threshold = min_similarity_threshold
        if anchor_examples is None:
            anchor_examples = ANCHOR_EXAMPLES

        self._labels = []          # 每个锚点例句对应的类别标签，跟_anchor_embeddings按行对齐
        anchor_texts = []
        for label, examples in anchor_examples.items():
            for example in examples:
                self._labels.append(label)
                anchor_texts.append(example)

        embeddings = self.model.encode(anchor_texts, normalize_embeddings=True)
        self._anchor_embeddings = np.array(embeddings)

    def classify(self, text):
        """
        返回 (intent_label, confidence)：
            intent_label: 12类枚举之一(ANCHOR_EXAMPLES里的类别 + "unknown"兜底)
            confidence: 最相似锚点例句的余弦相似度(0~1)，方便调试/后续校准阈值

        空文本直接返回("unknown", 0.0)，不浪费一次模型推理。
        """
        if not text:
            return "unknown", 0.0

        text_embedding = np.array(self.model.encode([text], normalize_embeddings=True))[0]
        # 锚点向量和输入向量都已经归一化(normalize_embeddings=True)，
        # 点积就等于余弦相似度，不需要再手动除以模长
        similarities = self._anchor_embeddings @ text_embedding
        best_idx = int(np.argmax(similarities))
        best_similarity = float(similarities[best_idx])

        if best_similarity < self._min_similarity_threshold:
            return "unknown", best_similarity

        return self._labels[best_idx], best_similarity


def _self_test():
    """
    C.5分类器的离线逻辑自测：用一个假编码器验证分类器本身的机制
    (最近邻检索 + 低置信度兜底 + 空文本处理)，不需要真实bge模型/网络/麦克风。

    注意：这个自测不验证真实语义相似度的质量——那部分依赖真实模型权重和真实
    说话样本，需要你在能联网下载模型的环境下实测校准MIN_SIMILARITY_THRESHOLD，
    这里只保证"分类器的检索和兜底逻辑本身没写错"。
    """

    class _FakeEncoder:
        """假编码器：忽略真实语义，按预先设定的向量表返回结果，只做纯逻辑单元测试用。"""

        def __init__(self, vector_table, fallback_vector):
            self._table = vector_table
            self._fallback_vector = fallback_vector

        def encode(self, texts, normalize_embeddings=True):
            return [self._table.get(t, self._fallback_vector) for t in texts]

    vec_greeting = [1.0, 0.0]
    vec_command_stop = [0.0, 1.0]
    vec_unrelated = [-1.0, 0.0]  # 跟两个锚点的余弦相似度都<=0，必定落入unknown兜底

    fake_anchor_examples = {
        "greeting": ["你好呀"],
        "command_stop": ["停下"],
    }
    fake_model = _FakeEncoder(
        vector_table={"你好呀": vec_greeting, "停下": vec_command_stop,
                      "完全不相关的输入": vec_unrelated},
        fallback_vector=vec_unrelated,
    )
    classifier = IntentClassifier(fake_model, anchor_examples=fake_anchor_examples,
                                   min_similarity_threshold=0.5)

    label, sim = classifier.classify("你好呀")
    assert label == "greeting" and sim > 0.99, f"自测失败(精确匹配greeting): {label}, {sim}"

    label, sim = classifier.classify("停下")
    assert label == "command_stop" and sim > 0.99, f"自测失败(精确匹配command_stop): {label}, {sim}"

    label, sim = classifier.classify("完全不相关的输入")
    assert label == "unknown", f"自测失败(应落入低置信度兜底): {label}, {sim}"

    label, sim = classifier.classify("")
    assert label == "unknown" and sim == 0.0, f"自测失败(空文本应直接返回unknown且不调用模型): {label}, {sim}"

    print("IntentClassifier逻辑自测通过：最近邻检索 / 低置信度兜底 / 空文本处理 均正确")
    print("(用的是假编码器，只验证分类器机制本身，不代表真实bge模型在真实语料上的分类效果)")


def main():
    print("加载Silero VAD模型(首次运行可能需要几秒初始化)...")
    vad_model = load_silero_vad()
    print("VAD模型加载完成")

    print("加载SenseVoice ASR模型(首次运行会从ModelScope下载权重，需要联网)...")
    asr_model = load_asr_model()
    print("ASR模型加载完成")

    print("加载bge-small-zh-v1.5语义意图分类模型(首次运行会从ModelScope下载权重，需要联网)...")
    intent_model = load_intent_model()
    intent_classifier = IntentClassifier(intent_model)
    print(f"语义意图分类模型加载完成，共{len(ANCHOR_EXAMPLES)}个类别、"
          f"{sum(len(v) for v in ANCHOR_EXAMPLES.values())}条锚点例句")

    print(f"帧大小: {FRAME_SIZE}样本 (~{FRAME_DURATION_MS:.1f}ms)  "
          f"起点确认: {SPEECH_START_CONFIRM_FRAMES}帧  "
          f"终点静音容忍: {SPEECH_END_SILENCE_FRAMES}帧")

    detector = SpeechEndpointDetector()
    loud_noise_detector = LoudNoiseDetector()
    beat_detector = BeatDetector()
    audio_queue = queue.Queue()
    audio_input_device, input_sample_rate, input_blocksize = get_audio_stream_config()
    if audio_input_device is not None:
        print(f"使用麦克风设备: {audio_input_device}")
    print(f"输入采样率: {input_sample_rate}Hz -> 处理采样率: {SAMPLE_RATE}Hz")

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"音频流状态警告: {status}")
        audio_queue.put(indata[:, 0].copy())  # 只取单声道

    print(f"开始监听麦克风 (处理采样率{SAMPLE_RATE}Hz)")
    print("按 Ctrl+C 退出\n")

    speech_detected = False
    last_status_print_time = 0.0

    try:
        with sd.InputStream(
            device=audio_input_device,
            samplerate=input_sample_rate,
            channels=1,
            dtype="float32",
            blocksize=input_blocksize,
            callback=audio_callback,
        ):
            while True:
                frame_audio = convert_input_audio_frame(audio_queue.get(), input_sample_rate)
                now = time.time()

                # ---------- C.4：巨响检测，先算出来，顺便复用它的RMS给近场语音过滤用 ----------
                is_loud_noise, noise_debug = loud_noise_detector.update(frame_audio, now)
                current_rms = noise_debug["rms"]

                if is_loud_noise:
                    print(f"[C.4] 检测到巨响！ RMS={noise_debug['rms']:.4f} "
                          f"基线={noise_debug['baseline']:.4f}")

                # ---------- 音乐节拍检测，同样每帧都跑，不受说话状态影响 ----------
                beat_detected = beat_detector.update(frame_audio, now)

                audio_tensor = torch.from_numpy(frame_audio)
                speech_prob = vad_model(audio_tensor, SAMPLE_RATE).item()
                is_speech_raw = speech_prob >= VAD_THRESHOLD

                # 近场语音过滤：只用于起点确认(严格)，不用于终点判断(宽松)，
                # 避免长句子说话过程中的音量自然起伏被误判成"说完了"(见配置区注释)
                is_near_field = current_rms >= NEAR_FIELD_MIN_RMS
                is_speech_frame_for_start = is_speech_raw and is_near_field
                is_speech_frame_for_continue = is_speech_raw

                event = detector.update(frame_audio, is_speech_frame_for_start, is_speech_frame_for_continue)

                if event == "speech_start":
                    speech_detected = True
                    print(f"[C.1] speech_start   (VAD概率={speech_prob:.2f})")

                elif event in ("speech_end", "speech_end_forced"):
                    speech_detected = False
                    audio_segment = detector.get_buffered_audio()
                    duration_s = len(audio_segment) / SAMPLE_RATE
                    speech_directed = judge_speech_directed_to_robot()

                    forced_tag = "(达到最大时长上限)" if event == "speech_end_forced" else ""
                    print(f"[C.1] {event}{forced_tag}  时长={duration_s:.2f}s  "
                          f"speech_directed_to_robot={speech_directed}")

                    # ---------- ASR + C.2语音情绪识别：一次调用，两个结果 ----------
                    asr_start = time.time()
                    asr_text, speech_emotion = transcribe_audio(asr_model, audio_segment)
                    asr_elapsed = time.time() - asr_start
                    if asr_text:
                        print(f"    [ASR] \"{asr_text}\"  "
                              f"speech_emotion={speech_emotion}  (识别耗时{asr_elapsed:.2f}s)")

                        # ---------- C.3：基于ASR文本的关键词检测 ----------
                        keyword = detect_keyword(asr_text)
                        if keyword != "none":
                            print(f"    [C.3] 检测到关键词: {keyword}")

                        # ---------- C.5：语义意图分类 ----------
                        intent_label, intent_confidence = intent_classifier.classify(asr_text)
                        print(f"    [C.5] semantic_intent={intent_label}  "
                              f"(相似度={intent_confidence:.2f})")
                    else:
                        print(f"    [ASR] (空/识别失败/片段太短)")

                # speech_detected 状态按1秒节流打印，避免刷屏(跟线路B的VisionState打印同一个思路)
                if now - last_status_print_time >= 1.0:
                    last_status_print_time = now
                    print(f"    [状态] speech_detected={speech_detected}  "
                          f"beat_detected={beat_detected}  "
                          f"当前VAD概率={speech_prob:.2f}")

    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在退出...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="邦布线路C：语音感知pipeline")
    parser.add_argument("--selftest", action="store_true",
                         help="只跑C.5语义意图分类器的离线逻辑自测(假编码器，不需要真实模型/麦克风)")
    args = parser.parse_args()

    if args.selftest:
        _self_test()
    else:
        main()
