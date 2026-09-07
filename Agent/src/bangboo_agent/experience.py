from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Callable
from urllib import request

from .character import load_character_profile, public_character


IDLE = "IDLE.OBSERVE.SCAN"
SAFETY_CODES = frozenset({"BOUNDARY.INTERRUPT.COMMAND", "BOUNDARY.INTERRUPT.EMERGENCY"})
TOUCH_CODES = frozenset({"TOUCH.RESPOND.ACKNOWLEDGE", "TOUCH.RESPOND.ENJOY", "TOUCH.RESPOND.RECIPROCATE", "TOUCH.SUSTAIN.RELAX", "TOUCH.SUSTAIN.PLAY"})
BOUNDARY_CODES = frozenset({"BOUNDARY.DISCOMFORT.SIGNAL", "BOUNDARY.WARNING.SOFT", "BOUNDARY.WARNING.STRONG", "BOUNDARY.REJECT.ACTION", "BOUNDARY.RECOVER.CAUTIOUS", "TOUCH.REJECT.WITHDRAW", "TOUCH.REJECT.PROTEST", "PROXIMITY.SPACE.REQUEST"})
HIGH_INTENSITY_CODES = frozenset({"SOCIAL.ENGAGE.APPROACH", "SPEECH.RESPOND.CELEBRATE", "GESTURE.RESPOND.PLAY", "TOUCH.SUSTAIN.PLAY", "TOUCH.REJECT.PROTEST", "BOUNDARY.WARNING.STRONG", "BOUNDARY.REJECT.ACTION", "IDLE.SELF_PLAY.ACTIVE"})
SHY_CODES = frozenset({"GESTURE.RESPOND.UNCERTAIN", "PROXIMITY.APPROACH.OBSERVE", "BOUNDARY.RECOVER.CAUTIOUS", "SPEECH.RESPOND.CLARIFY"})


@dataclass(frozen=True)
class ActionCard:
    action_code: str
    display_name: str
    pool: str
    intensity: float = 0.4
    duration_seconds: float = 4.0
    interruptible: bool = True
    requires_touch: bool = False
    allowed_phases: tuple[str, ...] = ()
    cooldown_seconds: float = 0.0
    playable: bool = True
    trigger_events: tuple[str, ...] = ()
    style_features: dict[str, float] = field(default_factory=dict)


def default_action_cards() -> dict[str, ActionCard]:
    definitions = (
        ("SOCIAL.NOTICE.ORIENT", "发现并转向用户", "social", ("user_appeared",)),
        ("SOCIAL.NOTICE.ACKNOWLEDGE", "确认用户存在", "social", ("user_present",)),
        ("SOCIAL.ENGAGE.INVITE", "主动邀请互动", "social", ("interaction_open",)),
        ("SOCIAL.ENGAGE.APPROACH", "积极拉近互动", "social", ("interaction_open",)),
        ("SOCIAL.ENGAGE.MAINTAIN", "维持当前互动", "social", ("user_present",)),
        ("SOCIAL.ATTENTION.RETURN", "重新吸引注意", "social", ("attention_lost",)),
        ("SOCIAL.ATTENTION.SHARE", "建立共同关注", "social", ("eye_contact",)),
        ("SOCIAL.TRANSITION.WELCOME", "欢迎进入互动", "social", ("user_approached",)),
        ("SPEECH.LISTEN.ATTEND", "认真聆听", "speech_listen", ("speech_started",)),
        ("SPEECH.LISTEN.BACKCHANNEL", "讲话中给予反馈", "speech_listen", ("speech_streaming",)),
        ("SPEECH.LISTEN.ENCOURAGE", "鼓励继续讲话", "speech_listen", ("speech_paused",)),
        ("SPEECH.RESPOND.ACKNOWLEDGE", "表示听到和理解", "speech_response", ("speech_finished",)),
        ("SPEECH.RESPOND.ANSWER", "回应问题", "speech_response", ("question_or_request",)),
        ("SPEECH.RESPOND.ACCEPT", "接受用户请求", "speech_response", ("request",)),
        ("SPEECH.RESPOND.DECLINE", "拒绝用户请求", "speech_response", ("request",)),
        ("SPEECH.RESPOND.CLARIFY", "请求用户澄清", "speech_response", ("speech_unclear",)),
        ("SPEECH.RESPOND.CELEBRATE", "积极回应好消息", "speech_response", ("positive_news",)),
        ("SPEECH.RESPOND.COMFORT", "安慰和陪伴用户", "speech_response", ("distress_disclosed",)),
        ("SPEECH.RESPOND.PLAY_ALONG", "配合用户玩笑", "speech_response", ("playful_speech",)),
        ("SPEECH.TURN.YIELD", "把表达机会留给用户", "speech_response", ("turn_transition",)),
        ("GESTURE.RESPOND.ACKNOWLEDGE", "确认看见手势", "gesture", ("gesture_detected",)),
        ("GESTURE.RESPOND.MIRROR", "模仿或呼应手势", "gesture", ("gesture_detected",)),
        ("GESTURE.RESPOND.RECIPROCATE", "回以对应互动", "gesture", ("gesture_detected",)),
        ("GESTURE.RESPOND.PLAY", "把手势转为游戏", "gesture", ("gesture_detected",)),
        ("GESTURE.RESPOND.UNCERTAIN", "对手势表示疑惑", "gesture", ("gesture_unclear",)),
        ("PROXIMITY.APPROACH.WELCOME", "欢迎用户靠近", "proximity", ("user_approaching",)),
        ("PROXIMITY.APPROACH.OBSERVE", "谨慎观察靠近", "proximity", ("user_approaching",)),
        ("PROXIMITY.NEAR.ENGAGE", "增强近距离互动", "proximity", ("user_near",)),
        ("PROXIMITY.RETREAT.FOLLOW", "关注正在离开的用户", "proximity", ("user_retreating",)),
        ("PROXIMITY.RETREAT.RETAIN", "尝试挽留用户", "proximity", ("user_retreating",)),
        ("PROXIMITY.DEPARTURE.FAREWELL", "回应用户离开", "proximity", ("user_departed",)),
        ("PROXIMITY.SPACE.REQUEST", "请求保持距离", "proximity", ("too_close",)),
        ("TOUCH.RESPOND.ACKNOWLEDGE", "确认触摸", "touch", ("touch_started",)),
        ("TOUCH.RESPOND.ENJOY", "享受温和触摸", "touch", ("gentle_touch",)),
        ("TOUCH.RESPOND.RECIPROCATE", "积极回应触摸", "touch", ("gentle_touch",)),
        ("TOUCH.SUSTAIN.RELAX", "持续触摸时放松", "touch", ("touch_held",)),
        ("TOUCH.SUSTAIN.PLAY", "持续触摸中互动", "touch", ("touch_held",)),
        ("TOUCH.END.RELEASE", "触摸结束后恢复", "transition", ("touch_ended",)),
        ("TOUCH.REJECT.WITHDRAW", "躲避不适触摸", "boundary", ("rough_touch",)),
        ("TOUCH.REJECT.PROTEST", "抗议粗暴触摸", "boundary", ("rough_touch",)),
        ("BOUNDARY.DISCOMFORT.SIGNAL", "表达不适", "boundary", ("boundary_violation",)),
        ("BOUNDARY.WARNING.SOFT", "温和警告", "boundary", ("boundary_violation",)),
        ("BOUNDARY.WARNING.STRONG", "强烈警告", "boundary", ("threat",)),
        ("BOUNDARY.REJECT.ACTION", "明确拒绝", "boundary", ("boundary_violation",)),
        ("BOUNDARY.INTERRUPT.EMERGENCY", "紧急停止", "safety", ("safety_stop",)),
        ("BOUNDARY.INTERRUPT.COMMAND", "响应停止命令", "safety", ("command_stop",)),
        ("BOUNDARY.RECOVER.CAUTIOUS", "警戒后谨慎恢复", "boundary", ("threat_cleared",)),
        ("IDLE.OBSERVE.SCAN", "待机观察周围", "idle", ("no_active_event",)),
        ("IDLE.SELF_PLAY.SMALL", "轻微自娱", "idle", ("idle",)),
        ("IDLE.SELF_PLAY.ACTIVE", "活跃自娱", "idle", ("idle",)),
        ("IDLE.CURIOSITY.INVESTIGATE", "好奇探索", "idle", ("ambient_change",)),
        ("IDLE.BOREDOM.FIDGET", "无聊小动作", "idle", ("idle_long",)),
        ("IDLE.ATTENTION.SEEK", "吸引附近用户", "idle", ("idle_long",)),
        ("IDLE.REST.SETTLE", "逐渐安静", "idle", ("rest_ready",)),
        ("IDLE.REST.DOZE", "打瞌睡", "idle", ("rest_ready",)),
        ("IDLE.REST.SLEEP", "进入睡眠", "idle", ("idle_very_long",)),
        ("IDLE.WAKE.ORIENT", "醒来观察", "idle", ("wake_event",)),
        ("IDLE.WAKE.ENGAGE", "醒来恢复互动", "idle", ("wake_event",)),
        ("TRANSITION.INTERACTION.CLOSE", "自然结束本轮互动", "transition", ("interaction_closing",)),
        ("TRANSITION.INTERACTION.REOPEN", "重新开始互动", "transition", ("interaction_reopened",)),
        ("TRANSITION.EMOTION.SETTLE", "从强烈反应恢复", "transition", ("reaction_finished",)),
        ("TRANSITION.ATTENTION.RELEASE", "结束持续关注", "transition", ("attention_ended",)),
        ("TRANSITION.CONFUSION.RECOVER", "从疑惑中恢复", "transition", ("uncertainty_resolved",)),
        ("TRANSITION.FAILURE.RECOVER", "识别或执行失败后恢复", "transition", ("processing_failed",)),
    )
    if len(definitions) != 64:
        raise AssertionError(f"event action catalog must contain 64 actions, got {len(definitions)}")
    phase_by_pool = {
        "social": ("discovered", "greeting"),
        "speech_listen": ("listening",),
        "speech_response": ("responding",),
        "gesture": ("greeting", "responding"),
        "proximity": ("discovered", "greeting", "farewell"),
        "touch": ("touching",),
        "boundary": ("boundary",),
        "safety": ("boundary",),
        "idle": ("waiting", "resetting"),
        "transition": ("greeting", "responding", "farewell", "resetting"),
    }
    result = {}
    for code, name, pool, triggers in definitions:
        initiative = 0.9 if pool == "social" else (0.6 if pool in {"speech_response", "gesture"} else 0.25)
        energy = 0.8 if code in HIGH_INTENSITY_CODES else (0.25 if pool in {"idle", "transition"} else 0.5)
        interaction = 0.9 if pool in {"social", "speech_listen", "speech_response", "gesture", "touch"} else 0.25
        unease = 0.85 if code in BOUNDARY_CODES else (0.65 if code in SHY_CODES else 0.1)
        result[code] = ActionCard(
            code, name, pool,
            intensity=0.8 if code in HIGH_INTENSITY_CODES else 0.4,
            requires_touch=code in TOUCH_CODES,
            allowed_phases=(("touching",) + phase_by_pool[pool] if code == "TOUCH.END.RELEASE" else phase_by_pool[pool]),
            cooldown_seconds=120.0 if code in HIGH_INTENSITY_CODES | SHY_CODES else 30.0,
            trigger_events=triggers,
            style_features={
                "initiative": initiative, "energy": energy, "interaction": interaction,
                "shyness": 0.9 if code in SHY_CODES else 0.05,
                "vigilance": unease,
                "warmth": 0.8 if pool in {"social", "speech_listen", "speech_response", "touch"} else 0.35,
                "playfulness": 0.75 if code in HIGH_INTENSITY_CODES or pool == "gesture" else 0.25,
                "touch_affinity": 0.9 if pool == "touch" else 0.0,
                "boundary_strength": 0.9 if pool in {"boundary", "safety"} else 0.0,
            },
        )
    return result


@dataclass
class CharacterRuntimeState:
    activation: float = 0.2
    unease: float = 0.0
    engagement: float = 0.0
    trust: float = 0.5
    fatigue: float = 0.0
    boundary_activation: float = 0.0
    interaction_saturation: float = 0.0
    updated_at: float | None = None

    def update(self, facts: dict, now: float, profile: dict) -> None:
        elapsed = 0.0
        if self.updated_at is not None:
            elapsed = max(0.0, now - self.updated_at)
            recovery = profile["recovery"]
            self.unease *= math.pow(0.5, elapsed / max(0.1, recovery["unease_half_life_seconds"]))
            self.engagement *= math.pow(0.5, elapsed / max(0.1, recovery["engagement_half_life_seconds"]))
            self.boundary_activation *= math.pow(0.5, elapsed / max(0.1, recovery["boundary_hold_seconds"]))
            recovery_gain = min(1.0, elapsed * recovery["social_recovery_rate"] / 30.0)
            self.trust += (0.5 - self.trust) * recovery_gain
            self.fatigue = max(0.0, self.fatigue - elapsed * recovery["social_recovery_rate"] / 120.0)
        traits = profile["traits"]
        social = facts["face_present"] or facts["speech_detected"] or bool(facts["speech_text"])
        self.activation = min(1.0, max(0.0, self.activation + (0.12 if social else -0.04)))
        self.engagement = min(1.0, self.engagement + (0.14 * traits["sociability"] if social else 0.0))
        threat = 1.0 if facts["rough_touch"] or facts["abuse_level"] >= 2 else 0.0
        self.unease = min(1.0, self.unease + threat * (0.35 + 0.45 * traits["vigilance"]))
        self.boundary_activation = min(1.0, self.boundary_activation + threat * traits["boundary_strength"])
        self.trust = min(1.0, max(0.0, self.trust + (0.03 * traits["warmth"] if social else 0.0) - 0.25 * threat))
        saturation_limit = profile["budgets"]["interaction_saturation"]
        self.interaction_saturation = min(saturation_limit, max(
            0.0, self.interaction_saturation + (0.03 if social else -0.02)
        ))
        self.fatigue = min(1.0, self.fatigue + (0.012 * self.activation if social else 0.0))
        self.updated_at = now


class PersonalityScorer:
    TRAIT_TO_STYLE = {
        "initiative": "initiative", "expressiveness": "energy",
        "sociability": "interaction", "shyness": "shyness",
        "vigilance": "vigilance", "warmth": "warmth",
        "playfulness": "playfulness", "touch_affinity": "touch_affinity",
        "boundary_strength": "boundary_strength",
    }

    def __init__(self, profile: dict):
        self.profile = profile

    def score(self, card: ActionCard) -> tuple[float, dict[str, float]]:
        contributions = {}
        for trait, style in self.TRAIT_TO_STYLE.items():
            contributions[trait] = self.profile["traits"][trait] * card.style_features[style]
        base = sum(contributions.values()) / len(contributions)
        bias = 0.1 * float(self.profile.get("candidate_bias", {}).get(card.action_code, 0.0))
        novelty = self.profile["traits"]["novelty_preference"] * 0.05
        return min(1.0, max(0.0, base + bias + novelty)), contributions


@dataclass
class VisitorSession:
    session_id: str | None = None
    phase: str = "waiting"
    started_at: float | None = None
    last_present_at: float | None = None
    recent_actions: list[str] = field(default_factory=list)
    action_times: dict[str, float] = field(default_factory=dict)
    shy_count: int = 0
    high_intensity_count: int = 0
    abuse_count: int = 0
    touch_started_at: float | None = None
    idle_started_at: float | None = None

    def reset(self) -> None:
        self.session_id = None
        self.phase = "waiting"
        self.started_at = None
        self.last_present_at = None
        self.recent_actions.clear()
        self.action_times.clear()
        self.shy_count = self.high_intensity_count = self.abuse_count = 0
        self.touch_started_at = self.idle_started_at = None

    def update(self, facts: dict, now: float, thresholds: dict | None = None) -> None:
        thresholds = thresholds or {}
        farewell_after = float(thresholds.get("farewell_absence_seconds", 2.0))
        greeting_after = float(thresholds.get("greeting_delay_seconds", 0.0))
        touch_after = float(thresholds.get("touch_reaction_seconds", 0.0))
        present = bool(facts["face_present"])
        if present:
            if self.started_at is None:
                self.started_at = now
                self.session_id = str(facts.get("track_id") or f"visitor-{int(now * 1000)}")
                self.phase = "discovered"
            self.last_present_at = now
        elif self.last_present_at is not None and now - self.last_present_at >= farewell_after:
            if self.phase not in {"waiting", "farewell"}:
                self.phase = "farewell"
            elif self.phase == "farewell":
                self.reset()

        # A visitor staying in view is still an active interaction. Session
        # duration alone must not force `farewell`; that previously locked all
        # long-running Windows tests to the single farewell action after 120s.
        # Farewell is entered only through the absence transition above.
        if facts["touch_active"]:
            self.touch_started_at = self.touch_started_at or now
        else:
            self.touch_started_at = None
        active = present or facts["speech_detected"] or bool(facts["speech_text"]) or facts["touch_active"]
        self.idle_started_at = None if active else (self.idle_started_at or now)

        if facts["safety_stop"]:
            self.phase = "boundary"
        elif facts["rough_touch"]:
            self.phase = "boundary"
        elif (facts["touch_active"] and self.touch_started_at is not None
              and now - self.touch_started_at >= touch_after):
            self.phase = "boundary" if facts["rough_touch"] else "touching"
        elif facts["abuse_level"] >= 2:
            self.phase = "boundary"
        elif facts["speech_detected"]:
            self.phase = "listening"
        elif facts["speech_text"]:
            self.phase = "responding"
        elif (present and self.phase == "discovered" and self.started_at is not None
              and now - self.started_at >= greeting_after):
            self.phase = "greeting"
        elif (present and facts["asr_stage"] == "idle"
              and self.phase in {"listening", "responding"}):
            # A final ASR result is a bounded event, not permanent context.
            # Once C returns to idle, resume visually driven interaction.
            self.phase = "greeting"

    def record(self, code: str, now: float) -> None:
        self.recent_actions.append(code)
        self.recent_actions[:] = self.recent_actions[-8:]
        self.action_times[code] = now
        self.shy_count += int(code in SHY_CODES)
        self.high_intensity_count += int(code in HIGH_INTENSITY_CODES)


def normalize_perception(snapshot: dict) -> dict:
    lines = snapshot.get("lines", {})
    def data(line: str) -> dict:
        value = lines.get(line, {})
        return {} if value.get("stale") else (value.get("data") or {})
    vision, audio_payload, physical = data("B"), data("C"), data("D")
    audio = audio_payload.get("state") or {}
    touch = physical.get("touch_state") or {}
    safety = physical.get("safety_state") or {}
    physical_state = physical.get("physical_state") or {}
    identity = vision.get("identity") or {}
    force = float(touch.get("force", 0.0) or 0.0)
    return {
        "face_present": bool(vision.get("primary_user_detected") or vision.get("face_detected")),
        "eye_contact": bool(vision.get("eye_contact")),
        "track_id": identity.get("session_id") or vision.get("track_id"),
        "gesture": vision.get("hand_gesture") or vision.get("gesture") or "none",
        "distance": str(vision.get("distance") or "unknown"),
        "distance_trend": str(
            vision.get("distance_trend") or vision.get("approach_trend") or "unknown"
        ),
        "speech_detected": bool(audio.get("speech_detected")),
        "speech_text": str(audio.get("asr_text") or ""),
        "speech_final": bool(audio.get("asr_is_final", bool(audio.get("asr_text")))),
        "asr_stage": str(audio.get("asr_stage") or "idle"),
        "intent": str(audio.get("semantic_intent") or "unknown"),
        "intent_confidence": float(audio.get("semantic_intent_confidence", 0.0) or 0.0),
        "keyword": str(audio.get("keyword") or "none"),
        "touch_active": bool(touch.get("touch_detected")),
        "touch_area": str(touch.get("touch_area") or "none"),
        "rough_touch": bool(touch.get("rough") or force >= 0.8),
        "touch_force": force,
        "being_moved": bool(physical_state.get("being_moved")),
        "shake_detected": bool(physical_state.get("shake_detected")),
        "body_posture": str(physical_state.get("body_posture") or "unknown"),
        "physical_state": str(physical_state.get("physical_state") or "neutral"),
        "fall_detected": bool(physical_state.get("fall_detected")),
        "abuse_level": int(audio.get("abuse_level", 0) or 0),
        "safety_stop": bool(safety.get("emergency_stop") or safety.get("fall_detected")
                            or physical_state.get("fall_detected")),
        "source_sequence": snapshot.get("sequence"),
    }


class CandidateBuilder:
    def __init__(self, cards: dict[str, ActionCard], *, max_shy_actions: int = 1,
                 max_high_intensity_actions: int = 2,
                 candidate_bias: dict[str, float] | None = None,
                 max_initiative_actions: int = 3,
                 high_intensity_cooldown_seconds: float = 20.0,
                 shy_cooldown_seconds: float = 60.0,
                 traits: dict[str, float] | None = None):
        self.cards = cards
        self.max_shy_actions = max(0, int(max_shy_actions))
        self.max_high_intensity_actions = max(0, int(max_high_intensity_actions))
        self.candidate_bias = dict(candidate_bias or {})
        self.max_initiative_actions = max(1, int(max_initiative_actions))
        self.high_intensity_cooldown_seconds = max(0.0, float(high_intensity_cooldown_seconds))
        self.shy_cooldown_seconds = max(0.0, float(shy_cooldown_seconds))
        self.traits = dict(traits or {})
        self.thresholds: dict[str, float] = {}

    def build(self, session: VisitorSession, facts: dict, now: float) -> list[str]:
        if facts["safety_stop"]:
            return ["BOUNDARY.INTERRUPT.EMERGENCY"]
        if facts["intent"] == "command_stop":
            return ["BOUNDARY.INTERRUPT.COMMAND"]
        candidates = []
        boundary_evidence = max(
            1.0 if facts["rough_touch"] or facts["safety_stop"] else 0.0,
            min(1.0, facts["abuse_level"] / 2.0),
        )
        for code, card in self.cards.items():
            bias = float(self.candidate_bias.get(code, 0.0))
            # A strongly negative character bias disables a non-safety action
            # before the LLM sees it. Softer biases affect cooldown and order.
            if bias <= -1.0:
                continue
            if not card.playable or session.phase not in card.allowed_phases:
                continue
            if card.requires_touch and not facts["touch_active"]:
                continue
            if code == "TOUCH.END.RELEASE" and "touch_ended" not in facts.get("events", ()):
                continue
            events = set(facts.get("events", ()))
            if card.pool == "transition" and not events.intersection(card.trigger_events):
                continue
            if code in BOUNDARY_CODES and not (
                boundary_evidence >= float(self.thresholds.get("boundary_evidence", 0.7))
            ):
                continue
            if card.pool == "idle" and code.startswith("IDLE.REST."):
                idle_at = session.idle_started_at
                if idle_at is None or now - idle_at < float(
                    self.thresholds.get("idle_action_seconds", 10.0)
                ):
                    continue
            if card.pool == "idle" and facts["face_present"]:
                continue
            if card.pool == "gesture" and facts["gesture"] in {"none", "unknown", ""}:
                continue
            if card.pool == "proximity":
                trend = facts.get("distance_trend", "unknown")
                distance = facts.get("distance", "unknown")
                if ".APPROACH." in code and trend != "approaching":
                    continue
                if ".RETREAT." in code and trend != "retreating":
                    continue
                if code == "PROXIMITY.NEAR.ENGAGE" and distance != "near":
                    continue
                if code == "PROXIMITY.DEPARTURE.FAREWELL" and not (
                    session.phase == "farewell" or "user_departed" in events
                ):
                    continue
                if code == "PROXIMITY.SPACE.REQUEST" and not (
                    distance == "near" and boundary_evidence > 0.0
                ):
                    continue
            if session.recent_actions and session.recent_actions[-1] == code:
                continue
            if code in SHY_CODES and (
                float(self.traits.get("shyness", 0.5)) < 0.15
                or session.shy_count >= self.max_shy_actions
            ):
                continue
            if (
                code in HIGH_INTENSITY_CODES
                and (
                    float(self.traits.get("expressiveness", 0.5)) < 0.25
                    or session.high_intensity_count >= self.max_high_intensity_actions
                )
            ):
                continue
            last = session.action_times.get(code)
            cooldown_scale = min(2.0, max(0.5, 1.0 - 0.35 * bias))
            cooldown = card.cooldown_seconds
            if code in HIGH_INTENSITY_CODES:
                cooldown = self.high_intensity_cooldown_seconds
            if code in SHY_CODES:
                cooldown = max(cooldown, self.shy_cooldown_seconds)
            if last is not None and now - last < cooldown * cooldown_scale:
                continue
            candidates.append(code)
        candidates.sort(key=lambda code: self.candidate_bias.get(code, 0.0), reverse=True)
        if session.phase == "greeting":
            initiative = [code for code in candidates if self.cards[code].pool == "social"]
            trait_limit = max(1, round(float(self.traits.get("initiative", 0.5)) * 3))
            keep = set(initiative[:min(self.max_initiative_actions, trait_limit)])
            candidates = [
                code for code in candidates
                if self.cards[code].pool != "social" or code in keep
            ]
        return candidates or [IDLE]


class OpenAICompatibleSelector:
    def __init__(self, endpoint: str, model: str, timeout: float = 2.5):
        self.endpoint, self.model, self.timeout = endpoint.rstrip("/"), model, timeout

    def __call__(self, payload: dict) -> dict:
        image_jpeg = payload.get("_image_jpeg")
        facts = payload.get("perception") or {}
        semantic_fact_names = (
            "face_present", "eye_contact", "gesture", "distance", "distance_trend",
            "speech_detected", "speech_text", "speech_final", "asr_stage",
            "intent", "intent_confidence", "keyword",
            "touch_active", "touch_area", "rough_touch", "touch_force",
            "being_moved", "shake_detected", "body_posture",
            "physical_state", "fall_detected", "abuse_level", "safety_stop", "events",
        )
        # Persona/style vectors and tracking metadata stay in local fusion.
        # Sending them to the semantic model increases prefill latency and
        # violates the v0.3 separation between persona and the model prompt.
        public_payload = {
            "phase": payload.get("phase"),
            "perception": {
                name: facts[name] for name in semantic_fact_names if name in facts
            },
            "actions": [
                [
                    card.get("action_code"),
                    card.get("display_name"),
                    card.get("pool"),
                    card.get("intensity"),
                    card.get("trigger_events") or [],
                ]
                for card in payload.get("allowed_action_cards", [])
            ],
        }
        prompt = json.dumps(public_payload, ensure_ascii=False, separators=(",", ":"))
        system_prompt = (
            "你只评估当前场景中合法动作的语义适合度，不扮演角色。"
            "只输出单行紧凑JSON，格式必须为{\"r\":[[动作序号,整数分]],\"w\":\"场景依据\"}。"
            "动作序号是actions中的0起始位置；入选动作整数分必须为5到9。"
            "r按分数降序且必须恰好6项（候选不足6项除外）；w最多6个汉字。"
            "actions每项依次是事件动作码、行为目的、动作域、强度、相关触发事件。"
            "根据刚发生的事件和当前状态选择真正回应事件的动作，不要只按情绪或强度选择。"
            "w只能描述画面、语音或触觉依据，禁止写覆盖、人格、格式或动作码。"
            "不得输出空白解释、字段全名或actions外动作。"
        )
        user_content = prompt
        if image_jpeg:
            encoded = base64.b64encode(image_jpeg).decode("ascii")
            user_content = [
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{encoded}",
                }},
                {"type": "text", "text": prompt},
            ]
        body = json.dumps({
            "model": self.model,
            "temperature": 0.3,
            # The compact wire schema keeps decode latency bounded. It is
            # normalized back to ranked_actions/reason before leaving here.
            "max_tokens": 72,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            f"{self.endpoint}/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        request_started = time.monotonic()
        with request.urlopen(req, timeout=self.timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
        latency_ms = round((time.monotonic() - request_started) * 1000.0, 2)
        choice = value["choices"][0]
        message = choice["message"]
        content = str(message.get("content") or "").strip()
        if not content:
            raise ValueError("model returned no final content")
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        finish_reason = str(choice.get("finish_reason") or "unknown")
        result = self._parse_result(
            content, finish_reason,
            [str(card[0]) for card in public_payload["actions"]],
        )
        result["latency_ms"] = latency_ms
        result["image_attached"] = bool(image_jpeg)
        result["finish_reason"] = finish_reason
        usage = value.get("usage") or {}
        result["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
        result["completion_tokens"] = int(usage.get("completion_tokens") or 0)
        result["total_tokens"] = int(usage.get("total_tokens") or 0)
        return result

    @staticmethod
    def _parse_result(content: str, finish_reason: str = "unknown",
                      action_codes: list[str] | None = None) -> dict:
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # If only the human-readable reason was cut off, a completed
            # ranked_actions array is still sufficient for safe local fusion.
            match = re.search(r'"ranked_actions"\s*:\s*(\[[\s\S]*?\])', content)
            if match is None:
                raise
            ranked = json.loads(match.group(1))
            if not isinstance(ranked, list) or not ranked:
                raise
            result = {
                "ranked_actions": ranked,
                "reason": "4B理由被截断，已保留完整语义排序",
                "output_recovered": True,
                "original_finish_reason": finish_reason,
            }
        if not isinstance(result, dict):
            raise ValueError("model result must be a JSON object")
        compact_ranked = result.get("r")
        if isinstance(compact_ranked, list):
            ranked = []
            for item in compact_ranked[:6]:
                if not isinstance(item, list) or len(item) < 2:
                    continue
                raw_code = item[0]
                if isinstance(raw_code, int) and action_codes is not None:
                    if raw_code < 0 or raw_code >= len(action_codes):
                        continue
                    raw_code = action_codes[raw_code]
                raw_score = float(item[1])
                if raw_score > 1.0:
                    raw_score /= 10.0
                ranked.append({
                    "action_code": str(raw_code),
                    "semantic_fit": raw_score,
                })
            if not ranked:
                raise ValueError("model returned no valid compact rankings")
            result = {
                "ranked_actions": ranked,
                "reason": str(result.get("w") or "语义排序"),
                "compact_output": True,
            }
        return result


class ExperienceEngine:
    """Shared decision core used by formal and web-test entry points."""

    def __init__(self, selector: Callable[[dict], dict] | None = None,
                 character_profile: dict | None = None):
        if character_profile is None:
            character_profile = load_character_profile(
                Path(__file__).resolve().parents[2] / "characters", "eous"
            )
        self.character = character_profile
        self.cards = default_action_cards()
        self.session = VisitorSession()
        self.runtime_state = CharacterRuntimeState()
        self.personality = PersonalityScorer(character_profile)
        selection = character_profile.get("selection", {})
        self.candidates = CandidateBuilder(
            self.cards,
            max_shy_actions=int(character_profile["budgets"]["shy_actions"]),
            max_high_intensity_actions=int(
                character_profile["budgets"]["high_intensity_actions"]
            ),
            candidate_bias=character_profile.get("candidate_bias", {}),
            max_initiative_actions=character_profile["budgets"]["initiative_actions"],
            high_intensity_cooldown_seconds=character_profile["history"][
                "high_intensity_cooldown_seconds"
            ],
            shy_cooldown_seconds=character_profile["history"]["shy_cooldown_seconds"],
            traits=character_profile["traits"],
        )
        self.candidates.thresholds = dict(character_profile["thresholds"])
        self.selector = selector
        self._last_model_at = float("-inf")
        self._last_model_signature: tuple | None = None
        self._last_model_result: dict | None = None
        self._previous_facts: dict | None = None

    def update(self, snapshot: dict, now: float | None = None, *, commit: bool = False,
               allow_model_inference: bool = True,
               force_model_inference: bool = False,
               image_jpeg: bytes | None = None,
               external_model_result: dict | None = None,
               external_model_error: str | None = None,
               advance_state: bool = True) -> dict:
        now = time.monotonic() if now is None else float(now)
        facts = normalize_perception(snapshot)
        previous_facts = self._previous_facts
        if (
            not advance_state
            and previous_facts is not None
            and facts["source_sequence"] == previous_facts.get("source_sequence")
        ):
            facts["events"] = list(previous_facts.get("events", ()))
        else:
            facts["events"] = sorted(self._derive_events(facts, previous_facts))
        if advance_state:
            self.session.update(facts, now, self.character["thresholds"])
            self.runtime_state.update(facts, now, self.character)
            self._previous_facts = dict(facts)
        allowed = self.candidates.build(self.session, facts, now)
        fallback = self._fallback(facts, allowed)
        payload = {
            "phase": self.session.phase,
            "visitor_seconds": round(now - self.session.started_at, 3) if self.session.started_at else 0.0,
            "perception": facts,
            "recent_actions": list(self.session.recent_actions),
            "allowed_actions": allowed,
            "allowed_action_cards": [
                {
                    "action_code": code,
                    "display_name": self.cards[code].display_name,
                    "pool": self.cards[code].pool,
                    "intensity": self.cards[code].intensity,
                    "style_features": self.cards[code].style_features,
                    "trigger_events": list(self.cards[code].trigger_events),
                }
                for code in allowed
                if code in self.cards
            ],
        }
        if image_jpeg:
            # Private transport-only field. The selector removes it from the
            # structured JSON and attaches exactly one image to the user turn.
            payload["_image_jpeg"] = image_jpeg
        selected, model_error = fallback, None
        model_result = None
        signature = (
            self.session.phase, facts["speech_text"], facts["speech_final"],
            facts["intent"], facts["touch_active"], facts["rough_touch"],
            facts["abuse_level"], tuple(facts["events"]), tuple(allowed),
        )
        should_infer = signature != self._last_model_signature or now - self._last_model_at >= 0.3
        if external_model_result is not None:
            model_result = external_model_result
            selected = self._fuse(model_result, allowed, facts)[0]
        elif external_model_error is not None:
            model_error = external_model_error
            selected = fallback
        elif (allow_model_inference and self.selector is not None
                and not any(code in SAFETY_CODES for code in allowed)
                and (should_infer or force_model_inference)):
            try:
                model_result = self.selector(payload)
                self._last_model_at = now
                self._last_model_signature = signature
                self._last_model_result = model_result
                selected = self._fuse(model_result, allowed, facts)[0]
            except Exception as error:
                model_error = f"{type(error).__name__}: {error}"
                selected = fallback
        elif self._last_model_result is not None:
            cached_action = self._fuse(self._last_model_result, allowed, facts)[0]
            # Never carry an older model choice into a newly changed candidate
            # set. Doing so is safe after fallback, but produces a misleading
            # action_not_allowed in the client and obscures the actual cause.
            if cached_action in allowed:
                model_result = self._last_model_result
                selected = cached_action
        scores = self._fuse(model_result or {}, allowed, facts)[1]
        semantic_available = bool(self._semantic_scores(model_result or {}, allowed))
        model_proposed = bool(model_result and (
            model_result.get("action_code") or model_result.get("ranked_actions")
        ))
        accepted = selected in allowed
        rejection = (
            "action_not_allowed"
            if model_proposed and not semantic_available
            else (None if accepted else "action_not_allowed")
        )
        if not accepted:
            selected = fallback
        selected_scores = scores.get(selected) or {}
        if semantic_available and model_error is None and rejection is None:
            decision_reason = (
                f"本地融合：语义{selected_scores.get('semantic_fit', 0.0):.2f}，"
                f"人格{selected_scores.get('personality_fit', 0.0):.2f}，"
                f"动态{selected_scores.get('dynamic_state_fit', 0.0):.2f}，"
                f"上下文{selected_scores.get('context_fit', 0.0):.2f}，"
                f"综合{selected_scores.get('final_score', 0.0):.2f}"
            )
        else:
            decision_reason = (
                f"规则回退：{model_error or rejection or '无可用语义评分'}"
            )
        if commit and (not self.session.recent_actions or self.session.recent_actions[-1] != selected):
            self.session.record(selected, now)
        return {
            "schema_version": 1,
            "character": public_character(self.character),
            "character_runtime_state": asdict(self.runtime_state),
            "character_rhythm": dict(self.character["rhythm"]),
            "fusion_weights": dict(self.character["fusion"]),
            "source_perception_sequence": facts["source_sequence"],
            "session": asdict(self.session),
            "facts": facts,
            "allowed_actions": allowed,
            "selected_action": selected,
            "selected_action_name": (
                self.cards[selected].display_name if selected in self.cards else selected
            ),
            "fallback_action": fallback,
            "fallback_action_name": (
                self.cards[fallback].display_name if fallback in self.cards else fallback
            ),
            "selection_source": "model" if semantic_available and model_error is None
                                and rejection is None else "fallback",
            "selection_method": "local_personality_fusion" if semantic_available
                                else "character_fallback",
            "decision_reason": decision_reason,
            "model_result": model_result,
            "decision_scores": scores,
            "model_error": model_error,
            "model_image_attached": bool(
                model_result and model_result.get("image_attached")
            ),
            "model_latency_ms": (
                model_result.get("latency_ms") if model_result else None
            ),
            "rejection_reason": rejection,
            "committed": commit,
            "monotonic_at": now,
        }

    @staticmethod
    def _derive_events(facts: dict, previous: dict | None) -> set[str]:
        """Turn sensor/ASR state into coarse decision events.

        These labels are evidence for candidate gating and the 4B prompt. They
        deliberately describe interaction changes, not personality or motion.
        """
        events: set[str] = set()
        was = previous or {}
        if facts["face_present"]:
            events.add("user_present")
            events.add("user_appeared" if not was.get("face_present") else "interaction_open")
        elif was.get("face_present"):
            events.update(("user_departed", "interaction_closing"))
        if facts["eye_contact"]:
            events.add("eye_contact")
        gesture = facts["gesture"]
        if gesture not in {"none", "unknown", ""}:
            events.add("gesture_detected")
        trend = facts["distance_trend"]
        if trend == "approaching":
            events.add("user_approaching")
        elif trend == "retreating":
            events.add("user_retreating")
        if facts["distance"] == "near":
            events.add("user_near")
        if facts["touch_active"]:
            events.add("touch_held" if was.get("touch_active") else "touch_started")
            events.add("rough_touch" if facts["rough_touch"] else "gentle_touch")
        elif was.get("touch_active"):
            events.add("touch_ended")
        if facts["rough_touch"] or facts["abuse_level"] >= 2:
            events.add("boundary_violation")
        if facts["safety_stop"]:
            events.add("safety_stop")
        if facts["intent"] == "command_stop":
            events.add("command_stop")
        if facts["speech_detected"]:
            events.add("speech_streaming" if was.get("speech_detected") else "speech_started")
        if facts["speech_text"]:
            events.add("speech_finished" if facts["speech_final"] else "speech_streaming")
        if not events:
            events.add("no_active_event")
        return events

    def _semantic_scores(self, result: dict, allowed: list[str]) -> dict[str, float]:
        scores = {}
        legal_ranked = {}
        threshold = self.character["thresholds"]["response_confidence"]
        sole_allowed = allowed[0] if len(allowed) == 1 else None
        for item in result.get("ranked_actions", []) if isinstance(result, dict) else []:
            code = str(item.get("action_code", ""))
            if code in allowed:
                value = min(1.0, max(0.0, float(item.get("semantic_fit", 0.0))))
                legal_ranked[code] = max(value, legal_ranked.get(code, 0.0))
                # Shared ranking is relative to the union of all three roles.
                # A role-specific threshold must not reject the role's only
                # legal action when 4B explicitly included it in that ranking.
                if value >= threshold or code == sole_allowed:
                    scores[code] = value
        if not scores and result.get("shared_union_ranking") and legal_ranked:
            code = max(legal_ranked, key=legal_ranked.get)
            scores[code] = legal_ranked[code]
        legacy = str(result.get("action_code", "")) if isinstance(result, dict) else ""
        if legacy in allowed and legacy not in scores:
            value = min(1.0, max(0.0, float(result.get("confidence", 1.0))))
            if value >= threshold:
                scores[legacy] = value
        return scores

    def _fuse(self, result: dict, allowed: list[str], facts: dict) -> tuple[str, dict[str, dict]]:
        if any(code in SAFETY_CODES for code in allowed):
            return allowed[0], {}
        semantic = self._semantic_scores(result, allowed)
        weights = self.character["fusion"]
        rows = {}
        for code in allowed:
            card = self.cards.get(code)
            if card is None:
                continue
            personality, contributions = self.personality.score(card)
            context = 0.5
            if card.pool == "touch":
                context = 1.0 if facts["touch_active"] else 0.0
            elif card.pool in {"boundary", "safety"}:
                context = 1.0 if (
                    facts["rough_touch"] or facts["abuse_level"] >= 2
                    or facts["safety_stop"] or facts["intent"] == "command_stop"
                ) else 0.0
            elif card.pool == "speech_listen":
                context = 1.0 if facts["speech_detected"] else 0.0
            elif card.pool == "speech_response":
                context = 0.95 if facts["speech_text"] else 0.2
            elif card.pool == "gesture":
                context = 1.0 if facts["gesture"] not in {"none", "unknown", ""} else 0.0
            elif card.pool == "proximity":
                context = 0.9 if (
                    facts["distance"] != "unknown"
                    or facts["distance_trend"] != "unknown"
                    or self.session.phase == "farewell"
                ) else 0.3
            elif card.pool == "social":
                context = 0.85 if facts["face_present"] else 0.2
            elif card.pool == "idle":
                context = 0.9 if not facts["face_present"] else 0.1
            window = int(self.character["history"]["repeat_window"])
            history = (self.session.recent_actions[-window:].count(code) / max(1, window)
                       * self.character["history"]["repeat_penalty"])
            transition = 0.0
            if self.session.recent_actions:
                previous = self.cards.get(self.session.recent_actions[-1])
                transition = (0.0 if previous and previous.pool == card.pool else
                              self.character["rhythm"]["transition_patience"])
            sem = semantic.get(code, 0.0)
            state = self.runtime_state
            dynamic = (
                state.activation * card.style_features["energy"]
                + state.engagement * card.style_features["interaction"]
                + state.trust * card.style_features["warmth"]
                + max(state.unease, state.boundary_activation)
                  * max(card.style_features["vigilance"], card.style_features["boundary_strength"])
                + (1.0 - state.interaction_saturation) * card.style_features["initiative"]
                + (1.0 - state.fatigue) * (1.0 - card.style_features["energy"])
            ) / 6.0
            final = (
                weights["semantic_weight"] * sem
                + weights["personality_weight"] * personality
                + weights["context_weight"] * context
                + weights["dynamic_state_weight"] * dynamic
                - weights["history_weight"] * history
                - weights["transition_weight"] * transition
            )
            rows[code] = {
                "semantic_fit": round(sem, 4), "personality_fit": round(personality, 4),
                "context_fit": round(context, 4), "history_penalty": round(history, 4),
                "transition_penalty": round(transition, 4), "final_score": round(final, 4),
                "dynamic_state_fit": round(dynamic, 4),
                "personality_contributions": {k: round(v, 4) for k, v in contributions.items()},
            }
        if not semantic:
            fallback = self._fallback(facts, allowed)
            return fallback, rows
        return max(rows, key=lambda code: (rows[code]["final_score"], -allowed.index(code))), rows

    def _fallback(self, facts: dict, allowed: list[str]) -> str:
        if facts["safety_stop"] and "BOUNDARY.INTERRUPT.EMERGENCY" in allowed:
            return "BOUNDARY.INTERRUPT.EMERGENCY"
        if facts["intent"] == "command_stop" and "BOUNDARY.INTERRUPT.COMMAND" in allowed:
            return "BOUNDARY.INTERRUPT.COMMAND"
        fallback = self.character.get("fallback", {})
        preferences = []
        if facts["rough_touch"]:
            preferences += fallback.get("rough_touch", [])
        elif facts["touch_active"]:
            preferences += fallback.get("touch", [])
        elif facts["speech_detected"]:
            preferences += fallback.get("speech_detected", [])
        elif facts["speech_text"]:
            preferences += fallback.get("speech_text", [])
        elif facts["face_present"]:
            preferences += fallback.get("face_present", [])
        preferences += fallback.get("idle", [])
        preferences += [IDLE]
        return next((code for code in preferences if code in allowed), allowed[0])
