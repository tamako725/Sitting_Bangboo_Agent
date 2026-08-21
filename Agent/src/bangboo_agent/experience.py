from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import time
from typing import Callable
from urllib import request


IDLE = "M4U0I0E1"
SAFETY_CODES = frozenset({"COMMAND_STOP", "SAFETY_OVERRIDE"})
TOUCH_CODES = frozenset({
    "M3U0I0E0", "M3U0I0E1", "M3U0I1E0", "M3U0I1E1",
    "M3U1I0E0", "M3U1I0E1", "M3U1I1E0", "M3U1I1E1",
})
BOUNDARY_CODES = frozenset({
    "M1U1I0E0", "M1U1I0E1", "M2U1I0E0", "M2U1I0E1",
    "M3U1I0E0", "M3U1I0E1", "M3U1I1E1", "M4U1I0E1",
})
HIGH_INTENSITY_CODES = frozenset({"M2U0I1E1", "M2U1I1E1", "M3U0I1E1", "M3U1I1E1"})
SHY_CODES = frozenset({"M1U1I1E0", "M2U1I1E1", "M3U1I1E0", "M4U1I1E0"})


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


def default_action_cards() -> dict[str, ActionCard]:
    definitions = {
        "M1U0I0E0": ("低能主动环境确认", "ambient"),
        "M4U0I0E1": ("待机", "ambient"),
        "M4U0I1E1": ("安静陪伴", "ambient"),
        "M1U0I0E1": ("主动发现感", "greeting"),
        "M1U0I1E0": ("温和找人", "greeting"),
        "M1U0I1E1": ("主动邀请关注", "greeting"),
        "M1U1I1E1": ("害羞主动发起", "greeting"),
        "M2U0I0E0": ("低强度接收", "response"),
        "M2U0I0E1": ("短促确认", "response"),
        "M2U0I1E0": ("温柔回应", "response"),
        "M2U0I1E1": ("积极回应", "response"),
        "M2U1I1E0": ("谨慎但想回应", "response"),
        "M1U1I1E0": ("害羞偷看", "shy"),
        "M2U1I1E1": ("慌张害羞", "shy"),
        "M3U1I1E0": ("害羞接受", "touch"),
        "M4U1I1E0": ("装睡偷看", "ambient"),
        "M3U0I0E0": ("接受触碰", "touch"),
        "M3U0I0E1": ("被碰确认", "touch"),
        "M3U0I1E0": ("抚摸融化", "touch"),
        "M3U0I1E1": ("享受互动", "touch"),
        "M1U1I0E0": ("谨慎环境确认", "boundary"),
        "M1U1I0E1": ("紧张确认来源", "boundary"),
        "M2U1I0E0": ("谨慎语言确认", "boundary"),
        "M2U1I0E1": ("辱骂边界回应", "boundary"),
        "M3U1I0E0": ("不舒服收缩", "boundary"),
        "M3U1I0E1": ("短促回避", "boundary"),
        "M3U1I1E1": ("慌张被摸", "boundary"),
        "M4U1I0E1": ("不安待机", "boundary"),
        "M4U0I0E0": ("睡觉", "rest"),
        "M4U0I1E0": ("半梦半醒", "rest"),
        "M4U1I0E0": ("厌倦休息", "rest"),
        "M4U1I1E1": ("犹豫陪伴", "farewell"),
    }
    phase_by_pool = {
        "ambient": ("waiting", "greeting", "responding"),
        "greeting": ("discovered", "greeting"),
        "response": ("listening", "responding"),
        "shy": ("greeting", "responding"),
        "touch": ("touching",),
        "boundary": ("boundary",),
        "rest": ("waiting", "resetting"),
        "farewell": ("farewell",),
    }
    result = {}
    for code, (name, pool) in definitions.items():
        result[code] = ActionCard(
            code, name, pool,
            intensity=0.8 if code in HIGH_INTENSITY_CODES else 0.4,
            requires_touch=code in TOUCH_CODES,
            allowed_phases=phase_by_pool[pool],
            cooldown_seconds=120.0 if code in HIGH_INTENSITY_CODES | SHY_CODES else 30.0,
            playable=code != "M1U1I1E1",
        )
    return result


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

    def reset(self) -> None:
        self.session_id = None
        self.phase = "waiting"
        self.started_at = None
        self.last_present_at = None
        self.recent_actions.clear()
        self.action_times.clear()
        self.shy_count = self.high_intensity_count = self.abuse_count = 0

    def update(self, facts: dict, now: float) -> None:
        present = bool(facts["face_present"])
        if present:
            if self.started_at is None:
                self.started_at = now
                self.session_id = str(facts.get("track_id") or f"visitor-{int(now * 1000)}")
                self.phase = "discovered"
            self.last_present_at = now
        elif self.last_present_at is not None and now - self.last_present_at >= 2.0:
            if self.phase not in {"waiting", "farewell"}:
                self.phase = "farewell"
            elif self.phase == "farewell":
                self.reset()

        if self.started_at is not None and now - self.started_at >= 120.0:
            self.phase = "farewell"
        if facts["safety_stop"]:
            self.phase = "boundary"
        elif facts["touch_active"]:
            self.phase = "boundary" if facts["rough_touch"] else "touching"
        elif facts["abuse_level"] >= 2:
            self.phase = "boundary"
        elif facts["speech_detected"]:
            self.phase = "listening"
        elif facts["speech_text"]:
            self.phase = "responding"
        elif present and self.phase == "discovered":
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
    identity = vision.get("identity") or {}
    force = float(touch.get("force", 0.0) or 0.0)
    return {
        "face_present": bool(vision.get("primary_user_detected") or vision.get("face_detected")),
        "eye_contact": bool(vision.get("eye_contact")),
        "track_id": identity.get("session_id") or vision.get("track_id"),
        "gesture": vision.get("hand_gesture") or vision.get("gesture") or "none",
        "speech_detected": bool(audio.get("speech_detected")),
        "speech_text": str(audio.get("asr_text") or ""),
        "speech_final": bool(audio.get("asr_is_final", bool(audio.get("asr_text")))),
        "intent": str(audio.get("semantic_intent") or "unknown"),
        "intent_confidence": float(audio.get("semantic_intent_confidence", 0.0) or 0.0),
        "keyword": str(audio.get("keyword") or "none"),
        "touch_active": bool(touch.get("touch_detected")),
        "touch_area": str(touch.get("touch_area") or "none"),
        "rough_touch": bool(touch.get("rough") or force >= 0.8),
        "abuse_level": int(audio.get("abuse_level", 0) or 0),
        "safety_stop": bool(safety.get("emergency_stop") or safety.get("fall_detected")),
        "source_sequence": snapshot.get("sequence"),
    }


class CandidateBuilder:
    def __init__(self, cards: dict[str, ActionCard]):
        self.cards = cards

    def build(self, session: VisitorSession, facts: dict, now: float) -> list[str]:
        if facts["safety_stop"]:
            return ["SAFETY_OVERRIDE"]
        if facts["intent"] == "command_stop":
            return ["COMMAND_STOP"]
        candidates = []
        for code, card in self.cards.items():
            if not card.playable or session.phase not in card.allowed_phases:
                continue
            if card.requires_touch and not facts["touch_active"]:
                continue
            if code in BOUNDARY_CODES and not (
                facts["abuse_level"] >= 2 or facts["rough_touch"] or facts["safety_stop"]
            ):
                continue
            if code in {"M4U0I0E0", "M4U1I0E0"} and facts["face_present"]:
                continue
            if session.recent_actions and session.recent_actions[-1] == code:
                continue
            if code in SHY_CODES and session.shy_count >= 1:
                continue
            if code in HIGH_INTENSITY_CODES and session.high_intensity_count >= 2:
                continue
            last = session.action_times.get(code)
            if last is not None and now - last < card.cooldown_seconds:
                continue
            candidates.append(code)
        return candidates or [IDLE]


class OpenAICompatibleSelector:
    def __init__(self, endpoint: str, model: str, timeout: float = 2.5):
        self.endpoint, self.model, self.timeout = endpoint.rstrip("/"), model, timeout

    def __call__(self, payload: dict) -> dict:
        prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        body = json.dumps({
            "model": self.model,
            "temperature": 0.3,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "只从allowed_actions选择一个动作，输出JSON对象，字段为action_code、confidence、reason、desired_effect。"},
                {"role": "user", "content": prompt},
            ],
        }, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            f"{self.endpoint}/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with request.urlopen(req, timeout=self.timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
        message = value["choices"][0]["message"]
        content = str(message.get("content") or "").strip()
        if not content:
            raise ValueError("model returned no final content")
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(content)


class ExperienceEngine:
    """Shared decision core used by formal and web-test entry points."""

    def __init__(self, selector: Callable[[dict], dict] | None = None):
        self.cards = default_action_cards()
        self.session = VisitorSession()
        self.candidates = CandidateBuilder(self.cards)
        self.selector = selector
        self._last_model_at = float("-inf")
        self._last_model_signature: tuple | None = None
        self._last_model_result: dict | None = None

    def update(self, snapshot: dict, now: float | None = None, *, commit: bool = False) -> dict:
        now = time.monotonic() if now is None else float(now)
        facts = normalize_perception(snapshot)
        self.session.update(facts, now)
        allowed = self.candidates.build(self.session, facts, now)
        fallback = self._fallback(facts, allowed)
        payload = {
            "phase": self.session.phase,
            "visitor_seconds": round(now - self.session.started_at, 3) if self.session.started_at else 0.0,
            "perception": facts,
            "recent_actions": list(self.session.recent_actions),
            "allowed_actions": allowed,
        }
        selected, model_error = fallback, None
        model_result = None
        signature = (
            self.session.phase, facts["speech_text"], facts["speech_final"],
            facts["intent"], facts["touch_active"], facts["rough_touch"],
            facts["abuse_level"], tuple(allowed),
        )
        should_infer = signature != self._last_model_signature or now - self._last_model_at >= 0.3
        if self.selector is not None and not any(code in SAFETY_CODES for code in allowed) and should_infer:
            try:
                model_result = self.selector(payload)
                self._last_model_at = now
                self._last_model_signature = signature
                self._last_model_result = model_result
                selected = str(model_result.get("action_code", ""))
            except Exception as error:
                model_error = f"{type(error).__name__}: {error}"
                selected = fallback
        elif self._last_model_result is not None:
            model_result = self._last_model_result
            selected = str(model_result.get("action_code", ""))
        accepted = selected in allowed
        rejection = None if accepted else "action_not_allowed"
        if not accepted:
            selected = fallback
        if commit and (not self.session.recent_actions or self.session.recent_actions[-1] != selected):
            self.session.record(selected, now)
        return {
            "schema_version": 1,
            "source_perception_sequence": facts["source_sequence"],
            "session": asdict(self.session),
            "facts": facts,
            "allowed_actions": allowed,
            "selected_action": selected,
            "fallback_action": fallback,
            "model_result": model_result,
            "model_error": model_error,
            "rejection_reason": rejection,
            "committed": commit,
            "monotonic_at": now,
        }

    @staticmethod
    def _fallback(facts: dict, allowed: list[str]) -> str:
        if facts["safety_stop"] and "SAFETY_OVERRIDE" in allowed:
            return "SAFETY_OVERRIDE"
        if facts["intent"] == "command_stop" and "COMMAND_STOP" in allowed:
            return "COMMAND_STOP"
        preferences = []
        if facts["rough_touch"]:
            preferences += ["M3U1I0E1", "M3U1I0E0"]
        elif facts["touch_active"]:
            preferences += ["M3U0I0E1", "M3U0I0E0"]
        elif facts["speech_detected"]:
            preferences += ["M2U0I0E0"]
        elif facts["speech_text"]:
            preferences += ["M2U0I1E0", "M2U0I0E1"]
        elif facts["face_present"]:
            preferences += ["M1U0I0E1", "M1U0I1E0"]
        preferences += [IDLE]
        return next((code for code in preferences if code in allowed), allowed[0])
