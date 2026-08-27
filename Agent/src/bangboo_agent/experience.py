from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Callable
from urllib import request

from .character import load_character_profile, public_character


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

        # A visitor staying in view is still an active interaction. Session
        # duration alone must not force `farewell`; that previously locked all
        # long-running Windows tests to the single farewell action after 120s.
        # Farewell is entered only through the absence transition above.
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
                 candidate_bias: dict[str, float] | None = None):
        self.cards = cards
        self.max_shy_actions = max(0, int(max_shy_actions))
        self.max_high_intensity_actions = max(0, int(max_high_intensity_actions))
        self.candidate_bias = dict(candidate_bias or {})

    def build(self, session: VisitorSession, facts: dict, now: float) -> list[str]:
        if facts["safety_stop"]:
            return ["SAFETY_OVERRIDE"]
        if facts["intent"] == "command_stop":
            return ["COMMAND_STOP"]
        candidates = []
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
            if code in BOUNDARY_CODES and not (
                facts["abuse_level"] >= 2 or facts["rough_touch"] or facts["safety_stop"]
            ):
                continue
            if code in {"M4U0I0E0", "M4U1I0E0"} and facts["face_present"]:
                continue
            if session.recent_actions and session.recent_actions[-1] == code:
                continue
            if code in SHY_CODES and session.shy_count >= self.max_shy_actions:
                continue
            if (
                code in HIGH_INTENSITY_CODES
                and session.high_intensity_count >= self.max_high_intensity_actions
            ):
                continue
            last = session.action_times.get(code)
            cooldown_scale = min(2.0, max(0.5, 1.0 - 0.35 * bias))
            if last is not None and now - last < card.cooldown_seconds * cooldown_scale:
                continue
            candidates.append(code)
        candidates.sort(key=lambda code: self.candidate_bias.get(code, 0.0), reverse=True)
        return candidates or [IDLE]


class OpenAICompatibleSelector:
    def __init__(self, endpoint: str, model: str, timeout: float = 2.5):
        self.endpoint, self.model, self.timeout = endpoint.rstrip("/"), model, timeout

    def __call__(self, payload: dict) -> dict:
        image_jpeg = payload.get("_image_jpeg")
        character = payload.get("character") or {}
        persona = str(character.get("persona") or "").strip()
        public_payload = dict(payload)
        public_payload.pop("_image_jpeg", None)
        public_character_payload = dict(character)
        public_character_payload.pop("persona", None)
        public_payload["character"] = public_character_payload
        prompt = json.dumps(public_payload, ensure_ascii=False, separators=(",", ":"))
        system_prompt = (
            "你负责为实体邦布选择动作。只从allowed_actions选择一个动作，"
            "输出JSON对象，字段为action_code、confidence、reason、desired_effect。"
            "reason和desired_effect各不超过20个汉字，直接给结论，不复述输入。"
            "角色偏好只能用于合法候选之间的选择，不得放宽安全、触摸前提或动作可播放性。"
            "action_bias为角色对动作的偏好提示：正值越大越偏好，负值越小越应避免；"
            "它不是安全许可，也不能选择allowed_actions之外的动作。"
        )
        if persona:
            system_prompt += "\n\n当前角色人格：\n" + persona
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
            "max_tokens": 80,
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
        message = value["choices"][0]["message"]
        content = str(message.get("content") or "").strip()
        if not content:
            raise ValueError("model returned no final content")
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        result = json.loads(content)
        result["latency_ms"] = latency_ms
        result["image_attached"] = bool(image_jpeg)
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
        selection = character_profile.get("selection", {})
        self.candidates = CandidateBuilder(
            self.cards,
            max_shy_actions=int(selection.get("max_shy_actions", 1)),
            max_high_intensity_actions=int(
                selection.get("max_high_intensity_actions", 2)
            ),
            candidate_bias=character_profile.get("candidate_bias", {}),
        )
        self.selector = selector
        self._last_model_at = float("-inf")
        self._last_model_signature: tuple | None = None
        self._last_model_result: dict | None = None

    def update(self, snapshot: dict, now: float | None = None, *, commit: bool = False,
               allow_model_inference: bool = True,
               force_model_inference: bool = False,
               image_jpeg: bytes | None = None) -> dict:
        now = time.monotonic() if now is None else float(now)
        facts = normalize_perception(snapshot)
        self.session.update(facts, now)
        allowed = self.candidates.build(self.session, facts, now)
        fallback = self._fallback(facts, allowed)
        payload = {
            "character": {
                **public_character(self.character),
                "persona": self.character["persona"],
            },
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
            facts["abuse_level"], tuple(allowed),
        )
        should_infer = signature != self._last_model_signature or now - self._last_model_at >= 0.3
        if (allow_model_inference and self.selector is not None
                and not any(code in SAFETY_CODES for code in allowed)
                and (should_infer or force_model_inference)):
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
            cached_action = str(self._last_model_result.get("action_code", ""))
            # Never carry an older model choice into a newly changed candidate
            # set. Doing so is safe after fallback, but produces a misleading
            # action_not_allowed in the client and obscures the actual cause.
            if cached_action in allowed:
                model_result = self._last_model_result
                selected = cached_action
        accepted = selected in allowed
        rejection = None if accepted else "action_not_allowed"
        if not accepted:
            selected = fallback
        if commit and (not self.session.recent_actions or self.session.recent_actions[-1] != selected):
            self.session.record(selected, now)
        return {
            "schema_version": 1,
            "character": public_character(self.character),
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
            "selection_source": "model" if model_result is not None and model_error is None
                                and rejection is None else "fallback",
            "model_result": model_result,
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

    def _fallback(self, facts: dict, allowed: list[str]) -> str:
        if facts["safety_stop"] and "SAFETY_OVERRIDE" in allowed:
            return "SAFETY_OVERRIDE"
        if facts["intent"] == "command_stop" and "COMMAND_STOP" in allowed:
            return "COMMAND_STOP"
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
