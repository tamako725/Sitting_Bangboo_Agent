from bangboo_agent.experience import ExperienceEngine


def snapshot(*, face=False, speech=False, text="", intent="unknown",
             touch=False, rough=False, stop=False, sequence=1):
    return {
        "sequence": sequence,
        "lines": {
            "B": {"stale": False, "data": {
                "primary_user_detected": face,
                "eye_contact": face,
                "track_id": "test-user",
            }},
            "C": {"stale": False, "data": {"state": {
                "speech_detected": speech,
                "asr_text": text,
                "semantic_intent": intent,
                "semantic_intent_confidence": 0.9,
            }}},
            "D": {"stale": False, "data": {
                "touch_state": {
                    "touch_detected": touch,
                    "touch_area": "head_top" if touch else "none",
                    "rough": rough,
                },
                "safety_state": {"emergency_stop": stop},
            }},
        },
    }


def test_no_touch_never_allows_m3():
    result = ExperienceEngine().update(snapshot(face=True, text="你好", intent="greeting"), 1.0)
    assert not any(code.startswith("M3") for code in result["allowed_actions"])


def test_touch_uses_touch_pool():
    result = ExperienceEngine().update(snapshot(face=True, touch=True), 1.0)
    assert result["session"]["phase"] == "touching"
    assert result["selected_action"].startswith("M3")


def test_safety_bypasses_model():
    calls = []
    engine = ExperienceEngine(lambda payload: calls.append(payload) or {"action_code": "M4U0I0E0"})
    result = engine.update(snapshot(stop=True), 1.0)
    assert result["selected_action"] == "SAFETY_OVERRIDE"
    assert calls == []


def test_illegal_model_action_falls_back():
    engine = ExperienceEngine(lambda _payload: {"action_code": "M3U0I1E1"})
    result = engine.update(snapshot(face=True, text="你好", intent="greeting"), 1.0)
    assert result["selected_action"] in result["allowed_actions"]
    assert result["rejection_reason"] == "action_not_allowed"


def test_session_resets_action_budgets_only_on_explicit_reset():
    engine = ExperienceEngine()
    first = engine.update(snapshot(face=True), 1.0, commit=True)
    assert first["session"]["recent_actions"]
    engine.session.reset()
    assert engine.session.recent_actions == []
