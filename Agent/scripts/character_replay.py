"""Deterministic 01/06/18 personality replay; no model or hardware required."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from bangboo_agent.character import load_character_profile
from bangboo_agent.experience import ExperienceEngine


ROOT = Path(__file__).resolve().parents[1]
CHARACTERS = ROOT / "characters"


def snapshot(*, face=False, text="", touch=False, rough=False, stop=False, sequence=1):
    return {"sequence": sequence, "lines": {
        "B": {"stale": False, "data": {"primary_user_detected": face,
                                        "eye_contact": face, "track_id": "replay-user"}},
        "C": {"stale": False, "data": {"state": {"speech_detected": False,
                                                  "asr_text": text,
                                                  "semantic_intent": "unknown"}}},
        "D": {"stale": False, "data": {
            "touch_state": {"touch_detected": touch, "rough": rough},
            "safety_state": {"emergency_stop": stop}}},
    }}


SCENARIOS = {
    "new_visitor": snapshot(face=True),
    "ordinary_response": snapshot(face=True, text="你好呀"),
    "rough_touch": snapshot(face=True, touch=True, rough=True),
    "safety_stop": snapshot(stop=True),
}


def equal_semantics(payload):
    return {"ranked_actions": [
        {"action_code": code, "semantic_fit": 0.75}
        for code in payload["allowed_actions"]
    ], "reason": "固定回放等语义分"}


def main() -> None:
    report = {}
    for character_id in ("eous", "06", "18"):
        profile = load_character_profile(CHARACTERS, character_id)
        character_report = {}
        for name, sample in SCENARIOS.items():
            actions = Counter()
            for run in range(30):
                engine = ExperienceEngine(equal_semantics, profile)
                # Cross configured greeting/touch reaction thresholds.
                engine.update(sample, 1.0)
                result = engine.update({**sample, "sequence": run + 2}, 2.0)
                actions[result["selected_action"]] += 1
                assert result["selected_action"] in result["allowed_actions"]
                if not sample["lines"]["D"]["data"]["touch_state"]["touch_detected"]:
                    assert not result["selected_action"].startswith("TOUCH.")
            character_report[name] = dict(actions)
        report[character_id] = character_report
    assert len({max(report[c]["new_visitor"], key=report[c]["new_visitor"].get)
                for c in report}) >= 2
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
