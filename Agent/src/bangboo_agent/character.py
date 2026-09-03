from __future__ import annotations

from pathlib import Path
import re
import tomllib


CHARACTER_IDS = frozenset({"eous", "06", "18"})
ACTION_CODE_PATTERN = re.compile(r"^[A-Z][A-Z_]*(?:\.[A-Z][A-Z_]*){2}$")
FALLBACK_KEYS = frozenset({
    "rough_touch",
    "touch",
    "speech_detected",
    "speech_text",
    "face_present",
    "idle",
})
TRAIT_KEYS = (
    "initiative", "expressiveness", "sociability", "shyness", "vigilance",
    "warmth", "playfulness", "touch_affinity", "boundary_strength",
    "novelty_preference",
)


def _unit_table(raw: object, field: str, defaults: dict[str, float]) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"{field} must be a table")
    result = {}
    for key, default in defaults.items():
        value = float(raw.get(key, default))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{field}.{key} must be between 0 and 1")
        result[key] = value
    return result


def _positive_table(raw: object, field: str, defaults: dict[str, float]) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"{field} must be a table")
    result = {}
    for key, default in defaults.items():
        value = float(raw.get(key, default))
        if value < 0.0:
            raise ValueError(f"{field}.{key} must be non-negative")
        result[key] = value
    return result


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return list(value)


def load_character_profile(root: str | Path, character_id: str) -> dict:
    normalized_id = str(character_id).strip().lower()
    if normalized_id not in CHARACTER_IDS:
        raise ValueError(
            f"unsupported character id {character_id!r}; expected one of "
            f"{', '.join(sorted(CHARACTER_IDS))}"
        )
    character_root = Path(root).expanduser().resolve()
    profile_root = character_root / normalized_id
    config_path = profile_root / "character.toml"
    persona_path = profile_root / "persona.md"
    if not config_path.is_file():
        raise FileNotFoundError(f"character config not found: {config_path}")
    if not persona_path.is_file():
        raise FileNotFoundError(f"character persona not found: {persona_path}")

    with config_path.open("rb") as stream:
        raw = tomllib.load(stream)
    schema_version = int(raw.get("schema_version", 0))
    if schema_version not in {1, 2, 3}:
        raise ValueError(f"unsupported character schema in {config_path}")
    if str(raw.get("id", "")).strip().lower() != normalized_id:
        raise ValueError(f"character id mismatch in {config_path}")
    display_name = str(raw.get("display_name", "")).strip()
    revision = str(raw.get("revision", "")).strip()
    if not display_name or not revision:
        raise ValueError(f"display_name and revision are required in {config_path}")

    selection = raw.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError(f"selection must be a table in {config_path}")
    action_bias = raw.get("candidate_bias", {})
    if not isinstance(action_bias, dict):
        raise ValueError(f"candidate_bias must be a table in {config_path}")
    normalized_bias: dict[str, float] = {}
    for code, value in action_bias.items():
        if not ACTION_CODE_PATTERN.fullmatch(str(code)):
            raise ValueError(f"invalid action code {code!r} in {config_path}")
        weight = float(value)
        if not -2.0 <= weight <= 2.0:
            raise ValueError(f"action bias for {code} must be between -2 and 2")
        normalized_bias[str(code)] = weight

    fallback = raw.get("fallback", {})
    if not isinstance(fallback, dict):
        raise ValueError(f"fallback must be a table in {config_path}")
    unknown_fallback = set(fallback) - FALLBACK_KEYS
    if unknown_fallback:
        raise ValueError(f"unknown fallback keys in {config_path}: {sorted(unknown_fallback)}")
    normalized_fallback: dict[str, list[str]] = {}
    for key in FALLBACK_KEYS:
        values = _string_list(fallback.get(key, []), f"fallback.{key}")
        for code in values:
            if not ACTION_CODE_PATTERN.fullmatch(code):
                raise ValueError(f"invalid fallback action {code!r} in {config_path}")
        normalized_fallback[key] = values

    persona = persona_path.read_text(encoding="utf-8").strip()
    if not persona:
        raise ValueError(f"character persona is empty: {persona_path}")
    return {
        "schema_version": schema_version,
        "id": normalized_id,
        "display_name": display_name,
        "revision": revision,
        "root": str(profile_root),
        "persona": persona,
        "selection": {
            "initiative": float(selection.get("initiative", 0.5)),
            "shyness": float(selection.get("shyness", 0.5)),
            "response_energy": float(selection.get("response_energy", 0.5)),
            "max_shy_actions": max(0, int(selection.get("max_shy_actions", 1))),
            "max_high_intensity_actions": max(
                0, int(selection.get("max_high_intensity_actions", 2))
            ),
        },
        "candidate_bias": normalized_bias,
        "fallback": normalized_fallback,
        "traits": _unit_table(raw.get("traits", {}), "traits", {
            key: 0.5 for key in TRAIT_KEYS
        }),
        "thresholds": _positive_table(raw.get("thresholds", {}), "thresholds", {
            "greeting_delay_seconds": 0.4, "response_confidence": 0.5,
            "boundary_evidence": 0.7, "touch_reaction_seconds": 0.1,
            "farewell_absence_seconds": 2.0, "idle_action_seconds": 10.0,
        }),
        "budgets": {
            "high_intensity_actions": max(0, int(raw.get("budgets", {}).get(
                "high_intensity_actions", selection.get("max_high_intensity_actions", 2)))),
            "shy_actions": max(0, int(raw.get("budgets", {}).get(
                "shy_actions", selection.get("max_shy_actions", 1)))),
            "initiative_actions": max(0, int(raw.get("budgets", {}).get(
                "initiative_actions", 2))),
            "interaction_saturation": float(raw.get("budgets", {}).get(
                "interaction_saturation", 0.85)),
        },
        "history": _positive_table(raw.get("history", {}), "history", {
            "repeat_window": 5.0, "repeat_penalty": 0.7,
            "high_intensity_cooldown_seconds": 20.0, "shy_cooldown_seconds": 60.0,
        }),
        "rhythm": _positive_table(raw.get("rhythm", {}), "rhythm", {
            "action_tempo_scale": 1.0, "response_hold_scale": 1.0,
            "transition_patience": 0.5, "idle_motion_interval_scale": 1.0,
        }),
        "recovery": _positive_table(raw.get("recovery", {}), "recovery", {
            "unease_half_life_seconds": 15.0, "engagement_half_life_seconds": 20.0,
            "boundary_hold_seconds": 5.0, "social_recovery_rate": 0.7,
        }),
        "fusion": _positive_table(raw.get("fusion", {}), "fusion", {
            "semantic_weight": 0.45, "personality_weight": 0.25,
            "context_weight": 0.20, "history_weight": 0.07,
            "transition_weight": 0.03, "dynamic_state_weight": 0.10,
        }),
    }


def public_character(profile: dict) -> dict:
    return {
        "id": profile["id"],
        "display_name": profile["display_name"],
        "revision": profile["revision"],
    }
