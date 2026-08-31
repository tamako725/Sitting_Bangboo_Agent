from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

from .config import DEFAULT_CONFIG, load_config, with_runtime_overrides
from .motion import (
    ActionLibrary,
    JOINT_LIMITS,
    LOTTIE_CATALOG_NAME,
    audit_ear_trajectories,
    validate_expression_mapping,
)
from .single_instance import AgentSingleInstance, SingleInstanceError
from .user_library import UserLibrary


def inspect_assets(config: dict, deep: bool = False) -> dict:
    library = ActionLibrary(
        config["paths"]["action_library"],
        motion_shaping=config.get("output", {}),
    )
    result = library.summary()
    if deep:
        for code, assets in library.actions.items():
            errors = []
            clipped = frames = 0
            display_timing = None
            for path in assets.motions:
                try:
                    motion = library.motion(path)
                    targets = motion["targets"]
                    if targets.shape[1] != 7 or not np.isfinite(targets).all():
                        raise ValueError("non-finite or non-7-axis target")
                    if np.any(targets < JOINT_LIMITS[:, 0]) or np.any(targets > JOINT_LIMITS[:, 1]):
                        raise ValueError("target outside configured joint limits")
                    frames += len(targets); clipped += motion["clipped_frames"]
                except Exception as error:
                    errors.append(f"{path.name}: {type(error).__name__}: {error}")
            if assets.emote_mapping and not assets.emote_catalog:
                try:
                    errors.extend(validate_expression_mapping(assets, library.mapping(assets.emote_mapping)))
                except Exception as error:
                    errors.append(f"expression_mapping.json: {type(error).__name__}: {error}")
            catalog_action = library.catalog_action(code)
            if assets.emote_lottie:
                try:
                    animation = library.lottie(assets.emote_lottie)
                    motion_fps = (
                        float(library.motion(assets.motions[0])["fps"])
                        if assets.motions else None
                    )
                    display_timing = {
                        "source_fps": animation["source_fps"],
                        "motion_fps": motion_fps,
                        "effective_fps": motion_fps,
                        "fps_matched": (
                            math.isclose(animation["source_fps"], motion_fps,
                                         rel_tol=0.0, abs_tol=1e-3)
                            if motion_fps is not None else None
                        ),
                        "sync_mode": "bvh_frame",
                        "frame_count": animation["frame_count"],
                        "end_behavior": "hold_last",
                    }
                except Exception as error:
                    errors.append(f"{assets.emote_lottie.name}: {type(error).__name__}: {error}")
            elif catalog_action:
                try:
                    source_ids = library.catalog_source_ids(code)
                    source_details = {
                        source_id: {
                            "source_fps": library.catalog_source(source_id)["source_fps"],
                            "frame_count": library.catalog_source(source_id)["frame_count"],
                        }
                        for source_id in source_ids
                    }
                    playback_modes = sorted({
                        rule["playback"]
                        for rules in catalog_action["phases"].values()
                        for rule in rules
                    })
                    display_timing = {
                        "catalog": True,
                        "sources": source_details,
                        "source_count": len(source_details),
                        "sync_mode": "bvh_frame",
                        "frame_ranges": "inclusive",
                        "playback_modes": playback_modes,
                    }
                except Exception as error:
                    errors.append(
                        f"lottie catalog: {type(error).__name__}: {error}"
                    )
            elif assets.emote_lottie:
                try:
                    animation = library.lottie(assets.emote_lottie)
                    display_timing = {
                        "source_fps": animation["source_fps"],
                        "motion_fps": (
                            float(library.motion(assets.motions[0])["fps"])
                            if assets.motions else None
                        ),
                        "sync_mode": "bvh_frame",
                        "frame_count": animation["frame_count"],
                        "end_behavior": "hold_last",
                    }
                except Exception as error:
                    errors.append(f"{assets.emote_lottie.name}: {type(error).__name__}: {error}")
            result[code].update({"frames": frames, "clipped_frames": clipped, "errors": errors})
            if display_timing is not None:
                result[code]["display_timing"] = display_timing
    return result


def _profile_library(config: dict) -> UserLibrary:
    section = dict(config["user_library"])
    section["path"] = config["paths"]["user_library"]
    # Profile maintenance is an explicit operator action and must keep working
    # even when runtime recognition is conservatively disabled.
    section["enabled"] = True
    return UserLibrary.from_config(section)


def _profile_summaries(library: UserLibrary) -> list[dict]:
    summaries = []
    for user_id in library.users:
        summary = library.sanitized_profile(
            user_id,
            status="recognized",
            enrollment="existing",
            session_id=None,
        )
        if summary["display_label"] is not None:
            summaries.append(summary)
    return sorted(summaries, key=lambda item: item["display_label"])


def _resolve_profile_target(library: UserLibrary, target: str) -> str | None:
    if target in library.users:
        return target
    normalized = target.strip().casefold()
    for user_id in library.users:
        label = library.display_label(user_id)
        if label is not None and label.casefold() == normalized:
            return user_id
    return None


def _print_profiles(library: UserLibrary) -> None:
    summaries = _profile_summaries(library)
    if not summaries:
        print("用户档案为空。")
        return
    for summary in summaries:
        friendliness = summary["friendliness"]
        familiarity = summary["familiarity"]
        print(
            f"{summary['display_label']}  "
            f"友好度={friendliness['score']:.2f}（{friendliness['tier']}）  "
            f"熟悉度={familiarity['coefficient']:.2f}（{familiarity['tier']}）"
        )


def _run_profiles(config: dict, args) -> int:
    print(
        "提示：请先停止正在运行的 Bangboo Agent 服务，再管理用户档案。",
        file=sys.stderr,
    )
    library = _profile_library(config)
    if args.profiles_command == "list":
        _print_profiles(library)
        return 0

    user_id = _resolve_profile_target(library, args.target)
    if user_id is None:
        print("未找到匹配的用户档案；请使用 profiles list 查看显示标签。", file=sys.stderr)
        return 1
    label = library.display_label(user_id)
    if label is None:
        print("目标档案没有可用的显示标签。", file=sys.stderr)
        return 1
    if not args.yes:
        try:
            answer = input(f"确定删除档案 {label}？此操作不可逆 [y/N]: ")
        except EOFError:
            answer = ""
        if answer.strip().casefold() not in {"y", "yes"}:
            print("已取消，未修改用户档案。")
            return 0
    if not library.remove_user(user_id):
        print(f"删除档案 {label} 失败；档案可能已被修改。", file=sys.stderr)
        return 1
    print(f"已删除档案 {label}。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bangboo B/C/D agent and physical output pipeline")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run supervised perception, decision and output services")
    run.add_argument("--enable-hardware", action="store_true",
                     help="publish actual 7-motor, expression and audio ROS 2 commands")
    run.add_argument("--no-camera", action="store_true")
    run.add_argument("--no-audio", action="store_true")
    run.add_argument("--no-api", action="store_true")
    run.add_argument("--character", choices=("eous", "06", "18"),
                     help="本次启动使用的人格（默认读取 agent.toml）")
    run.add_argument("--physical-simulation", action="store_true",
                     help="subscribe to the web simulator's D-line touch input")
    run.add_argument("--physical-gpio", action="store_true",
                     help="read the six BCM GPIO touch inputs on Raspberry Pi")
    run.add_argument("--duration", type=float, help=argparse.SUPPRESS)
    check = subparsers.add_parser("check", help="deep-check configuration and all BVH assets")
    check.add_argument("--json", action="store_true")
    assets = subparsers.add_parser("assets", help="print read-only action asset inventory")
    assets.add_argument("--deep", action="store_true")
    profiles = subparsers.add_parser("profiles", help="manage private user profiles")
    profile_commands = profiles.add_subparsers(dest="profiles_command", required=True)
    profile_commands.add_parser("list", help="list sanitized profile summaries")
    remove_profile = profile_commands.add_parser("remove", help="remove a profile")
    remove_profile.add_argument("target", metavar="LABEL", help="display label such as known01")
    remove_profile.add_argument("--yes", "-y", action="store_true",
                                help="remove without an interactive confirmation")
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "run":
        if args.physical_simulation and args.physical_gpio:
            parser.error("--physical-simulation and --physical-gpio are mutually exclusive")
        config = with_runtime_overrides(config, enable_hardware=args.enable_hardware,
                                        no_camera=args.no_camera, no_audio=args.no_audio,
                                        no_api=args.no_api,
                                        physical_simulation=args.physical_simulation,
                                        physical_gpio=args.physical_gpio,
                                        character_id=args.character)
        Path(config["paths"]["runtime"]).mkdir(parents=True, exist_ok=True)
        try:
            with AgentSingleInstance(config, args.duration) as instance:
                if instance.reused:
                    existing = instance.view.metadata
                    endpoint = (
                        f"http://{existing['mode']['api_host']}:{existing['mode']['api_port']}"
                        if existing["mode"]["api_enabled"]
                        else "API已禁用"
                    )
                    print(
                        "[agent] 复用已有 Agent "
                        f"pid={existing['pid']} instance={existing['instance_id']} "
                        f"status={existing['status']} {endpoint}",
                        flush=True,
                    )
                    return 0
                if config["output"]["enabled"] or args.physical_simulation:
                    try:
                        import rclpy  # noqa: F401
                    except ImportError as error:
                        parser.error(
                            "ROS 2 output or physical simulation needs ROS 2 "
                            f"environment: {error}"
                        )
                config["_instance"] = instance.worker_metadata
                from .supervisor import Supervisor

                return Supervisor(config).run(
                    args.duration, instance_heartbeat=instance.heartbeat
                )
        except SingleInstanceError as error:
            print(f"[agent] {error}", file=sys.stderr, flush=True)
            return 2

    if args.command == "profiles":
        return _run_profiles(config, args)

    report = inspect_assets(config, deep=args.command == "check" or args.deep)
    if args.command == "assets":
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
    errors = [f"{code}: {error}" for code, item in report.items() for error in item["errors"]]
    trajectory_audit = audit_ear_trajectories(ActionLibrary(
        config["paths"]["action_library"],
        motion_shaping=config.get("output", {}),
    ))
    errors.extend(f"ear trajectory: {error}" for error in trajectory_audit["errors"])
    catalog_path = (
        Path(config["paths"]["action_library"]) / LOTTIE_CATALOG_NAME
    )
    catalog_payload = (
        json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog_path.is_file() else {}
    )
    checks = {
        "action_library": config["paths"]["action_library"],
        "action_count": len(report), "bvh_count": sum(item["motion_count"] for item in report.values()),
        "emote_count": sum(item["has_emote"] for item in report.values()),
        "music_count": sum(item["music_count"] for item in report.values()),
        "lottie_timing": {
            code: item["display_timing"]
            for code, item in report.items() if "display_timing" in item
        },
        "lottie_catalog": {
            "path": str(catalog_path),
            "action_count": sum(
                item.get("emote_type") == "lottie_catalog" for item in report.values()
            ),
            "source_count": len(catalog_payload.get("sources", {})),
        },
        "ear_trajectory": trajectory_audit,
        "arecord": shutil.which("arecord"), "errors": errors, "ok": not errors,
    }
    if args.json:
        print(json.dumps(checks, ensure_ascii=False, indent=2))
    else:
        print(f"actions={checks['action_count']} bvh={checks['bvh_count']} "
              f"emote={checks['emote_count']} music={checks['music_count']}")
        print(f"arecord={checks['arecord'] or 'missing'}")
        print("check: OK" if checks["ok"] else "check: FAILED")
        for error in errors:
            print(f"  {error}")
    return 0 if checks["ok"] else 1
