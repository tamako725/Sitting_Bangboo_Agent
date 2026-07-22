from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from .config import DEFAULT_CONFIG, load_config, with_runtime_overrides
from .motion import ActionLibrary, JOINT_LIMITS, validate_expression_mapping
from .supervisor import Supervisor


def inspect_assets(config: dict, deep: bool = False) -> dict:
    library = ActionLibrary(config["paths"]["action_library"])
    result = library.summary()
    if deep:
        for code, assets in library.actions.items():
            errors = []
            clipped = frames = 0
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
            if assets.emote_mapping:
                try:
                    errors.extend(validate_expression_mapping(assets, library.mapping(assets.emote_mapping)))
                except Exception as error:
                    errors.append(f"expression_mapping.json: {type(error).__name__}: {error}")
            result[code].update({"frames": frames, "clipped_frames": clipped, "errors": errors})
    return result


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
    run.add_argument("--physical-simulation", action="store_true",
                     help="subscribe to the web simulator's D-line touch input")
    run.add_argument("--duration", type=float, help=argparse.SUPPRESS)
    check = subparsers.add_parser("check", help="deep-check configuration and all BVH assets")
    check.add_argument("--json", action="store_true")
    assets = subparsers.add_parser("assets", help="print read-only action asset inventory")
    assets.add_argument("--deep", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command == "run":
        config = with_runtime_overrides(config, enable_hardware=args.enable_hardware,
                                        no_camera=args.no_camera, no_audio=args.no_audio,
                                        no_api=args.no_api,
                                        physical_simulation=args.physical_simulation)
        Path(config["paths"]["runtime"]).mkdir(parents=True, exist_ok=True)
        if config["output"]["enabled"] or args.physical_simulation:
            try:
                import rclpy  # noqa: F401
            except ImportError as error:
                parser.error(f"ROS 2 output or physical simulation needs ROS 2 environment: {error}")
        return Supervisor(config).run(args.duration)

    report = inspect_assets(config, deep=args.command == "check" or args.deep)
    if args.command == "assets":
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
    errors = [f"{code}: {error}" for code, item in report.items() for error in item["errors"]]
    checks = {
        "action_library": config["paths"]["action_library"],
        "action_count": len(report), "bvh_count": sum(item["motion_count"] for item in report.values()),
        "emote_count": sum(item["has_emote"] for item in report.values()),
        "music_count": sum(item["music_count"] for item in report.values()),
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
