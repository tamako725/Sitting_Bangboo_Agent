#!/usr/bin/env python3
"""Validate and package the Bangboo Lottie subset as ESP-IDF embedded assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zlib

ALLOWED_LAYER_TYPES = {4}
ALLOWED_SHAPE_TYPES = {"gr", "tr", "fl", "st", "sh", "el", "rc", "tm"}
IGNORED_DIRECTORY_NAMES = {"node_modules", "dist", "__pycache__", "graphify-out"}


def lottie_files(repo_root: Path) -> list[Path]:
    files = []
    for relative in ("动作集", "邦布面部表情Lottie动画"):
        for path in (repo_root / relative).rglob("*.json"):
            if any(part in IGNORED_DIRECTORY_NAMES for part in path.parts):
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict) and all(key in value for key in ("layers", "fr", "ip", "op")):
                files.append(path)
    return sorted(files, key=lambda path: path.relative_to(repo_root).as_posix())


def shape_types(layer: dict) -> set[str]:
    result: set[str] = set()
    stack = list(layer.get("shapes", []))
    while stack:
        item = stack.pop()
        if not isinstance(item, dict):
            continue
        shape_type = item.get("ty")
        if isinstance(shape_type, str):
            result.add(shape_type)
        stack.extend(item.get("it", []))
    return result


def validate(path: Path, value: dict) -> None:
    if int(value.get("ip", 0)) != 0:
        raise ValueError(f"{path}: non-zero in-point is unsupported")
    if float(value.get("fr", 0)) <= 0 or int(value.get("op", 0)) <= 0:
        raise ValueError(f"{path}: invalid frame range")
    if value.get("assets") or value.get("fonts") or value.get("chars"):
        raise ValueError(f"{path}: external assets/fonts/chars are unsupported")
    for layer in value["layers"]:
        if layer.get("ty") not in ALLOWED_LAYER_TYPES:
            raise ValueError(f"{path}: unsupported layer type {layer.get('ty')}")
        if layer.get("ef") or layer.get("masksProperties") or layer.get("tt"):
            raise ValueError(f"{path}: effects, masks and mattes are unsupported")
        unsupported = shape_types(layer) - ALLOWED_SHAPE_TYPES
        if unsupported:
            raise ValueError(f"{path}: unsupported shapes {sorted(unsupported)}")


def symbol(asset_name: str, suffix: str) -> str:
    return f"_binary_expression_assets_{asset_name.replace('.', '_')}_{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--firmware-root", required=True)
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve()
    firmware_root = Path(args.firmware_root).resolve()
    output = firmware_root / "main" / "expression_assets"
    output.mkdir(parents=True, exist_ok=True)

    entries = []
    for expression_id, source in enumerate(lottie_files(repo_root), 1):
        value = json.loads(source.read_text(encoding="utf-8"))
        validate(source, value)
        packed = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        asset_name = f"expression_{expression_id:03d}.json"
        (output / asset_name).write_bytes(packed)
        entries.append({
            "id": expression_id,
            "path": source.relative_to(repo_root).as_posix(),
            "asset": asset_name,
            "sha256": hashlib.sha256(packed).hexdigest(),
            "fps": float(value["fr"]),
            "frames": int(value["op"] - value["ip"]),
            "bytes": len(packed),
        })

    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    manifest_crc = zlib.crc32(canonical) & 0xFFFFFFFF
    manifest = {"schema_version": 1, "manifest_crc32": manifest_crc,
                "expressions": entries}
    (firmware_root / "expression_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        '#include "bangboo_expression_assets.h"', "",
    ]
    for entry in entries:
        lines += [
            f'extern const uint8_t {symbol(entry["asset"], "start")}[] asm("{symbol(entry["asset"], "start")}");',
            f'extern const uint8_t {symbol(entry["asset"], "end")}[] asm("{symbol(entry["asset"], "end")}");',
        ]
    lines += ["", "const bangboo_expression_asset_t bangboo_expression_assets[] = {"]
    for entry in entries:
        start = symbol(entry["asset"], "start")
        end = symbol(entry["asset"], "end")
        lines.append(
            f'    {{{entry["id"]}, {entry["frames"]}, {entry["fps"]:.3f}f, "{entry["sha256"][:12]}", '
            f'{start}, {end}}},')
    lines += [
        "};",
        "const size_t bangboo_expression_asset_count =",
        "    sizeof(bangboo_expression_assets) / sizeof(bangboo_expression_assets[0]);",
        f"const uint32_t bangboo_expression_manifest_crc32 = 0x{manifest_crc:08X}U;",
        "",
    ]
    (firmware_root / "main" / "bangboo_expression_assets.c").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"packaged {len(entries)} expressions, manifest_crc32=0x{manifest_crc:08X}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
