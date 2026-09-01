#!/usr/bin/env python3
"""Regenerate PACKAGE_MANIFEST.json from the portable bundle contents."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "PACKAGE_MANIFEST.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


files = {
    path.relative_to(ROOT).as_posix(): {
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    for path in sorted(ROOT.rglob("*"))
    if path.is_file() and path != OUTPUT
}
payload = {
    "bundle": ROOT.name,
    "file_count_excluding_this_manifest": len(files),
    "files": files,
    "visual_mesh_count": len(list((ROOT / "assets/visual_meshes").glob("*.STL"))),
    "collision_mesh_count": len(list((ROOT / "assets/collision_meshes").glob("*.STL"))),
}
OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"updated {OUTPUT} with {len(files)} files")
