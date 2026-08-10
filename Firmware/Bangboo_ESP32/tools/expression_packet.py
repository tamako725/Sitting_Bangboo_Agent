#!/usr/bin/env python3
"""Build a STREAM_V2 expression packet without opening a serial device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("expression_id", type=int)
    parser.add_argument("frame", type=int)
    parser.add_argument("--manifest", default="expression_manifest.json")
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--ack", action="store_true")
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    known = {item["id"]: item for item in manifest["expressions"]}
    if args.expression_id not in known:
        raise SystemExit(f"unknown expression id {args.expression_id}")
    if args.frame < 0 or args.frame > 0xFFFF:
        raise SystemExit("frame must be between 0 and 65535")
    options = 0 if args.no_loop else 1
    payload = struct.pack("<IHHHH", manifest["manifest_crc32"], args.expression_id,
                          args.frame, options, 0)
    header = struct.pack("<4sBBHI", b"BBS1", 0x07, 1 if args.ack else 0,
                         args.sequence & 0xFFFF, len(payload))
    packet = header + payload
    if args.output:
        Path(args.output).write_bytes(packet)
    else:
        print(packet.hex())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
