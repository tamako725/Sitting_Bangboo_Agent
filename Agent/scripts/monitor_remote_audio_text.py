#!/usr/bin/env python3
"""Compare local ASR text with the state received by the Raspberry Pi."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import queue
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen


DEFAULT_HOST = "onana@192.168.50.2"
DEFAULT_LOCAL_ENDPOINT = "http://127.0.0.1:8877/api/v1/perception/audio"
DEFAULT_SNAPSHOT = (
    "/home/onana/Desktop/Sitting_Bangboo_Agent/Agent/runtime/"
    "remote_audio_snapshot.json"
)

REMOTE_READER = r'''
import json
import sys
import time

path = sys.argv[1]
last_sequence = None
while True:
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
        sequence = value.get("meta", {}).get("sequence")
        if sequence != last_sequence:
            print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), flush=True)
            last_sequence = sequence
    except (FileNotFoundError, OSError, ValueError):
        pass
    time.sleep(0.1)
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实时对照本机与树莓派的麦克风识别文字")
    parser.add_argument("--host", default=DEFAULT_HOST, help="树莓派 SSH 目标")
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help="树莓派接收快照路径")
    parser.add_argument(
        "--local-endpoint", default=DEFAULT_LOCAL_ENDPOINT, help="本机 ASR 监测端点"
    )
    return parser.parse_args()


def _time_and_age(value: dict | None, field: str) -> tuple[str, str]:
    timestamp = float((value or {}).get("meta", {}).get(field) or 0.0)
    if not timestamp:
        return "未知", "-"
    rendered = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S.%f")[:-3]
    return rendered, f"{max(0.0, time.time() - timestamp):.2f} 秒"


def _text(value: dict | None) -> str:
    return str((value or {}).get("state", {}).get("asr_text") or "")


def render(
    local: dict | None,
    remote: dict | None,
    errors: dict[str, str],
    history: deque[tuple[str, str]],
) -> None:
    local_state = (local or {}).get("state", {})
    local_meta = (local or {}).get("meta", {})
    remote_state = (remote or {}).get("state", {})
    remote_meta = (remote or {}).get("meta", {})
    local_time, local_age = _time_and_age(local, "monitored_at")
    remote_time, remote_age = _time_and_age(remote, "received_at")
    local_text = _text(local)
    remote_text = _text(remote)
    if local is None or remote is None:
        comparison = "等待两端数据"
    elif local_text == remote_text:
        comparison = "一致"
    else:
        comparison = "传输中（树莓派通常稍晚于本机）"

    print("\033[2J\033[H", end="")
    print("Bangboo 麦克风识别文字双端监测")
    print("按 Ctrl+C 退出")
    print("=" * 68)
    print("本机 ASR  http://127.0.0.1:8877/api/v1/perception/audio")
    print(
        f"  状态   : {local_state.get('asr_status', '-')}  "
        f"序号: {local_meta.get('local_monitor_sequence', '-')}"
    )
    print(f"  时间   : {local_time}  数据年龄: {local_age}")
    print(f"  文字   : {local_text or '（等待讲话）'}")
    if errors.get("local"):
        print(f"  错误   : {errors['local']}")
    print("-" * 68)
    print("树莓派已接收  192.168.50.2:8879")
    print(
        f"  状态   : {remote_state.get('asr_status', '-')}  "
        f"序号: {remote_meta.get('sequence', '-')}"
    )
    print(f"  时间   : {remote_time}  数据年龄: {remote_age}")
    print(f"  文字   : {remote_text or '（等待讲话）'}")
    if errors.get("remote"):
        print(f"  错误   : {errors['remote']}")
    print("-" * 68)
    print(f"传输对照 : {comparison}")
    print(
        f"语义意图 : {local_state.get('semantic_intent', '-')}  "
        f"置信度: {local_state.get('semantic_intent_confidence', '-')}"
    )
    print(f"关键词   : {local_state.get('keyword', '-')}")
    print("-" * 68)
    print("最近识别：")
    if history:
        for when, item in history:
            print(f"  [{when}] {item}")
    else:
        print("  （暂无）")
    sys.stdout.flush()


def read_local(
    endpoint: str,
    messages: queue.Queue[tuple[str, dict | None, str]],
    stop_event: threading.Event,
) -> None:
    last_sequence = None
    last_error = ""
    while not stop_event.is_set():
        try:
            with urlopen(endpoint, timeout=0.5) as response:
                value = json.load(response)
            sequence = value.get("meta", {}).get("local_monitor_sequence")
            if sequence != last_sequence or last_error:
                messages.put(("local", value, ""))
                last_sequence = sequence
            last_error = ""
        except (OSError, URLError, ValueError) as error:
            message = f"{type(error).__name__}: {error}"
            if message != last_error:
                messages.put(("local", None, message))
                last_error = message
        stop_event.wait(0.1)


def read_remote(
    process: subprocess.Popen[str],
    messages: queue.Queue[tuple[str, dict | None, str]],
) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        try:
            messages.put(("remote", json.loads(line), ""))
        except json.JSONDecodeError:
            continue
    messages.put(("remote", None, "树莓派监测连接已断开"))


def main() -> int:
    args = parse_args()
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=3",
        args.host,
        "python3",
        "-u",
        "-",
        args.snapshot,
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdin is not None
    process.stdin.write(REMOTE_READER)
    process.stdin.close()

    messages: queue.Queue[tuple[str, dict | None, str]] = queue.Queue()
    stop_event = threading.Event()
    threading.Thread(target=read_remote, args=(process, messages), daemon=True).start()
    threading.Thread(
        target=read_local,
        args=(args.local_endpoint, messages, stop_event),
        daemon=True,
    ).start()

    history: deque[tuple[str, str]] = deque(maxlen=8)
    last_text = ""
    values: dict[str, dict | None] = {"local": None, "remote": None}
    errors = {"local": "", "remote": ""}
    try:
        while True:
            source, value, error = messages.get()
            if value is not None:
                values[source] = value
            errors[source] = error
            text = _text(values["local"])
            if text and text != last_text:
                history.append((datetime.now().strftime("%H:%M:%S"), text))
            last_text = text
            render(values["local"], values["remote"], errors, history)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
