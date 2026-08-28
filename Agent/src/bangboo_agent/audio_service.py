from __future__ import annotations

import signal
import os
import time

from .adapters.audio import resolve_arecord_device
from .config import load_config, with_runtime_overrides
from .supervisor import Supervisor


def wait_for_microphone(config: dict, retry_seconds: float = 2.0) -> str:
    """Wait for a real capture device before loading VAD/ASR models."""
    requested = str(config["audio_input"].get("device", "auto"))
    while True:
        try:
            if config["audio_input"].get("backend", "arecord") == "esp32_serial":
                device = os.path.realpath(os.path.expanduser(requested))
                if not os.path.exists(device):
                    raise RuntimeError(f"ESP32 microphone serial device is unavailable: {requested}")
            else:
                device = resolve_arecord_device(requested)
            print(f"[audio-service] microphone detected: {device}", flush=True)
            return device
        except (OSError, RuntimeError, ValueError, TimeoutError) as error:
            print(f"[audio-service] waiting for microphone: {error}", flush=True)
            time.sleep(max(0.2, float(retry_seconds)))


def main() -> int:
    config = with_runtime_overrides(load_config(), audio_only=True)
    # SIGTERM during the wait must terminate immediately. Once Supervisor starts,
    # it installs its own graceful signal handlers.
    signal.signal(signal.SIGTERM, lambda *_args: raise_system_exit())
    config["audio_input"]["device"] = wait_for_microphone(config)
    return Supervisor(config).run()


def raise_system_exit() -> None:
    raise SystemExit(0)


if __name__ == "__main__":
    raise SystemExit(main())
