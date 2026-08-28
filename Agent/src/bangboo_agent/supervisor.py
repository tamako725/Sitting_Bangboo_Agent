from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import signal
import time

from .adapters.audio import audio_worker
from .adapters.camera import camera_worker
from .adapters.physical import physical_worker
from .remote_audio_receiver import remote_audio_receiver_worker
from .local_audio_monitor import local_audio_monitor_worker
from .api import api_worker
from .coordinator import coordinator_worker
from .decision_service import decision_worker
from .output_service import output_worker
from .profile_service import profile_worker


@dataclass
class ProcessSpec:
    name: str
    target: object
    args: tuple
    process: mp.Process | None = None
    failures: int = 0
    restart_at: float = 0.0


def _child_entry(name: str, target, args: tuple) -> None:
    # The terminal sends Ctrl+C to the whole foreground process group. Children
    # leave SIGINT ownership to the supervisor and stop through the shared event.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        target(*args)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[{name}] fatal: {type(error).__name__}: {error}", flush=True)
        raise


class Supervisor:
    def __init__(self, config: dict):
        self.config = config
        self.context = mp.get_context("spawn")
        self.stop_event = self.context.Event()
        self.camera_queue = self.context.Queue(maxsize=1)
        self.video_queue = self.context.Queue(maxsize=1)
        self.audio_queue = self.context.Queue(maxsize=1)
        self.physical_queue = self.context.Queue(maxsize=1)
        self.decision_queue = self.context.Queue(maxsize=1)
        self.identity_queue = self.context.Queue(maxsize=1)
        self.relationship_queue = self.context.Queue(maxsize=256)
        self.profile_result_queue = self.context.Queue(maxsize=1)
        remote_audio_input = config.get("remote_audio_input", {})
        use_remote_audio = bool(remote_audio_input.get("enabled", False))
        if use_remote_audio and config["audio_input"].get("enabled", False):
            raise ValueError(
                "audio_input and remote_audio_input cannot both be enabled; "
                "the Raspberry Pi must disable local audio_input"
            )
        if config.get("_audio_only", False):
            self.specs = [
                ProcessSpec(
                    "line-c-audio",
                    audio_worker,
                    (
                        config["audio_input"],
                        self.audio_queue,
                        self.stop_event,
                        config.get("remote_audio_output", {}),
                    ),
                )
            ]
            local_monitor = config.get("local_audio_monitor", {})
            if local_monitor.get("enabled", False):
                self.specs.append(ProcessSpec(
                    "local-audio-monitor",
                    local_audio_monitor_worker,
                    (local_monitor, self.audio_queue, self.stop_event),
                ))
            return
        self.specs = [
            ProcessSpec(
                "user-profile-service",
                profile_worker,
                (
                    config,
                    self.identity_queue,
                    self.relationship_queue,
                    self.profile_result_queue,
                    self.stop_event,
                ),
            ),
            ProcessSpec("line-b-camera", camera_worker,
                        (config, self.camera_queue, self.video_queue,
                         self.identity_queue, self.profile_result_queue, self.stop_event,
                         config.get("remote_vision_output", {}))),
            ProcessSpec(
                "line-c-remote-audio" if use_remote_audio else "line-c-audio",
                remote_audio_receiver_worker if use_remote_audio else audio_worker,
                (
                    (remote_audio_input, self.audio_queue, self.stop_event)
                    if use_remote_audio
                    else (config["audio_input"], self.audio_queue, self.stop_event,
                          config.get("remote_audio_output", {}))
                ),
            ),
            ProcessSpec("line-d-physical", physical_worker,
                        (config["physical_input"], self.physical_queue, self.stop_event)),
            ProcessSpec("perception-coordinator", coordinator_worker,
                        (config, self.camera_queue, self.audio_queue, self.physical_queue,
                         self.decision_queue, self.stop_event)),
            ProcessSpec("decision-service", decision_worker,
                        (config, self.decision_queue, self.relationship_queue,
                         self.stop_event)),
            ProcessSpec("physical-output", output_worker, (config, self.stop_event)),
        ]
        if config["api"]["enabled"]:
            self.specs.append(ProcessSpec("state-api", api_worker,
                                          (config, self.stop_event, self.video_queue)))

    def _start(self, spec: ProcessSpec) -> None:
        spec.process = self.context.Process(
            name=spec.name, target=_child_entry, args=(spec.name, spec.target, spec.args), daemon=False
        )
        spec.process.start()
        print(f"[supervisor] started {spec.name} pid={spec.process.pid}", flush=True)

    def run(self, duration: float | None = None, instance_heartbeat=None) -> int:
        shutdown_requested = False

        def request_stop(*_args) -> None:
            # A multiprocessing.Event is backed by condition semaphores and is
            # not re-entrant from a Python signal handler. Only record intent
            # here; the normal control flow sets the shared event exactly once.
            nonlocal shutdown_requested
            shutdown_requested = True

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        minimum = float(self.config["supervisor"]["restart_min_seconds"])
        maximum = float(self.config["supervisor"]["restart_max_seconds"])
        try:
            for spec in self.specs:
                self._start(spec)
            began = time.monotonic()
            if instance_heartbeat is not None:
                instance_heartbeat("running", force=True)
            while not shutdown_requested and not self.stop_event.wait(0.2):
                now = time.monotonic()
                if instance_heartbeat is not None:
                    instance_heartbeat("running")
                if duration is not None and now - began >= duration:
                    shutdown_requested = True
                    break
                for spec in self.specs:
                    if spec.process is None or spec.process.is_alive():
                        continue
                    if spec.restart_at == 0.0:
                        spec.failures += 1
                        delay = min(maximum, minimum * (2 ** min(spec.failures - 1, 5)))
                        spec.restart_at = now + delay
                        print(f"[supervisor] {spec.name} exited={spec.process.exitcode}; restart in {delay:.1f}s",
                              flush=True)
                    elif now >= spec.restart_at:
                        spec.restart_at = 0.0
                        self._start(spec)
        finally:
            # Prevent a second Ctrl+C from entering cleanup while the shared
            # condition and process joins are active.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if instance_heartbeat is not None:
                instance_heartbeat("stopping", force=True)
            self.stop_event.set()
            timeout = float(self.config["supervisor"]["shutdown_timeout_seconds"])
            deadline = time.monotonic() + timeout
            for spec in reversed(self.specs):
                if spec.process:
                    spec.process.join(max(0.0, deadline - time.monotonic()))
            for spec in reversed(self.specs):
                if spec.process and spec.process.is_alive():
                    print(f"[supervisor] terminating unresponsive {spec.name}", flush=True)
                    spec.process.terminate(); spec.process.join(1.0)
            for queue in (self.camera_queue, self.video_queue, self.audio_queue,
                          self.physical_queue, self.decision_queue,
                          self.identity_queue, self.relationship_queue,
                          self.profile_result_queue):
                queue.close(); queue.join_thread()
        return 0
