from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid

from .state_io import atomic_write_json, read_json


SERVICE_NAME = "bangboo-agent"
INSTANCE_SCHEMA_VERSION = 1
LOCK_FILENAME = "agent.lock"
STATE_FILENAME = "agent_instance.json"
HEARTBEAT_INTERVAL_SECONDS = 1.0
HEARTBEAT_STALE_SECONDS = 5.0
METADATA_WAIT_SECONDS = 2.0


class SingleInstanceError(RuntimeError):
    """Base class for failures that must not launch another Agent."""


class ExistingInstanceInvalid(SingleInstanceError):
    pass


class InstanceModeConflict(SingleInstanceError):
    def __init__(self, differences: list[str]):
        self.differences = differences
        detail = "\n  ".join(differences)
        super().__init__(
            "已有 Agent 的启动模式与本次请求不一致，拒绝重复启动："
            + (f"\n  {detail}" if detail else "")
        )


class ApiPortConflict(SingleInstanceError):
    pass


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
    except OSError:
        return None


def _process_start_ticks(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = text[text.rfind(")") + 2 :].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _process_identity_is_current(metadata: dict) -> bool:
    try:
        pid = int(metadata["pid"])
        expected_ticks = int(metadata["process_start_ticks"])
    except (KeyError, TypeError, ValueError):
        return False
    if _process_start_ticks(pid) != expected_ticks:
        return False
    expected_boot = metadata.get("boot_id")
    return expected_boot is None or expected_boot == _boot_id()


def build_instance_mode(config: dict, duration: float | None) -> dict:
    effective_config = {
        key: value for key, value in config.items() if key != "_instance"
    }
    physical = config["physical_input"]
    api = config["api"]
    remote_audio = config.get("remote_audio_input", {})
    return {
        "config_path": str(Path(config["config_path"]).resolve()),
        "config_sha256": _digest(effective_config),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", ""),
        "rmw_implementation": os.environ.get("RMW_IMPLEMENTATION", ""),
        "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY", ""),
        "hardware_enabled": bool(config["output"]["enabled"]),
        "physical_input_enabled": bool(physical["enabled"]),
        "physical_input_backend": str(physical["backend"]),
        "physical_input_topic": str(physical.get("simulation_topic", "")),
        "camera_enabled": bool(config["camera"]["enabled"]),
        "camera_device": config["camera"].get("device"),
        "audio_enabled": bool(config["audio_input"]["enabled"]),
        "audio_device": config["audio_input"].get("device"),
        "remote_audio_enabled": bool(remote_audio.get("enabled", False)),
        "remote_audio_host": str(remote_audio.get("host", "")),
        "remote_audio_port": int(remote_audio.get("port", 0)),
        "api_enabled": bool(api["enabled"]),
        "api_host": str(api["host"]),
        "api_port": int(api["port"]),
        "duration_seconds": None if duration is None else float(duration),
    }


def mode_differences(existing: dict, requested: dict) -> list[str]:
    differences = []
    for key in sorted(set(existing) | set(requested)):
        old = existing.get(key)
        new = requested.get(key)
        if old != new:
            differences.append(
                f"{key}: 已有={old!r}，请求={new!r}"
            )
    return differences


def _api_port_available(host: str, port: int) -> bool:
    if port == 0:
        return True
    try:
        addresses = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except socket.gaierror:
        return False
    for family, socktype, protocol, _, address in addresses:
        probe = socket.socket(family, socktype, protocol)
        try:
            # StateApiServer inherits TCPServer.allow_reuse_address=True.
            # Match that bind behaviour so recently closed HTTP connections in
            # TIME_WAIT do not look like a foreign process still owns the port.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
            return True
        except OSError:
            continue
        finally:
            probe.close()
    return False


@dataclass(frozen=True)
class InstanceView:
    reused: bool
    metadata: dict

    @property
    def pid(self) -> int:
        return int(self.metadata["pid"])

    @property
    def instance_id(self) -> str:
        return str(self.metadata["instance_id"])


class AgentSingleInstance:
    """Own or safely reuse the one Agent allowed for this project checkout."""

    def __init__(
        self,
        config: dict,
        duration: float | None = None,
        *,
        metadata_wait_seconds: float = METADATA_WAIT_SECONDS,
        heartbeat_stale_seconds: float = HEARTBEAT_STALE_SECONDS,
    ):
        self.config = config
        self.duration = duration
        self.mode = build_instance_mode(config, duration)
        self.mode_id = _digest(self.mode)
        self.control_dir = Path(config["agent_root"]) / "runtime"
        self.lock_path = self.control_dir / LOCK_FILENAME
        self.state_path = self.control_dir / STATE_FILENAME
        self.metadata_wait_seconds = max(0.0, float(metadata_wait_seconds))
        self.heartbeat_stale_seconds = max(
            HEARTBEAT_INTERVAL_SECONDS, float(heartbeat_stale_seconds)
        )
        self._lock_stream = None
        self._owner = False
        self._reused = False
        self._metadata: dict = {}
        self._last_heartbeat_write = float("-inf")

    @property
    def view(self) -> InstanceView:
        return InstanceView(reused=self._reused, metadata=dict(self._metadata))

    @property
    def owner(self) -> bool:
        return self._owner

    @property
    def reused(self) -> bool:
        return self._reused

    @property
    def worker_metadata(self) -> dict:
        if not self._owner:
            raise RuntimeError("only the Agent owner has worker metadata")
        return {
            "instance_id": self._metadata["instance_id"],
            "mode_id": self._metadata["mode_id"],
            "state_path": str(self.state_path),
        }

    def _read_contended_metadata(self) -> dict:
        deadline = time.monotonic() + self.metadata_wait_seconds
        while True:
            metadata = read_json(self.state_path, {}) or {}
            if (
                metadata.get("service") == SERVICE_NAME
                and metadata.get("schema_version") == INSTANCE_SCHEMA_VERSION
                and metadata.get("mode")
            ):
                return metadata
            if time.monotonic() >= deadline:
                raise ExistingInstanceInvalid(
                    f"单实例锁 {self.lock_path} 已被占用，但无法读取有效的 Agent 实例信息；"
                    "为安全起见不会启动第二套系统。"
                )
            time.sleep(0.05)

    def _reuse_existing(self) -> None:
        metadata = self._read_contended_metadata()
        if not _process_identity_is_current(metadata):
            raise ExistingInstanceInvalid(
                "单实例锁仍被占用，但记录的 Agent 进程身份无效；"
                "为安全起见不会启动第二套系统。"
            )
        differences = mode_differences(metadata.get("mode", {}), self.mode)
        if differences:
            raise InstanceModeConflict(differences)
        if metadata.get("status") not in {"starting", "running"}:
            raise ExistingInstanceInvalid(
                f"已有 Agent pid={metadata.get('pid')} 当前状态为 "
                f"{metadata.get('status')!r}；请在其退出后重试。"
            )
        try:
            heartbeat_age = time.monotonic() - float(
                metadata["heartbeat_monotonic"]
            )
        except (KeyError, TypeError, ValueError):
            heartbeat_age = float("inf")
        if heartbeat_age > self.heartbeat_stale_seconds:
            raise ExistingInstanceInvalid(
                f"已有 Agent pid={metadata.get('pid')} 的心跳已过期 "
                f"({heartbeat_age:.1f}s)；不会冒险启动第二套系统。"
            )
        self._metadata = metadata
        self._reused = True

    def _new_metadata(self) -> dict:
        pid = os.getpid()
        return {
            "service": SERVICE_NAME,
            "schema_version": INSTANCE_SCHEMA_VERSION,
            "instance_id": uuid.uuid4().hex,
            "mode_id": self.mode_id,
            "pid": pid,
            "process_start_ticks": _process_start_ticks(pid),
            "boot_id": _boot_id(),
            "started_at": time.time(),
            "started_monotonic": time.monotonic(),
            "heartbeat_monotonic": time.monotonic(),
            "status": "starting",
            "mode": self.mode,
        }

    def __enter__(self) -> AgentSingleInstance:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self._lock_stream = self.lock_path.open("a+b")
        os.chmod(self.lock_path, 0o600)
        try:
            fcntl.flock(
                self._lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            self._lock_stream.close()
            self._lock_stream = None
            self._reuse_existing()
            return self

        self._owner = True
        api = self.config["api"]
        if bool(api["enabled"]) and not _api_port_available(
            str(api["host"]), int(api["port"])
        ):
            self.close(remove_state=False)
            raise ApiPortConflict(
                f"Agent API 端口 {api['host']}:{api['port']} 已被不受当前单实例锁管理的"
                "进程占用；拒绝启动任何 Agent worker。"
            )
        remote_audio = self.config.get("remote_audio_input", {})
        if bool(remote_audio.get("enabled", False)) and not _api_port_available(
            str(remote_audio["host"]), int(remote_audio["port"])
        ):
            self.close(remove_state=False)
            raise ApiPortConflict(
                "远端音频接收端口 "
                f"{remote_audio['host']}:{remote_audio['port']} 无法绑定或已被其他进程占用；"
                "拒绝启动任何 Agent worker。"
            )
        self._metadata = self._new_metadata()
        atomic_write_json(self.state_path, self._metadata)
        self._last_heartbeat_write = time.monotonic()
        return self

    def heartbeat(self, status: str = "running", *, force: bool = False) -> None:
        if not self._owner:
            return
        now = time.monotonic()
        if (
            not force
            and status == self._metadata.get("status")
            and now - self._last_heartbeat_write < HEARTBEAT_INTERVAL_SECONDS
        ):
            return
        self._metadata["status"] = status
        self._metadata["heartbeat_monotonic"] = now
        atomic_write_json(self.state_path, self._metadata)
        self._last_heartbeat_write = now

    def close(self, *, remove_state: bool = True) -> None:
        if not self._owner or self._lock_stream is None:
            return
        if remove_state:
            current = read_json(self.state_path, {}) or {}
            if current.get("instance_id") == self._metadata.get("instance_id"):
                try:
                    self.state_path.unlink()
                except FileNotFoundError:
                    pass
        try:
            fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_stream.close()
            self._lock_stream = None
            self._owner = False

    def __exit__(self, _type, _value, _traceback) -> None:
        if self._owner:
            self.heartbeat("stopping", force=True)
        self.close()
