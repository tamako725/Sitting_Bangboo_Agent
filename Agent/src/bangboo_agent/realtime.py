from __future__ import annotations

import ctypes
import os


_POLICIES = {
    "other": os.SCHED_OTHER,
    "rr": os.SCHED_RR,
    "fifo": os.SCHED_FIFO,
}


def set_current_thread_name(name: str) -> None:
    """Expose multiprocessing worker names in ps/thread scheduling audits."""
    encoded = str(name).encode("utf-8")[:15]
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(15, ctypes.c_char_p(encoded), 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NAME) failed")
    except (AttributeError, OSError):
        # Naming is diagnostic only; scheduling verification remains strict.
        return


def current_thread_schedule() -> dict:
    policy_value = os.sched_getscheduler(0)
    policy = next(
        (name for name, value in _POLICIES.items() if value == policy_value),
        str(policy_value),
    )
    return {
        "pid": os.getpid(),
        "tid": getattr(os, "gettid", os.getpid)(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "policy": policy,
        "priority": os.sched_getparam(0).sched_priority,
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
    }


def apply_current_thread_schedule(
    label: str,
    *,
    cpu: int,
    policy: str,
    priority: int,
    nice: int | None = None,
    strict: bool = True,
) -> dict:
    """Apply and verify Linux per-thread affinity and scheduler settings."""
    policy_name = str(policy).lower()
    if policy_name not in _POLICIES:
        raise ValueError(f"unsupported scheduling policy: {policy}")
    cpu_count = os.cpu_count() or 1
    if cpu < 0 or cpu >= cpu_count:
        raise ValueError(f"{label} CPU {cpu} is outside online CPUs 0..{cpu_count - 1}")
    expected_priority = 0 if policy_name == "other" else int(priority)
    try:
        os.sched_setaffinity(0, {int(cpu)})
        if nice is not None:
            os.setpriority(os.PRIO_PROCESS, 0, int(nice))
        os.sched_setscheduler(
            0,
            _POLICIES[policy_name],
            os.sched_param(expected_priority),
        )
        observed = current_thread_schedule()
        if (
            observed["cpu_affinity"] != [int(cpu)]
            or observed["policy"] != policy_name
            or observed["priority"] != expected_priority
        ):
            raise RuntimeError(
                f"verification mismatch requested=cpu{cpu}/{policy_name}:{expected_priority} "
                f"observed={observed}"
            )
    except (OSError, RuntimeError, ValueError) as error:
        message = f"[{label}] realtime scheduling failed: {error}"
        if strict:
            raise RuntimeError(message) from error
        print(message, flush=True)
        return {"status": "failed", "error": str(error)}
    observed["status"] = "active"
    print(
        f"[{label}] scheduling active cpu={cpu} "
        f"policy={policy_name.upper()} priority={expected_priority} "
        f"nice={observed['nice']} tid={observed['tid']}",
        flush=True,
    )
    return observed


def realtime_section(config: dict) -> dict:
    section = config.get("realtime", {})
    return section if bool(section.get("enabled", False)) else {}
