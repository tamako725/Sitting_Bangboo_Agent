#!/usr/bin/env python3
"""Drive and present the closed-chain USD from animation task commands.

The model intentionally has no articulation root.  The migrated nonlinear IK
maps orthogonal arm/ear/neck tasks to 12 active root hinges; PhysX solves the
remaining maximal-coordinate closed loops.  Isaac Sim Viewer is the sole robot
renderer; the web process receives only lightweight controller status.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import socket
import shutil
import subprocess
import tempfile
import time

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_USD = ROOT / "complete_robot_usd_mjcf_portable/models/complete_robot_closed_chain_rebased_zero.usd"
SOLVER_ZERO_OFFSET_KEY = "bangboo:solverZeroOffsetDegrees"
YAW_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/neck yaw.STL"
RSS_PLATFORM_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/neck 1-3.STL"
LEFT_EAR_OUTPUT_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/Left ear 1-3.STL"
RIGHT_EAR_OUTPUT_MESH = ROOT / "complete_robot_usd_mjcf_portable/assets/visual_meshes/Right ear 1-3.STL"
ACTIVE_JOINTS = (
    "Left_arm_1_1", "Left_arm_2_1", "Right_arm_1_1", "Right_arm_2_1",
    "neck_1_1", "neck_2_1", "neck_3_1", "neck_yaw",
    "Left_ear_1_1", "Left_ear_2_1", "Right_ear_1_1", "Right_ear_2_1",
)
GROUND_Z = -0.035


@dataclass(frozen=True)
class Closure:
    name: str
    body0: str
    pos0: tuple[float, float, float]
    body1: str
    pos1: tuple[float, float, float]


CLOSURES = (
    Closure("Left_arm_sphere", "Left_arm_2_2", (0.0, -0.049415, 0.034031), "Left_arm_1_3", (-0.01375, 0.0, 0.0)),
    Closure("Right_arm_sphere", "Right_arm_2_2", (0.0, 0.049415, 0.034031), "Right_arm_1_3", (-0.01375, 0.0, 0.0)),
    Closure("neck_2_sphere", "neck_2_2", (0.006656602082, -0.006656603046, 0.041956875371), "neck_1_3", (-0.054649469712, 0.022360796954, 0.003093973401)),
    Closure("neck_3_sphere", "neck_3_2", (0.001310539758, 0.001310540716, 0.042960039074), "neck_1_3", (-0.054600232036, -0.022311459284, -0.004148862897)),
    Closure("Left_arm_pitch", "Left_arm_roll", (0.0, 0.0, 0.0), "Left_arm_1_3", (-0.006875, -0.015891, -0.012149)),
    Closure("Right_arm_pitch", "Right_arm_roll", (0.0, 0.0, 0.0), "Right_arm_1_3", (-0.006875, 0.015891, -0.012149)),
    Closure("Left_ear_sphere", "Left_ear_2_2", (0.0135085485496401, -0.00484424655973081, 0.0373370109560927), "Left_ear_1_3", (-0.0006741314503599, 0.0148112034402692, 0.0048507109560927)),
    Closure("Right_ear_sphere", "Right_ear_2_2", (0.0118781546841769, -0.00878092454230478, 0.0371726352960336), "Right_ear_1_3", (-0.0026659653158231, -0.0138265245423048, -0.0067135647039664)),
    Closure("Left_ear_pitch", "Left_ear_roll", (0.0, 0.0, 0.0), "Left_ear_1_3", (-0.0192679, 0.0046361, 0.008251)),
    Closure("Right_ear_pitch", "Right_ear_roll", (0.0, 0.0, 0.0), "Right_ear_1_3", (-0.0209977, -0.0032855, -0.0030192)),
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
parser.add_argument("--publish-hz", type=float, default=2.0,
                    help="Lightweight controller-status rate sent to the web monitor.")
parser.add_argument("--interpolation-delay", type=float, default=0.025)
parser.add_argument("--max-extrapolation", type=float, default=0.03)
parser.add_argument("--web-state-host", default="127.0.0.1")
parser.add_argument("--web-state-port", type=int, default=8892)
parser.add_argument("--command-host", default="127.0.0.1")
parser.add_argument("--command-port", type=int, default=8893)
parser.add_argument("--command-timeout", type=float, default=0.5)
parser.add_argument("--zero-gravity", action="store_true")
parser.add_argument("--demo-sine", action="store_true", help="Run a conservative task-space IK verification motion.")
parser.add_argument("--demo-pure-yaw", action="store_true",
                    help="Run yaw only, for validating that the yaw mesh face remains level.")
parser.add_argument("--max-runtime", type=float, default=0.0)
parser.add_argument("--print-interval", type=float, default=1.0)
parser.add_argument("--expression-base-url", default="http://127.0.0.1:8890")
parser.add_argument("--expression-hz", type=float, default=25.0)
parser.add_argument("--chrome", default="/usr/bin/google-chrome")
parser.add_argument("--no-face-screen", action="store_true")
AppLauncher.add_app_launcher_args(parser)
ARGS = parser.parse_args()
ARGS.usd = ARGS.usd.resolve()
if not ARGS.usd.is_file(): parser.error(f"USD does not exist: {ARGS.usd}")
if ARGS.publish_hz <= 0.0: parser.error("--publish-hz must be positive")
if ARGS.interpolation_delay < 0.0 or ARGS.max_extrapolation < 0.0:
    parser.error("interpolation delay/extrapolation must be non-negative")
if ARGS.command_timeout <= 0.0: parser.error("--command-timeout must be positive")
if ARGS.max_runtime < 0.0 or ARGS.print_interval <= 0.0: parser.error("invalid runtime/print interval")
if ARGS.expression_hz <= 0.0: parser.error("--expression-hz must be positive")
if ARGS.demo_sine and ARGS.demo_pure_yaw: parser.error("choose only one demo mode")
APP = AppLauncher(ARGS).app

import numpy as np  # noqa: E402
import omni.physics.tensors as physics_tensors  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaaclab.sim import GroundPlaneCfg, RigidBodyMaterialCfg  # noqa: E402
from isaaclab.sim import utils as sim_utils  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

from task_space_control import (  # noqa: E402
    clip_tasks_to_workspace,
    nominal_tasks,
    slew_tasks,
    TASK_AXES,
    TaskSpaceSolver,
    validate_tasks,
    workspace_snapshot,
)
from trajectory_buffer import TaskTrajectoryBuffer  # noqa: E402
from yaw_mesh_alignment import dominant_face_long_axis, dominant_face_normal  # noqa: E402
from face_screen import (  # noqa: E402
    create_face_screen,
    ExpressionTextureStream,
    SCREEN_HEIGHT_M,
    SCREEN_TEXTURE_NAME,
    SCREEN_WIDTH_M,
)
from viewer_camera import default_front_camera_view  # noqa: E402


YAW_MESH_NORMAL = dominant_face_normal(YAW_MESH)
RSS_PLATFORM_MESH_NORMAL = dominant_face_normal(RSS_PLATFORM_MESH)
LEFT_EAR_OUTPUT_LONG_AXIS = dominant_face_long_axis(LEFT_EAR_OUTPUT_MESH)
RIGHT_EAR_OUTPUT_LONG_AXIS = dominant_face_long_axis(RIGHT_EAR_OUTPUT_MESH)
WORKSPACE_STATUS = workspace_snapshot()


class ExpressionRasterizerProcess:
    """Own one CPU-only headless Chrome canvas renderer for Lottie/PNG."""

    def __init__(self, chrome: str, base_url: str):
        executable = Path(chrome)
        if not executable.is_file():
            raise RuntimeError(f"Chrome does not exist: {executable}")
        self.profile = Path(tempfile.mkdtemp(prefix="bangboo-expression-chrome-"))
        url = f"{base_url.rstrip('/')}/expression.html?capture=1"
        self.process = subprocess.Popen(
            [
                str(executable),
                "--headless=new",
                "--disable-gpu",
                "--disable-background-timer-throttling",
                "--disable-backgrounding-occluded-windows",
                "--disable-renderer-backgrounding",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={self.profile}",
                "--window-size=640,262",
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=1.0)
        shutil.rmtree(self.profile, ignore_errors=True)


def unique(stage: Usd.Stage, name: str, predicate):
    found = [prim for prim in stage.Traverse() if prim.GetName() == name and predicate(prim)]
    if len(found) != 1:
        raise RuntimeError(f"Expected one {name!r}; found {len(found)}")
    return found[0]


def setup_drives(stage):
    drives = {}
    solver_zero_offsets_deg = {}
    for name in ACTIVE_JOINTS:
        prim = unique(stage, name, lambda value: value.IsA(UsdPhysics.RevoluteJoint))
        joint = UsdPhysics.RevoluteJoint(prim)
        if joint.GetLowerLimitAttr().Get() != -180.0 or joint.GetUpperLimitAttr().Get() != 180.0:
            raise RuntimeError(f"Expected +/-180 degree limits: {prim.GetPath()}")
        drive = UsdPhysics.DriveAPI.Apply(prim, UsdPhysics.Tokens.angular)
        drive.CreateTypeAttr().Set(UsdPhysics.Tokens.force)
        drive.CreateStiffnessAttr().Set(20.0)
        drive.CreateDampingAttr().Set(0.5)
        max_force = 2.0 if name.startswith("neck") else (0.3 if "ear" in name else 0.5)
        drive.CreateMaxForceAttr().Set(max_force)
        target_position = drive.CreateTargetPositionAttr()
        if not target_position.HasAuthoredValueOpinion():
            target_position.Set(0.0)
        target_velocity = drive.CreateTargetVelocityAttr()
        if not target_velocity.HasAuthoredValueOpinion():
            target_velocity.Set(0.0)
        drives[name] = drive
        solver_zero_offsets_deg[name] = float(
            prim.GetCustomDataByKey(SOLVER_ZERO_OFFSET_KEY) or 0.0
        )
    return drives, solver_zero_offsets_deg


def setup_ground() -> None:
    """Spawn a visible 20 m grid plane just below the fixed robot base."""
    ground = GroundPlaneCfg(
        size=(20.0, 20.0),
        color=(0.18, 0.20, 0.22),
        physics_material=RigidBodyMaterialCfg(
            static_friction=0.8,
            dynamic_friction=0.6,
            restitution=0.0,
        ),
    )
    ground.func(
        "/World/BangbooGround",
        ground,
        translation=(0.0, 0.0, GROUND_Z),
    )


def quaternion_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = quaternion
    return np.asarray((
        (1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y - z*w), 2.0 * (x*z + y*w)),
        (2.0 * (x*y + z*w), 1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z - x*w)),
        (2.0 * (x*z - y*w), 2.0 * (y*z + x*w), 1.0 - 2.0 * (x*x + y*y)),
    ))


def transform_point(transform: np.ndarray, point) -> np.ndarray:
    return transform[:3] + quaternion_matrix_xyzw(transform[3:7]) @ np.asarray(point)


def face_tilt_degrees(transform: np.ndarray, local_normal: np.ndarray) -> float:
    world_normal = quaternion_matrix_xyzw(transform[3:7]) @ local_normal
    return math.degrees(math.acos(float(np.clip(abs(world_normal[2]), -1.0, 1.0))))


def vertical_axis_error_degrees(transform: np.ndarray, local_axis: np.ndarray) -> float:
    world_axis = quaternion_matrix_xyzw(transform[3:7]) @ local_axis
    return math.degrees(math.acos(float(np.clip(abs(world_axis[2]), 0.0, 1.0))))


def closure_status(views) -> tuple[float, str, float, float, float, float, float, float]:
    transforms = {}
    maximum_speed = 0.0
    for name, view in views.items():
        transform = np.asarray(view.get_transforms()[0], dtype=float).copy()
        velocity = np.asarray(view.get_velocities()[0], dtype=float).copy()
        if not np.all(np.isfinite(transform)) or not np.all(np.isfinite(velocity)):
            raise RuntimeError(f"Non-finite PhysX state on {name}")
        transforms[name] = transform
        maximum_speed = max(maximum_speed, float(np.linalg.norm(velocity[:3])))
    errors = {
        item.name: float(np.linalg.norm(
            transform_point(transforms[item.body0], item.pos0)
            - transform_point(transforms[item.body1], item.pos1)
        ))
        for item in CLOSURES
    }
    worst_name, worst_error = max(errors.items(), key=lambda item: item[1])
    maximum_distance = max(float(np.linalg.norm(value[:3])) for value in transforms.values())
    rss_platform_face_tilt_deg = face_tilt_degrees(
        transforms["neck_1_3"], RSS_PLATFORM_MESH_NORMAL
    )
    yaw_face_tilt_deg = face_tilt_degrees(transforms["neck_yaw"], YAW_MESH_NORMAL)
    left_ear_vertical_error_deg = vertical_axis_error_degrees(
        transforms["Left_ear_1_3"], LEFT_EAR_OUTPUT_LONG_AXIS
    )
    right_ear_vertical_error_deg = vertical_axis_error_degrees(
        transforms["Right_ear_1_3"], RIGHT_EAR_OUTPUT_LONG_AXIS
    )
    return (
        worst_error, worst_name, maximum_speed, maximum_distance,
        rss_platform_face_tilt_deg, yaw_face_tilt_deg,
        left_ear_vertical_error_deg, right_ear_vertical_error_deg,
    )


def demo_tasks(seconds: float):
    phase = 2.0 * math.pi * 0.2 * seconds
    blend = min(1.0, max(0.0, seconds / 2.0))
    result = nominal_tasks()
    arm = math.radians(3.0) * blend
    ear = math.radians(3.0) * blend
    result["Left arm"][:] = (arm * math.sin(phase), arm * math.cos(phase))
    result["Right arm"][:] = (-arm * math.sin(phase), -arm * math.cos(phase))
    result["Left ear"][:] = (ear * math.sin(phase + math.pi / 4), ear * math.sin(phase + 3 * math.pi / 4))
    result["Right ear"][:] = (ear * math.sin(phase + 5 * math.pi / 4), ear * math.sin(phase + 7 * math.pi / 4))
    result["neck"][:] = (
        0.0001 * blend * math.sin(phase),
        math.radians(0.3) * blend * math.sin(phase),
        math.radians(0.3) * blend * math.sin(phase),
        math.radians(2.0) * blend * math.sin(phase),
    )
    return result


def pure_yaw_tasks(seconds: float):
    result = nominal_tasks()
    blend = min(1.0, max(0.0, seconds / 2.0))
    result["neck"][3] = math.radians(10.0) * blend * math.sin(2.0 * math.pi * 0.2 * seconds)
    return result


class Bridge:
    def __init__(self, drives, solver_zero_offsets_deg):
        self.drives = drives
        self.solver_zero_offsets_deg = solver_zero_offsets_deg
        self.solver = TaskSpaceSolver()
        self.current_tasks = nominal_tasks()
        self.desired_tasks = nominal_tasks()
        self.trajectory = TaskTrajectoryBuffer(
            ARGS.interpolation_delay, ARGS.max_extrapolation
        )
        self.last_command_at: float | None = None
        self.last_sequence = -1
        self.command_source: str | None = None
        self.neutral_solver_reset = False
        self.context = {}
        self.error: str | None = None
        self.workspace_events: list[dict] = []
        self.previous_targets_deg = {
            name: float(drive.GetTargetPositionAttr().Get() or 0.0)
            for name, drive in drives.items()
        }
        self.previous_step_at = time.monotonic()
        self.state_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command_socket.bind((ARGS.command_host, ARGS.command_port))
        self.command_socket.setblocking(False)

    def receive_commands(self, now: float) -> None:
        while True:
            try:
                packet, _ = self.command_socket.recvfrom(65536)
            except BlockingIOError:
                return
            try:
                value = json.loads(packet.decode("utf-8"))
                sequence = int(value["sequence"])
                if (
                    sequence <= self.last_sequence
                    and self.last_command_at is not None
                    and now - self.last_command_at <= ARGS.command_timeout
                ):
                    continue
                tasks = validate_tasks(value["tasks"])
                velocities = value.get("task_velocities")
                accelerations = value.get("task_accelerations")
                source_monotonic = value.get("source_monotonic")
                source = value.get("source", "unknown")
                if not isinstance(source, str) or not source:
                    raise ValueError("source must be a non-empty string")
                if any(item is not None for item in (velocities, accelerations, source_monotonic)):
                    velocities = validate_tasks(velocities)
                    accelerations = validate_tasks(accelerations)
                    source_monotonic = float(source_monotonic)
                    if not math.isfinite(source_monotonic):
                        raise ValueError("source_monotonic must be finite")
                context = value.get("context") or {}
                if not isinstance(context, dict):
                    raise ValueError("context must be an object")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self.error = f"command_rejected: {type(error).__name__}: {error}"
                continue
            if source != self.command_source:
                self.trajectory.clear()
                # Calibration ends on the canonical nominal branch.  Starting
                # the next animation with a fresh seed prevents the previous
                # assembly branch from poisoning otherwise reachable ear/neck
                # targets after a neutral hold.
                if self.command_source == "calibration_neutral":
                    self.solver = TaskSpaceSolver()
                self.neutral_solver_reset = False
                self.command_source = source
            self.desired_tasks = tasks
            if velocities is not None:
                self.trajectory.push(
                    source_monotonic, tasks, velocities, accelerations
                )
            self.context = context
            self.last_sequence = sequence
            self.last_command_at = now
            self.error = None

    def apply_targets(self, elapsed: float, now: float) -> None:
        self.receive_commands(now)
        buffered = self.trajectory.sample(now)
        desired = (
            pure_yaw_tasks(elapsed)
            if ARGS.demo_pure_yaw
            else demo_tasks(elapsed)
            if ARGS.demo_sine
            else (buffered or self.desired_tasks)
        )
        if not (ARGS.demo_sine or ARGS.demo_pure_yaw) and (
            self.last_command_at is None or now - self.last_command_at > ARGS.command_timeout
        ):
            desired = nominal_tasks()
        delta_time = min(0.05, max(1.0e-6, now - self.previous_step_at))
        bounded_desired, axis_events = clip_tasks_to_workspace(desired)
        candidate = slew_tasks(self.current_tasks, bounded_desired, delta_time)
        if (
            self.command_source == "calibration_neutral"
            and not self.neutral_solver_reset
            and max(float(np.max(np.abs(values))) for values in candidate.values()) < 1.0e-9
        ):
            self.solver = TaskSpaceSolver()
            self.neutral_solver_reset = True
        try:
            targets, applied, coupled_events = self.solver.solve_with_workspace(
                candidate, self.current_tasks
            )
        except ValueError as error:
            self.error = f"ik_rejected: {error}"
            self.previous_step_at = now
            return
        for event in coupled_events:
            mechanism = event["mechanism"]
            axis_names = [item[0] for item in TASK_AXES[mechanism]]
            axis_index = axis_names.index(event["axis"])
            event["requested"] = float(bounded_desired[mechanism][axis_index])
        self.workspace_events = axis_events + coupled_events
        for name, target_rad in targets.items():
            target_deg = (
                math.degrees(target_rad) - self.solver_zero_offsets_deg[name]
            )
            velocity_deg_s = (target_deg - self.previous_targets_deg[name]) / delta_time
            self.drives[name].GetTargetPositionAttr().Set(target_deg)
            self.drives[name].GetTargetVelocityAttr().Set(velocity_deg_s)
            self.previous_targets_deg[name] = target_deg
        self.current_tasks = applied
        self.previous_step_at = now

    def publish(self, status) -> None:
        packet = json.dumps({
            "stamp": time.time(),
            # The browser no longer renders a duplicate robot. Keep this object
            # for protocol compatibility without querying 33 PhysX transforms.
            "links": {},
            "controller": {
                "mode": (
                    "demo_pure_yaw" if ARGS.demo_pure_yaw
                    else "demo_sine" if ARGS.demo_sine
                    else "agent_animation"
                ),
                "sequence": self.last_sequence,
                "context": self.context,
                "error": self.error,
                "workspace": WORKSPACE_STATUS,
                "clipping": {
                    "active": bool(self.workspace_events),
                    "events": self.workspace_events,
                    "action": self.context.get("action"),
                    "phase": self.context.get("phase"),
                    "frame": self.context.get("frame"),
                },
                **status,
            },
        }, separators=(",", ":")).encode()
        self.state_socket.sendto(packet, (ARGS.web_state_host, ARGS.web_state_port))

    def close(self) -> None:
        self.command_socket.close()
        self.state_socket.close()


def main():
    if not sim_utils.open_stage(str(ARGS.usd)):
        raise RuntimeError(f"Could not open {ARGS.usd}")
    stage = omni.usd.get_context().get_stage()
    setup_ground()
    expression_rasterizer = None
    expression_texture = None
    if not ARGS.no_face_screen:
        yaw_body = unique(
            stage, "neck_yaw", lambda value: value.HasAPI(UsdPhysics.RigidBodyAPI)
        )
        create_face_screen(stage, yaw_body, YAW_MESH_NORMAL)
        if not ARGS.headless:
            import omni.ui as ui

            provider = ui.DynamicTextureProvider(SCREEN_TEXTURE_NAME)
            expression_texture = ExpressionTextureStream(
                ARGS.expression_base_url, provider, ARGS.expression_hz
            )
            expression_rasterizer = ExpressionRasterizerProcess(
                ARGS.chrome, ARGS.expression_base_url
            )
    # Keep the native Isaac Sim viewport as the authoritative presentation of
    # the maximal-coordinate robot.  The same camera prim is harmless during
    # headless smoke tests and makes visible launches immediately useful.
    camera_eye, camera_target = default_front_camera_view()
    set_camera_view(
        eye=camera_eye,
        target=camera_target,
        camera_prim_path="/OmniverseKit_Persp",
    )
    if ARGS.zero_gravity:
        scenes = [UsdPhysics.Scene(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise RuntimeError(f"Expected one PhysicsScene; found {len(scenes)}")
        scenes[0].CreateGravityMagnitudeAttr().Set(0.0)
    drives, solver_zero_offsets_deg = setup_drives(stage)
    bridge = Bridge(drives, solver_zero_offsets_deg)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    APP.update()
    simulation = physics_tensors.create_simulation_view("numpy")
    monitor_names = sorted(
        {item.body0 for item in CLOSURES} | {item.body1 for item in CLOSURES} | {"neck_yaw"}
    )
    monitor_views = {
        name: simulation.create_rigid_body_view(str(unique(
            stage, name, lambda value: value.HasAPI(UsdPhysics.RigidBodyAPI)
        ).GetPath()))
        for name in monitor_names
    }
    period = 1.0 / ARGS.publish_hz
    started = next_publish = next_report = time.monotonic()
    status = {"closure_m": None, "closure_name": None, "max_speed_m_s": None}
    print(
        f"[isaac-bridge] tasks=udp://{ARGS.command_host}:{ARGS.command_port} "
        f"web_state=udp://{ARGS.web_state_host}:{ARGS.web_state_port} IK=closed_chain "
        f"viewer={'headless' if ARGS.headless else 'visible'} "
        f"face_screen={'off' if ARGS.no_face_screen else f'{SCREEN_WIDTH_M*1000:.0f}x{SCREEN_HEIGHT_M*1000:.1f}mm'}",
        flush=True,
    )
    try:
        while APP.is_running():
            now = time.monotonic()
            elapsed = now - started
            bridge.apply_targets(elapsed, now)
            if expression_texture is not None:
                expression_texture.update()
            APP.update()
            if now >= next_report:
                (
                    closure, closure_name, speed, distance,
                    rss_platform_face_tilt_deg, yaw_face_tilt_deg,
                    left_ear_vertical_error_deg, right_ear_vertical_error_deg,
                ) = closure_status(monitor_views)
                status = {
                    "closure_m": closure,
                    "closure_name": closure_name,
                    "max_speed_m_s": speed,
                    "rss_platform_face_tilt_deg": rss_platform_face_tilt_deg,
                    "yaw_face_tilt_deg": yaw_face_tilt_deg,
                    "left_ear_vertical_error_deg": left_ear_vertical_error_deg,
                    "right_ear_vertical_error_deg": right_ear_vertical_error_deg,
                }
                print(
                    f"[isaac-bridge] t={elapsed:.2f}s seq={bridge.last_sequence} "
                    f"closure={closure*1000:.4f}mm ({closure_name}) speed={speed:.4f}m/s "
                    f"rss_face_tilt={rss_platform_face_tilt_deg:.4f}deg "
                    f"yaw_face_tilt={yaw_face_tilt_deg:.4f}deg "
                    f"ear_vertical=L{left_ear_vertical_error_deg:.4f}/"
                    f"R{right_ear_vertical_error_deg:.4f}deg error={bridge.error or '-'}",
                    flush=True,
                )
                if closure >= 1.0e-3:
                    raise RuntimeError(f"Closed-chain anchor error reached 1 mm: {closure:g} m")
                if speed > 10.0 or distance > 1.0:
                    raise RuntimeError(f"PhysX divergence: speed={speed:g}, distance={distance:g}")
                next_report = now + ARGS.print_interval
            if now >= next_publish:
                bridge.publish(status)
                next_publish = now + period
            if ARGS.max_runtime and elapsed >= ARGS.max_runtime:
                break
    finally:
        timeline.stop()
        APP.update()
        if expression_texture is not None:
            expression_texture.close()
        if expression_rasterizer is not None:
            expression_rasterizer.close()
        bridge.close()
        del simulation
        APP.close()


if __name__ == "__main__":
    main()
