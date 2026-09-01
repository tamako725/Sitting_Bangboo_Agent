"""Isaac face-screen geometry and live expression texture plumbing.

The geometry constants deliberately mirror ``src/face-display.js``.  Runtime
imports from Omniverse are kept inside functions so the pose contract remains
unit-testable with ordinary Python.
"""

from __future__ import annotations

from io import BytesIO
import math
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from yaw_mesh_alignment import matrix_to_quaternion_wxyz, rotation_between


SCREEN_WIDTH_M = 0.148
SCREEN_HEIGHT_M = SCREEN_WIDTH_M * 262 / 640
SCREEN_BEZEL_M = 0.012
SCREEN_THICKNESS_M = 0.006
SCREEN_TILT_DEG = 20.0
# The closed-chain assembly uses Y for left/right, so its forward direction is
# +X.  Keep the legacy display's 112 mm forward offset, mapped onto that axis.
SCREEN_MOUNT_CENTER_NEUTRAL_M = np.asarray((0.112, 0.0, 0.005), dtype=float)
SCREEN_TEXTURE_SIZE = (640, 262)
SCREEN_TEXTURE_NAME = "bangboo_expression"


def neutral_screen_pose_in_yaw_body(
    yaw_face_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return parent-local translation/rotation for the closed-chain mount.

    The calibrated neck-yaw body maps its real mounting-face normal to world
    +Z at task zero.  In this assembly Y is lateral, so the display faces +X,
    tilted upward by 20 degrees, with image width along world -Y.  The -Y
    choice preserves a right-handed image frame and keeps the texture upright.
    """
    body_zero_rotation = rotation_between(
        np.asarray(yaw_face_normal, dtype=float), np.asarray((0.0, 0.0, 1.0))
    )
    tilt = math.radians(SCREEN_TILT_DEG)
    width_axis = np.asarray((0.0, -1.0, 0.0))
    outward_axis = np.asarray((math.cos(tilt), 0.0, math.sin(tilt)))
    up_axis = np.asarray((-math.sin(tilt), 0.0, math.cos(tilt)))
    reference_rotation = np.column_stack((width_axis, outward_axis, up_axis))
    return (
        body_zero_rotation.T @ SCREEN_MOUNT_CENTER_NEUTRAL_M,
        body_zero_rotation.T @ reference_rotation,
    )


def _bind_material(prim, material) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def create_face_screen(stage, yaw_body_prim, yaw_face_normal: np.ndarray):
    """Author a collisionless bezel and dynamic-textured panel under yaw."""
    from isaacsim.core.api.materials.omni_pbr import OmniPBR
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    parent_path = str(yaw_body_prim.GetPath())
    mount_path = f"{parent_path}/BangbooFaceScreen"
    mount = UsdGeom.Xform.Define(stage, mount_path)
    translation, rotation = neutral_screen_pose_in_yaw_body(yaw_face_normal)
    quaternion = matrix_to_quaternion_wxyz(rotation)
    mount.AddTranslateOp().Set(Gf.Vec3d(*translation.tolist()))
    mount.AddOrientOp().Set(Gf.Quatf(
        float(quaternion[0]),
        Gf.Vec3f(*[float(value) for value in quaternion[1:]]),
    ))

    frame_material = UsdShade.Material.Define(stage, f"{mount_path}/Looks/Bezel")
    frame_shader = UsdShade.Shader.Define(stage, f"{mount_path}/Looks/Bezel/Shader")
    frame_shader.CreateIdAttr("UsdPreviewSurface")
    frame_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.002, 0.003, 0.004)
    )
    frame_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    frame_material.CreateSurfaceOutput().ConnectToSource(
        frame_shader.ConnectableAPI(), "surface"
    )
    frame = UsdGeom.Cube.Define(stage, f"{mount_path}/Bezel")
    frame.CreateSizeAttr(1.0)
    frame.AddScaleOp().Set(Gf.Vec3f(
        SCREEN_WIDTH_M + SCREEN_BEZEL_M,
        SCREEN_THICKNESS_M,
        SCREEN_HEIGHT_M + SCREEN_BEZEL_M,
    ))
    _bind_material(frame.GetPrim(), frame_material)

    half_width = SCREEN_WIDTH_M / 2.0
    half_height = SCREEN_HEIGHT_M / 2.0
    surface_y = SCREEN_THICKNESS_M / 2.0 + 0.0002
    panel = UsdGeom.Mesh.Define(stage, f"{mount_path}/Panel")
    panel.CreatePointsAttr([
        Gf.Vec3f(half_width, surface_y, -half_height),
        Gf.Vec3f(-half_width, surface_y, -half_height),
        Gf.Vec3f(-half_width, surface_y, half_height),
        Gf.Vec3f(half_width, surface_y, half_height),
    ])
    panel.CreateFaceVertexCountsAttr([3, 3])
    panel.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    panel.CreateSubdivisionSchemeAttr("none")
    texcoords = UsdGeom.PrimvarsAPI(panel).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    texcoords.Set([
        Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0),
        Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0),
    ])

    material_path = f"{mount_path}/Looks/Display"
    display = OmniPBR(
        material_path,
        texture_path=f"dynamic://{SCREEN_TEXTURE_NAME}",
        color=np.asarray((0.0, 0.0, 0.0)),
    )
    shader = display.shaders_list[0]
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(1.0, 1.0, 1.0)
    )
    shader.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(
        f"dynamic://{SCREEN_TEXTURE_NAME}"
    )
    shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(2.0)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(False)
    _bind_material(panel.GetPrim(), display.material)
    return mount.GetPrim(), panel.GetPrim()


class ExpressionTextureStream:
    """Fetch raster frames off-thread and upload only the newest one in Kit."""

    def __init__(self, base_url: str, provider, rate_hz: float = 25.0):
        if rate_hz <= 0.0:
            raise ValueError("expression texture rate must be positive")
        self.url = f"{base_url.rstrip('/')}/api/expression-frame"
        self.provider = provider
        self.period = 1.0 / rate_hz
        self.condition = threading.Condition()
        self.stopping = False
        self.pending: tuple[int, bytes] | None = None
        self.applied_sequence = -1
        self.error: str | None = "waiting for expression raster"
        self.thread = threading.Thread(
            target=self._run, name="isaac-expression-texture", daemon=True
        )
        black = bytes((0, 0, 0, 255)) * (SCREEN_TEXTURE_SIZE[0] * SCREEN_TEXTURE_SIZE[1])
        self._upload(black)
        self.thread.start()

    def _upload(self, frame: bytes) -> None:
        """Upload RGBA8 through Kit's documented Python sequence binding."""
        # omni.ui 2.27 logs (rather than raises) for numpy/byte-buffer layouts;
        # a plain integer sequence is the only binding with deterministic
        # cross-build behavior. Updates are coalesced, so only the newest frame
        # incurs this conversion.
        self.provider.set_bytes_data(list(frame), list(SCREEN_TEXTURE_SIZE))

    def _run(self) -> None:
        from PIL import Image

        etag = None
        while True:
            with self.condition:
                if self.stopping:
                    return
            began = time.monotonic()
            try:
                headers = {"Accept": "image/png"}
                if etag is not None:
                    headers["If-None-Match"] = etag
                request = Request(self.url, headers=headers)
                with urlopen(request, timeout=0.25) as response:
                    payload = response.read(1_000_001)
                    if len(payload) > 1_000_000:
                        raise ValueError("expression raster exceeds 1 MB")
                    sequence = int(response.headers["X-Bangboo-Expression-Sequence"])
                    etag = response.headers.get("ETag")
                with Image.open(BytesIO(payload)) as image:
                    rgba = image.convert("RGBA")
                    if rgba.size != SCREEN_TEXTURE_SIZE:
                        raise ValueError(f"expression raster is {rgba.size}, expected {SCREEN_TEXTURE_SIZE}")
                    frame = rgba.tobytes()
                with self.condition:
                    self.pending = (sequence, frame)
                    self.error = None
            except HTTPError as error:
                if error.code != 304:
                    with self.condition:
                        self.error = f"HTTP {error.code}"
            except Exception as error:
                with self.condition:
                    self.error = f"{type(error).__name__}: {error}"
            remaining = self.period - (time.monotonic() - began)
            with self.condition:
                if self.stopping:
                    return
                self.condition.wait(timeout=max(0.001, remaining))

    def update(self) -> bool:
        with self.condition:
            pending = self.pending
            self.pending = None
        if pending is None or pending[0] == self.applied_sequence:
            return False
        # HTTP requests are serialized in the fetch thread, so a lower
        # sequence cannot be an out-of-order response.  It means the web
        # bridge restarted and began a new sequence epoch; accept its newest
        # frame immediately instead of freezing until the counter catches up.
        sequence, frame = pending
        self._upload(frame)
        self.applied_sequence = sequence
        return True

    def close(self) -> None:
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
