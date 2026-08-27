#!/usr/bin/env python3
"""Independent 6008 remote-camera and B/C fusion service for the Windows client."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import queue
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Bound native pools before importing OpenCV/MediaPipe. YOLO remains in the
# dedicated worker already owned by OpenCVCameraAdapter.
for name, value in {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
    "TF_NUM_INTEROP_THREADS": "1",
}.items():
    os.environ.setdefault(name, value)

import aiohttp
from aiohttp import WSMsgType, web
import cv2
import numpy as np

from bangboo_agent.adapters.camera import OpenCVCameraAdapter
from bangboo_agent.config import load_config
from bangboo_agent.experience import ExperienceEngine, OpenAICompatibleSelector
from bangboo_agent.adapters.physical import neutral_state


class RemoteCapture:
    def __init__(self):
        self.frame = None
        self.last_read_sequence = 0
        self.frame_received_at = 0.0
        self.frame_received_monotonic = 0.0

    def submit(self, frame) -> None:
        self.frame = frame
        self.last_read_sequence += 1
        self.frame_received_at = time.time()
        self.frame_received_monotonic = time.monotonic()

    def read(self):
        return (self.frame is not None, None if self.frame is None else self.frame.copy())

    def release(self):
        self.frame = None


class VisionService:
    def __init__(self, config: dict, *, llm: bool, llm_endpoint: str, llm_model: str,
                 llm_timeout: float, audio_state_url: str,
                 llm_image_enabled: bool):
        camera_config = dict(config["camera"])
        camera_config.update({"enabled": True, "backend": "opencv", "device": "remote"})
        profile_config = dict(config["user_library"])
        profile_config["enabled"] = False
        self.capture = RemoteCapture()
        self.adapter = OpenCVCameraAdapter(
            camera_config, profile_config, queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        )
        self.adapter.capture = self.capture
        self.adapter.device = "windows-websocket"
        selector = (
            OpenAICompatibleSelector(llm_endpoint, llm_model, llm_timeout) if llm else None
        )
        self.engine = ExperienceEngine(selector, config["character"]["profile"])
        self.audio_state_url = audio_state_url
        self.llm_image_enabled = bool(llm_image_enabled)
        experience_config = config.get("experience", {})
        self.llm_image_max_width = int(
            experience_config.get("multimodal_image_max_width", 448)
        )
        self.llm_image_jpeg_quality = int(
            experience_config.get("multimodal_image_jpeg_quality", 65)
        )
        self.audio = {"monotonic_at": 0.0, "state": {}}
        self.physical = {"monotonic_at": 0.0, "state": {}}
        self.physical_ttl = float(config["coordinator"].get("physical_ttl_seconds", 2.0))
        self.latest = {"status": "loading", "vision": {}, "decision": None}
        self.client_lock = asyncio.Lock()
        self.http: aiohttp.ClientSession | None = None
        self.audio_task: asyncio.Task | None = None
        self.last_decision_signature = None
        self.last_inference_at = float("-inf")
        self.inference_count = 0
        self.last_sent_action = None
        self.latest_jpeg = None

    async def start(self):
        self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1.0))
        self.audio_task = asyncio.create_task(self._poll_audio())
        self.latest["status"] = "ready"

    async def close(self):
        if self.audio_task is not None:
            self.audio_task.cancel()
            await asyncio.gather(self.audio_task, return_exceptions=True)
        if self.http is not None:
            await self.http.close()
        self.adapter.close()

    async def _poll_audio(self):
        while True:
            try:
                assert self.http is not None
                async with self.http.get(self.audio_state_url) as response:
                    if response.status == 200:
                        self.audio = await response.json()
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                pass
            await asyncio.sleep(0.05)

    async def session(self, ws):
        if self.client_lock.locked():
            await ws.send_json({"type": "error", "error": "已有一个摄像头客户端连接"})
            await ws.close()
            return
        async with self.client_lock:
            await ws.send_json({"type": "ready", "channel": "vision", "port": 6008})
            async for message in ws:
                if message.type != WSMsgType.BINARY:
                    if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                        break
                    continue
                encoded = np.frombuffer(message.data, dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    await ws.send_json({"type": "error", "error": "无法解码JPEG帧"})
                    continue
                self.capture.submit(frame)
                self.latest_jpeg = bytes(message.data)
                try:
                    vision, _ = await asyncio.to_thread(self.adapter.read)
                except Exception as error:
                    await ws.send_json({"type": "error", "error": f"{type(error).__name__}: {error}"})
                    continue
                now = time.monotonic()
                audio_age = now - float(self.audio.get("monotonic_at", 0.0) or 0.0)
                audio_data = self.audio.get("state", {}) if audio_age <= 2.0 else {}
                physical_age = now - float(self.physical.get("monotonic_at", 0.0) or 0.0)
                physical_data = (
                    self.physical.get("state", {})
                    if physical_age <= self.physical_ttl else {}
                )
                snapshot = {
                    "sequence": int(vision.get("meta", {}).get("frame_sequence", 0)),
                    "monotonic_at": now,
                    "lines": {
                        "B": {"stale": False, "data": vision},
                        "C": {"stale": audio_age > 2.0, "data": {"state": audio_data}},
                        "D": {"stale": physical_age > self.physical_ttl,
                              "data": physical_data},
                    },
                }
                audio_stage = str(audio_data.get("asr_stage") or "idle")
                decision_signature = (
                    bool(vision.get("primary_user_detected") or vision.get("face_detected")),
                    bool(vision.get("eye_contact")),
                    str(vision.get("hand_gesture") or vision.get("gesture") or "none"),
                    bool(audio_data.get("speech_detected")), audio_stage,
                    str(audio_data.get("asr_text") or ""),
                    str(audio_data.get("semantic_intent") or "unknown"),
                    str(audio_data.get("keyword") or "none"),
                    bool((physical_data.get("touch_state") or {}).get("touch_detected")),
                    str((physical_data.get("touch_state") or {}).get("touch_area") or "none"),
                    bool((physical_data.get("touch_state") or {}).get("rough")),
                    str((physical_data.get("physical_state") or {}).get("physical_state") or "neutral"),
                    bool((physical_data.get("safety_state") or {}).get("emergency_stop")
                         or (physical_data.get("physical_state") or {}).get("fall_detected")),
                )
                signature_changed = decision_signature != self.last_decision_signature
                previous = self.last_decision_signature
                state_transition = (
                    previous is None
                    or decision_signature[:5] != previous[:5]
                    or decision_signature[6:] != previous[6:]
                )
                min_interval = 0.5 if audio_stage in {"listening", "streaming", "recognizing"} else 5.0
                should_infer = signature_changed and now - self.last_inference_at >= min_interval
                if signature_changed and (state_transition or audio_stage == "final"):
                    should_infer = True
                if should_infer:
                    self.last_decision_signature = decision_signature
                    self.last_inference_at = now
                    self.inference_count += 1
                model_jpeg = None
                if should_infer and self.llm_image_enabled:
                    model_frame = frame
                    if frame.shape[1] > self.llm_image_max_width:
                        scale = self.llm_image_max_width / frame.shape[1]
                        model_frame = cv2.resize(
                            frame,
                            (self.llm_image_max_width,
                             max(1, round(frame.shape[0] * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    encoded_ok, encoded_model_frame = cv2.imencode(
                        ".jpg", model_frame,
                        [cv2.IMWRITE_JPEG_QUALITY, self.llm_image_jpeg_quality],
                    )
                    if encoded_ok:
                        model_jpeg = encoded_model_frame.tobytes()
                decision = await asyncio.to_thread(
                    self.engine.update, snapshot, now, commit=False,
                    allow_model_inference=should_infer,
                    force_model_inference=should_infer,
                    image_jpeg=model_jpeg,
                )
                self.latest = {"status": "ready", "vision": vision, "decision": decision,
                               "audio_age_seconds": round(audio_age, 3),
                               "physical_age_seconds": (
                                   None if not physical_data else round(physical_age, 3)
                               ),
                               "llm_inference_count": self.inference_count}
                self.latest["llm_image_enabled"] = self.llm_image_enabled
                self.latest["llm_image_dimensions"] = (
                    None if model_jpeg is None else
                    [int(model_frame.shape[1]), int(model_frame.shape[0])]
                )
                if ws.closed:
                    break
                try:
                    await ws.send_json({"type": "vision_state", "state": vision})
                except (ConnectionError, RuntimeError):
                    break
                selected_action = decision.get("selected_action")
                if should_infer or selected_action != self.last_sent_action:
                    self.last_sent_action = selected_action
                    try:
                        await ws.send_json({"type": "agent_state", "result": decision})
                    except (ConnectionError, RuntimeError):
                        break


async def health(request):
    service = request.app["service"]
    return web.json_response({"ok": True, "service": "bangboo-vision-fusion",
                              "status": service.latest["status"],
                              "audio_state_url": service.audio_state_url,
                              "llm_image_enabled": service.llm_image_enabled})


async def state(request):
    return web.json_response(request.app["service"].latest)


async def latest_frame(request):
    jpeg = request.app["service"].latest_jpeg
    if jpeg is None:
        raise web.HTTPNotFound(text="no frame received")
    return web.Response(body=jpeg, content_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


async def physical_state(request):
    """Receive the canonical D-line state from a future hardware bridge."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, TypeError):
        raise web.HTTPBadRequest(text="request body must be JSON")
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise web.HTTPBadRequest(text="schema_version must be 1")
    state = neutral_state("remote")
    for name in ("touch_state", "physical_state", "safety_state"):
        value = payload.get(name)
        if value is not None:
            if not isinstance(value, dict):
                raise web.HTTPBadRequest(text=f"{name} must be an object")
            state[name].update(value)
    try:
        force = float(state["touch_state"].get("force", 0.0) or 0.0)
    except (TypeError, ValueError):
        raise web.HTTPBadRequest(text="touch_state.force must be a number")
    if not 0.0 <= force <= 1.0:
        raise web.HTTPBadRequest(text="touch_state.force must be between 0 and 1")
    state["touch_state"]["force"] = force
    state["meta"].update({"source": "remote_bridge",
                          "sequence": int(payload.get("sequence", 0))})
    request.app["service"].physical = {
        "monotonic_at": time.monotonic(), "state": state,
    }
    return web.json_response({"ok": True, "line": "D",
                              "sequence": state["meta"]["sequence"]})


async def vision_ws(request):
    ws = web.WebSocketResponse(max_msg_size=2 * 1024 * 1024, heartbeat=30)
    await ws.prepare(request)
    await request.app["service"].session(ws)
    return ws


async def on_startup(app):
    await app["service"].start()


async def on_cleanup(app):
    await app["service"].close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6008)
    parser.add_argument("--config", default=str(ROOT / "config" / "agent.toml"))
    parser.add_argument("--audio-state-url", default="http://127.0.0.1:6006/api/v1/audio-state")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--llm-endpoint", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--llm-model", default="qwen3-vl-4b-instruct")
    parser.add_argument("--llm-timeout", type=float, default=8.0)
    parser.add_argument("--llm-image", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="attach one full client frame to each real 4B call")
    args = parser.parse_args()
    config = load_config(args.config)
    llm_image_enabled = (
        bool(config["experience"].get("multimodal_image_enabled", False))
        if args.llm_image is None else args.llm_image
    )
    service = VisionService(config, llm=args.llm, llm_endpoint=args.llm_endpoint,
                            llm_model=args.llm_model, llm_timeout=args.llm_timeout,
                            audio_state_url=args.audio_state_url,
                            llm_image_enabled=llm_image_enabled)
    app = web.Application(client_max_size=2 * 1024 * 1024)
    app["service"] = service
    app.router.add_get("/healthz", health)
    app.router.add_get("/api/v1/state", state)
    app.router.add_get("/latest-frame.jpg", latest_frame)
    app.router.add_post("/api/v1/physical-state", physical_state)
    app.router.add_get("/ws/vision", vision_ws)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    print(f"[vision-fusion] http://{args.host}:{args.port} llm={args.llm}", flush=True)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
