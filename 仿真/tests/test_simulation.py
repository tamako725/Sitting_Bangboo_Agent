from __future__ import annotations

from functools import partial
from http.server import BaseHTTPRequestHandler
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("simulation_server", ROOT / "src" / "simulation_server.py")
simulation = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(simulation)


def write_lottie(path: Path, **overrides) -> Path:
    value = {
        "v": "5.12.2", "fr": 25, "ip": 0, "op": 3,
        "w": 2200, "h": 900, "assets": [],
        "layers": [{"ty": 4, "ip": 0, "op": 3, "shapes": []}],
    }
    value.update(overrides)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class SimulationTests(unittest.TestCase):
    def test_agent_output_display_is_forwarded_even_when_hardware_is_disabled(self):
        image = simulation.AgentApiPoller._display_command({
            "hardware_enabled": False,
            "display": {"type": "image", "path": "/tmp/face frame.png"},
        })
        lottie = simulation.AgentApiPoller._display_command({
            "hardware_enabled": False,
            "display": {"type": "lottie", "path": "/tmp/face motion.json", "frame": 17},
        })
        self.assertEqual(image, "image /tmp/face frame.png")
        self.assertEqual(lottie, "lottie /tmp/face motion.json 17")
        self.assertIsNone(simulation.AgentApiPoller._display_command({"display": None}))

    def test_expression_raster_round_trip_is_640_by_262_and_sequence_versioned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text("ok", encoding="utf-8")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:1")
            handler = partial(simulation.SimulationHandler, directory=str(root))
            httpd = simulation.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.context = context
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{httpd.server_port}"
            # The server only needs the fixed PNG signature/IHDR fields to
            # validate the browser-produced face frame; image decoding stays
            # on the Isaac side.
            png = (
                b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR"
                + (640).to_bytes(4, "big") + (262).to_bytes(4, "big")
                + b"\x08\x06\x00\x00\x00" + b"payload"
            )
            try:
                request = Request(
                    f"{base_url}/api/expression-frame",
                    data=png,
                    method="POST",
                    headers={
                        "Content-Type": "image/png",
                        "X-Bangboo-Expression-Key": "lottie:4:27",
                    },
                )
                with urlopen(request, timeout=1.0) as response:
                    self.assertEqual(json.load(response)["sequence"], 1)

                with urlopen(f"{base_url}/api/expression-frame", timeout=1.0) as response:
                    self.assertEqual(response.headers.get_content_type(), "image/png")
                    self.assertEqual(response.headers["X-Bangboo-Expression-Sequence"], "1")
                    self.assertEqual(response.headers["X-Bangboo-Expression-Key"], "lottie:4:27")
                    self.assertEqual(response.read(), png)

                expression = state.snapshot()["expression"]
                self.assertEqual(expression["raster_sequence"], 1)
                self.assertEqual(expression["raster_key"], "lottie:4:27")
                self.assertEqual(expression["raster_url"], "/api/expression-frame")
            finally:
                context.stop()
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=1.0)

    def test_expression_raster_rejects_wrong_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            wrong = (
                b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR"
                + (320).to_bytes(4, "big") + (262).to_bytes(4, "big")
                + b"\x08\x06\x00\x00\x00"
            )
            with self.assertRaisesRegex(ValueError, "640x262"):
                state.update_expression_raster(wrong, "image/png", "bad")

    def test_fresh_simulation_trajectory_drives_isaac_with_derivatives(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            positions = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7]
            velocities = [value * 2.0 for value in positions]
            accelerations = [value * 3.0 for value in positions]
            state.update_simulation_trajectory(
                simulation.JOINT_NAMES,
                positions,
                velocities,
                accelerations,
                now=100.0,
            )
            state.update_agent(None, None, {
                "active_action": "M2U1I0E0",
                "phase": "loop",
                "frame": 37,
            }, None, now=100.0)

            packet = json.loads(state.isaac_task_packet(now=100.01))

            self.assertEqual(packet["source"], "simulation_trajectory")
            self.assertEqual(packet["source_monotonic"], 100.0)
            self.assertEqual(len(packet["tasks"]["Left ear"]), 2)
            self.assertEqual(len(packet["task_velocities"]["Left ear"]), 2)
            self.assertEqual(len(packet["task_accelerations"]["neck"]), 4)
            self.assertTrue(all(math.isfinite(value) for value in (
                packet["tasks"]["Left ear"]
                + packet["task_velocities"]["Left ear"]
                + packet["task_accelerations"]["neck"]
            )))
            self.assertEqual(packet["context"]["action"], "M2U1I0E0")
            self.assertEqual(packet["context"]["phase"], "loop")
            self.assertEqual(packet["context"]["frame"], 37)
            snapshot = state.snapshot(now=100.01)
            self.assertEqual(snapshot["target_source"], "simulation_trajectory")
            self.assertEqual(snapshot["targets"], positions)

    def test_isaac_neutral_override_holds_zero_tasks_until_released(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            positions = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6, -0.7]
            state.update_simulation_trajectory(
                simulation.JOINT_NAMES,
                positions,
                [0.0] * 7,
                [0.0] * 7,
                now=100.0,
            )

            state.set_isaac_neutral_override(True)
            neutral = json.loads(state.isaac_task_packet(now=100.01))
            self.assertEqual(neutral["source"], "calibration_neutral")
            self.assertEqual(neutral["tasks"]["neck"], [0.0, 0.0, 0.0, 0.0])
            self.assertTrue(state.snapshot(now=100.01)["robot_state"]["task_command"]["neutral_override"])

            state.set_isaac_neutral_override(False)
            resumed = json.loads(state.isaac_task_packet(now=100.02))
            self.assertEqual(resumed["source"], "simulation_trajectory")

    def test_host_audio_can_target_a_named_alsa_device(self):
        player = simulation.HostAudioPlayer(
            True, "plughw:CARD=MAX98357A,DEV=0")
        command = player._command(Path("/tmp/action voice.mp3"))
        self.assertEqual(command[-1], "/tmp/action voice.mp3")
        self.assertIn("--audiosink", command)
        self.assertIn("alsasink device=plughw:CARD=MAX98357A,DEV=0", command)

    def test_body_output_is_reversed_to_model_coordinates(self):
        physical, model = simulation.body_to_model("0.3 -0.2 0.1")
        self.assertEqual(physical, {"yaw": 0.3, "roll": -0.2, "pitch": 0.1})
        self.assertAlmostEqual(model["yaw_link"], -0.3)
        self.assertAlmostEqual(model["roll_link"], simulation.JOINT_LIMITS["roll_link"][1])
        self.assertAlmostEqual(model["pitch_link"], -0.1)

    def test_ear_degree_order_and_signs_match_agent_contract(self):
        physical, model, transition = simulation.ears_to_model("10 -20 19.775391 30 0.08")
        self.assertEqual(physical["right_roll"], 19.775391)
        self.assertAlmostEqual(model["leftear_roll_link"], math.radians(10))
        self.assertAlmostEqual(model["leftear_pitch_link"], math.radians(20))
        self.assertAlmostEqual(
            model["rightear_roll_link"],
            simulation.JOINT_LIMITS["rightear_roll_link"][1],
        )
        self.assertAlmostEqual(model["rightear_pitch_link"], math.radians(30))
        self.assertEqual(transition, 0.08)

    def test_ear_servo_status_exposes_actual_positions_in_degrees(self):
        status = simulation.parse_ear_status(
            "mode=agent port=/dev/ttyUSB0 armed=true fault_latched=false "
            "startup_home_complete=true "
            "left_roll_target=1.25 left_roll_position=0.90 left_roll_current=12 "
            "left_pitch_target=-8.50 left_pitch_position=-7.75 left_pitch_current=-21 "
            "right_roll_target=3.00 right_roll_position=2.60 right_roll_current=9 "
            "right_pitch_target=-5.00 right_pitch_position=-4.40 right_pitch_current=-13"
        )
        self.assertTrue(status["armed"])
        self.assertFalse(status["fault_latched"])
        self.assertEqual(status["positions_degree"]["left_pitch"], -7.75)
        self.assertEqual(status["servo_targets_degree"]["right_roll"], 3.0)
        self.assertEqual(status["currents_raw"]["right_pitch"], -13.0)

    def test_stream_target_preserves_sequence_timestamp_velocity_and_action_context(self):
        physical, _, transition, metadata = simulation.parse_ear_target(
            "stream 42 123456789 M4U0I0E1 loop 17 "
            "1.0 -2.0 3.0 -4.0 5.0 -6.0 7.0 -8.0 "
            "9.0 -10.0 11.0 -12.0 0.5 -1.5 2.5 -3.5"
        )
        self.assertIsNone(transition)
        self.assertEqual(physical["right_pitch"], -4.0)
        self.assertEqual(metadata["source_sequence"], 42)
        self.assertEqual(metadata["source_timestamp_ns"], 123456789)
        self.assertEqual(metadata["action"], "M4U0I0E1")
        self.assertEqual(metadata["phase"], "loop")
        self.assertEqual(metadata["frame"], 17)
        self.assertEqual(metadata["velocities_degree_s"]["left_pitch"], -6.0)
        self.assertEqual(metadata["accelerations_degree_s2"]["right_roll"], 11.0)
        self.assertEqual(metadata["raw_angles_degree"]["left_pitch"], -1.5)

    def test_ear_history_returns_every_target_and_status_after_since_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            for sequence in range(1, 4):
                state.update_ears(
                    f"stream {sequence} {1000 + sequence} M4U0I0E1 loop {sequence} "
                    f"{sequence}.0 -2.0 3.0 -4.0 0.0 0.0 0.0 0.0"
                )
            for sequence in range(1, 3):
                state.update_ear_status(
                    "mode=agent armed=true fault_latched=false startup_home_complete=true "
                    f"steady_timestamp_ns={2000 + sequence} stream_sequence={sequence} "
                    f"source_timestamp_ns={1000 + sequence} action=M4U0I0E1 phase=loop frame={sequence} "
                    "left_roll_target=1 left_roll_target_velocity=0 left_roll_position=1 left_roll_current=0 "
                    "left_pitch_target=-2 left_pitch_target_velocity=0 left_pitch_position=-2 left_pitch_current=0 "
                    "right_roll_target=3 right_roll_target_velocity=0 right_roll_position=3 right_roll_current=0 "
                    "right_pitch_target=-4 right_pitch_target_velocity=0 right_pitch_position=-4 right_pitch_current=0"
                )
            history = state.ear_history(since_target=1, since_status=0)
            self.assertEqual([item["sequence"] for item in history["targets"]], [2, 3])
            self.assertEqual([item["sequence"] for item in history["statuses"]], [1, 2])
            self.assertEqual(history["targets"][-1]["source_sequence"], 3)
            self.assertEqual(history["statuses"][-1]["stream_sequence"], 2)
            self.assertEqual(
                history["targets"][-1]["raw_angles_degree"]["left_roll"], 3.0
            )
            self.assertEqual(
                history["statuses"][-1]["target_angles_degree"]["right_roll"], 3.0
            )

    def test_snapshot_pairs_agent_ear_command_with_servo_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_ears("1.00 -8.50 3.00 -5.00 0.15")
            state.update_ear_status(
                "mode=agent armed=true fault_latched=false startup_home_complete=true "
                "left_roll_target=1.00 left_roll_position=0.80 left_roll_current=10 "
                "left_pitch_target=-8.50 left_pitch_position=-7.70 left_pitch_current=-20 "
                "right_roll_target=3.00 right_roll_position=2.70 right_roll_current=8 "
                "right_pitch_target=-5.00 right_pitch_position=-4.50 right_pitch_current=-11"
            )
            snapshot = state.snapshot()
            self.assertEqual(snapshot["physical_inputs"]["ears_degree"]["left_pitch"], -8.5)
            self.assertEqual(snapshot["ear_feedback"]["positions_degree"]["left_pitch"], -7.7)
            self.assertEqual(snapshot["ear_feedback"]["topic"], "/ear_servo/status")
            self.assertTrue(snapshot["ear_feedback"]["fresh"])
            self.assertEqual(snapshot["ear_feedback"]["count"], 1)

    def test_expression_and_audio_paths_cannot_escape_action_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "face.png").write_bytes(b"png")
            (root / "voice.mp3").write_bytes(b"mp3")
            self.assertEqual(simulation.resolve_asset(root, str(root / "face.png"), ".png"), root / "face.png")
            with self.assertRaises(ValueError):
                simulation.resolve_asset(root, "/etc/hosts", ".png")

    def test_state_accepts_all_four_output_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            face = root / "face.png"; face.write_bytes(b"png")
            audio = root / "voice.mp3"; audio.write_bytes(b"mp3")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            state.update_body("0.1 0.2 0.3")
            state.update_ears("1 2 3 4 0.08")
            state.update_display(f"image {face}")
            state.update_speaker(f"play {audio}")
            snapshot = state.snapshot()
            self.assertTrue(all(item["received"] for item in snapshot["channels"].values()))
            self.assertEqual(snapshot["expression"]["name"], "face.png")
            self.assertEqual(snapshot["expression"]["type"], "image")
            self.assertEqual(snapshot["audio"]["name"], "voice.mp3")

    def test_snapshot_falls_back_to_fresh_agent_targets_when_ros_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            raw_targets = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.3]
            expected = [
                simulation.clamp(value, simulation.JOINT_LIMITS[name])
                for name, value in zip(simulation.JOINT_NAMES, raw_targets)
            ]
            state.update_agent(
                None,
                None,
                {
                    "hardware_enabled": True,
                    "targets": {
                        "raw_joints_rad": dict(zip(simulation.JOINT_NAMES, raw_targets)),
                    },
                },
                None,
                now=10.0,
            )

            snapshot = state.snapshot(now=10.1)
            self.assertEqual(snapshot["target_source"], "agent_api_fallback")
            self.assertEqual(snapshot["targets"], expected)

    def test_safe_mode_uses_agent_targets_without_enabling_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            raw_targets = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.3]
            expected = [
                simulation.clamp(value, simulation.JOINT_LIMITS[name])
                for name, value in zip(simulation.JOINT_NAMES, raw_targets)
            ]
            state.update_agent(
                None, None,
                {"hardware_enabled": False, "targets": {
                    "raw_joints_rad": dict(zip(simulation.JOINT_NAMES, raw_targets)),
                }},
                None, now=10.0,
            )
            snapshot = state.snapshot(now=10.1)
            self.assertEqual(snapshot["target_source"], "agent_api_fallback")
            self.assertEqual(snapshot["targets"], expected)

    def test_ros_watchdog_restarts_receiver_when_agent_is_fresh_but_ros_is_stale(self):
        class FakeReceiver:
            def __init__(self):
                self.restart_count = 0

            def is_alive(self):
                return True

            def restart(self):
                self.restart_count += 1

        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_agent(
                None, None, {"hardware_enabled": True}, None, now=10.0)
            receiver = FakeReceiver()
            watchdog = simulation.RosReceiverWatchdog(
                state, receiver, stale_seconds=3.0, restart_cooldown_seconds=5.0)

            self.assertFalse(watchdog.check(now=12.9))
            state.update_agent(
                None, None, {"hardware_enabled": True}, None, now=13.0)
            self.assertTrue(watchdog.check(now=13.1))
            self.assertEqual(receiver.restart_count, 1)
            self.assertFalse(watchdog.check(now=14.0))
            self.assertEqual(receiver.restart_count, 1)

    def test_ros_watchdog_keeps_receiver_when_simulation_trajectory_is_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_agent(
                None, None, {"hardware_enabled": True}, None, now=10.0)
            state.update_simulation_trajectory(
                simulation.JOINT_NAMES,
                [0.0] * 7,
                [0.0] * 7,
                [0.0] * 7,
                now=13.0,
            )
            state.update_agent(
                None, None, {"hardware_enabled": True}, None, now=13.0)

            self.assertFalse(state.ros_recovery_needed(now=13.1, stale_seconds=3.0))

    def test_snapshot_switches_back_from_agent_fallback_when_ros_recovers(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_agent(
                None,
                None,
                {
                    "hardware_enabled": True,
                    "targets": {
                        "raw_joints_rad": {
                            name: 0.1 for name in simulation.JOINT_NAMES
                        },
                    },
                },
                None,
            )
            self.assertEqual(
                state.snapshot()["target_source"], "agent_api_fallback")

            state.update_body("0.0 0.0 0.0")
            state.update_ears("0.0 0.0 0.0 0.0 0.08")
            self.assertEqual(state.snapshot()["target_source"], "ros2")

    def test_start_script_uses_ros_compatible_system_python(self):
        source = (ROOT / "start.sh").read_text(encoding="utf-8")
        self.assertIn("exec /usr/bin/python3", source)

    def test_lottie_command_supports_spaces_and_separates_asset_from_frame_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            lottie = write_lottie(root / "face animation.json")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))

            state.update_display(f"lottie {lottie} 0")
            first = state.snapshot()["expression"]
            self.assertEqual(first["type"], "lottie")
            self.assertEqual(first["frame"], 0)
            self.assertEqual(first["frame_count"], 3)
            self.assertEqual(first["source_fps"], 25.0)
            self.assertEqual(first["asset_version"], 1)
            self.assertEqual(first["frame_sequence"], 1)

            state.update_display(f"lottie {lottie} 2")
            second = state.snapshot()["expression"]
            self.assertEqual(second["frame"], 2)
            self.assertEqual(second["asset_version"], first["asset_version"])
            self.assertEqual(second["url"], first["url"])
            self.assertEqual(second["frame_sequence"], 2)

            state.update_display("clear")
            cleared = state.snapshot()["expression"]
            self.assertFalse(cleared["active"])
            self.assertEqual(cleared["asset_version"], 2)
            self.assertEqual(cleared["frame_sequence"], 3)

    def test_shared_lottie_root_nonzero_ip_and_source_switch_use_absolute_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            action_root = workspace / "动作集"
            action_root.mkdir()
            shared_root = workspace / simulation.SHARED_LOTTIE_DIRECTORY
            first_dir = shared_root / "1. 常态"
            second_dir = shared_root / "2. 认真"
            first_dir.mkdir(parents=True)
            second_dir.mkdir(parents=True)
            first = write_lottie(first_dir / "first face.json", ip=10, op=13)
            second = write_lottie(second_dir / "second face.json", ip=20, op=23)
            outside = write_lottie(workspace / "outside.json", ip=30, op=33)
            state = simulation.SimulationState(
                action_root,
                simulation.HostAudioPlayer(False),
            )

            state.update_display(f"lottie {first} 10")
            initial = state.snapshot()["expression"]
            self.assertTrue(initial["active"])
            self.assertEqual(initial["frame"], 10)
            self.assertEqual(initial["in_point"], 10)
            self.assertEqual(initial["out_point"], 13)
            self.assertEqual(initial["frame_count"], 3)
            self.assertEqual(initial["asset_version"], 1)

            state.update_display(f"lottie {first} 12")
            advanced = state.snapshot()["expression"]
            self.assertEqual(advanced["frame"], 12)
            self.assertEqual(advanced["asset_version"], 1)
            self.assertEqual(advanced["frame_sequence"], 2)

            state.update_display(f"lottie {second} 21")
            switched = state.snapshot()["expression"]
            self.assertEqual(switched["name"], "second face.json")
            self.assertEqual(switched["frame"], 21)
            self.assertEqual(switched["in_point"], 20)
            self.assertEqual(switched["out_point"], 23)
            self.assertEqual(switched["asset_version"], 2)
            self.assertNotEqual(switched["url"], initial["url"])

            for payload in (
                f"lottie {first} 9",
                f"lottie {first} 13",
                f"lottie {outside} 30",
            ):
                state.update_display(payload)
                rejected = state.snapshot()
                self.assertEqual(rejected["expression"]["name"], "second face.json")
                self.assertIsNotNone(rejected["channels"]["display"]["error"])

    def test_lottie_command_rejects_bad_json_external_assets_and_invalid_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            malformed = root / "bad.json"
            malformed.write_text("{", encoding="utf-8")
            external = write_lottie(root / "external.json",
                                     assets=[{"id": "image_0", "u": "images/", "p": "face.png"}])
            valid = write_lottie(root / "valid.json")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))

            for payload in (
                f"lottie {malformed} 0",
                f"lottie {external} 0",
                f"lottie {valid} -1",
                f"lottie {valid} 3",
                f"lottie {valid} 1.5",
            ):
                state.update_display(payload)
                snapshot = state.snapshot()
                self.assertFalse(snapshot["expression"]["active"])
                self.assertIsNotNone(snapshot["channels"]["display"]["error"])

    def test_expression_http_uses_safe_content_type_for_lottie_and_png(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            web_root = root / "web"
            web_root.mkdir()
            (web_root / "index.html").write_text("ok", encoding="utf-8")
            lottie = write_lottie(root / "face.json")
            png = root / "face.png"
            png.write_bytes(b"png")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:1")
            handler = partial(simulation.SimulationHandler, directory=str(web_root))
            httpd = simulation.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.context = context
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{httpd.server_port}"
            try:
                state.update_display(f"lottie {lottie} 1")
                with urlopen(f"{base_url}/api/expression", timeout=1.0) as response:
                    self.assertEqual(response.headers.get_content_type(), "application/json")
                    self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                    self.assertEqual(response.read(), lottie.read_bytes())

                state.update_display(f"image {png}")
                with urlopen(f"{base_url}/api/expression", timeout=1.0) as response:
                    self.assertEqual(response.headers.get_content_type(), "image/png")
                    self.assertEqual(response.read(), b"png")
            finally:
                context.stop()
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=1.0)

    def test_actions_endpoint_proxies_the_agent_playable_catalog(self):
        class AgentHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                payload = json.dumps({
                    "actions": {"M1U0I0E0": {"playable": True}},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text("ok", encoding="utf-8")
            upstream = simulation.ThreadingHTTPServer(("127.0.0.1", 0), AgentHandler)
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            context = simulation.WebContext(
                state, f"http://127.0.0.1:{upstream.server_port}"
            )
            handler = partial(simulation.SimulationHandler, directory=str(root))
            httpd = simulation.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.context = context
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(
                    f"http://127.0.0.1:{httpd.server_port}/api/actions", timeout=1.0
                ) as response:
                    self.assertEqual(json.load(response), {
                        "actions": {"M1U0I0E0": {"playable": True}},
                    })
            finally:
                context.stop()
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=1.0)
                upstream.shutdown(); upstream.server_close()
                upstream_thread.join(timeout=1.0)

    def test_action_override_endpoint_forwards_manual_selection_to_agent(self):
        received = []

        class AgentHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                received.append(json.loads(self.rfile.read(length)))
                payload = json.dumps({
                    "ok": True, "mode": "manual", "action_code": "M2U0I0E0",
                }).encode()
                self.send_response(202)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text("ok", encoding="utf-8")
            upstream = simulation.ThreadingHTTPServer(("127.0.0.1", 0), AgentHandler)
            upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            context = simulation.WebContext(
                state, f"http://127.0.0.1:{upstream.server_port}"
            )
            handler = partial(simulation.SimulationHandler, directory=str(root))
            httpd = simulation.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.context = context
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                body = json.dumps({"action_code": "M2U0I0E0"}).encode()
                request = Request(
                    f"http://127.0.0.1:{httpd.server_port}/api/action-override",
                    data=body,
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=1.0) as response:
                    self.assertEqual(response.status, 202)
                    self.assertEqual(json.load(response)["mode"], "manual")
                self.assertEqual(received, [{"action_code": "M2U0I0E0"}])
            finally:
                context.stop()
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=1.0)
                upstream.shutdown(); upstream.server_close()
                upstream_thread.join(timeout=1.0)

    def test_isaac_neutral_endpoint_enters_and_releases_calibration_hold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text("ok", encoding="utf-8")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:1")
            handler = partial(simulation.SimulationHandler, directory=str(root))
            httpd = simulation.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.context = context
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                for active in (True, False):
                    request = Request(
                        f"http://127.0.0.1:{httpd.server_port}/api/isaac-neutral",
                        data=json.dumps({"active": active}).encode(),
                        method="POST",
                        headers={"Content-Type": "application/json"},
                    )
                    with urlopen(request, timeout=1.0) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(json.load(response), {
                            "ok": True,
                            "neutral_override": active,
                        })
                    self.assertEqual(state.isaac_neutral_override, active)
            finally:
                context.stop()
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=1.0)

    def test_touch_input_supports_front_back_and_deadman_release(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            state.update_touch_input({"active": True, "area": "head_top"}, now=10.0)
            front = state.physical_input_payload(now=10.2)
            self.assertTrue(front["touch"]["detected"])
            self.assertEqual(front["touch"]["area"], "head_top")
            self.assertEqual(front["touch"]["duration_ms"], 199)
            self.assertEqual(front["imu"], [0.0] * 6)

            state.update_touch_input({"active": True, "area": "head_back_left"}, now=10.25)
            back = state.physical_input_payload(now=10.3)
            self.assertTrue(back["touch"]["detected"])
            self.assertEqual(back["touch"]["area"], "head_back_left")
            self.assertEqual(back["touch"]["force"], 0.0)
            expired = state.physical_input_payload(now=10.8)
            self.assertFalse(expired["touch"]["detected"])
            self.assertEqual(expired["touch"]["area"], "none")

    def test_touch_input_rejects_unknown_area(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "left"})

    def test_force_is_limited_to_belly(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "hand_left", "force": 0.5})
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "head_top", "force": 0.5})
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "head_back_right", "force": 0.5})
            state.update_touch_input({"active": True, "area": "belly", "force": 0.5})
            self.assertEqual(state.physical_input_payload()["touch"]["force"], 0.5)

    def test_vision_relay_cache_is_shared_and_wakes_stream_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:8878")
            context.update_vision(
                b"jpeg-frame", "123.456", None, sequence="7", stale=False
            )
            self.assertEqual(context.vision_snapshot(), (b"jpeg-frame", "123.456", None))
            sequence, age, stale = context.vision_metadata()
            self.assertEqual(sequence, "7")
            self.assertIsNotNone(age)
            self.assertFalse(stale)
            self.assertEqual(context.wait_vision(None, timeout=0.01)[:2],
                             (b"jpeg-frame", "123.456"))

    def test_isaac_controller_status_exposes_ik_error_and_link_poses(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            state.update_isaac_link_poses(json.dumps({
                "stamp": 1.0,
                "links": {"base_link": {"p": [0, 0, 0], "q": [0, 0, 0, 1]}},
                "controller": {
                    "mode": "agent_animation",
                    "sequence": 9,
                    "closure_m": 1.0e-7,
                    "error": "ik_rejected: unreachable",
                },
            }))
            robot = state.snapshot()["robot_state"]
            self.assertEqual(robot["controller"]["sequence"], 9)
            self.assertEqual(robot["error"], "ik_rejected: unreachable")
            self.assertIn("base_link", robot["link_poses"])

    def test_isaac_status_remains_fresh_without_web_link_pose_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            state.update_isaac_link_poses(json.dumps({
                "stamp": 1.0,
                "links": {},
                "controller": {"mode": "agent_animation", "sequence": 12, "error": None},
            }))
            robot = state.snapshot()["robot_state"]
            self.assertTrue(robot["fresh"])
            self.assertEqual(robot["link_poses"], {})
            self.assertEqual(robot["controller"]["sequence"], 12)

    def test_runtime_source_does_not_reference_old_project(self):
        sources = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py"))
        self.assertNotIn("Bangboo_Rule_Based_Agent-Head_with_sim", sources)


if __name__ == "__main__":
    unittest.main()
