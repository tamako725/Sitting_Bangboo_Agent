from __future__ import annotations

from functools import partial
import importlib.util
import io
import json
import math
from email.message import Message
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen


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
    def test_gaze_command_is_clamped_and_exposed_to_expression_page(self):
        self.assertEqual(
            simulation.gaze_from_command("gaze 60 -30 -70 28"),
            {
                "left_x": 48.0,
                "left_y": -22.0,
                "right_x": -48.0,
                "right_y": 22.0,
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            state.update_gaze("gaze 8 -4 8 -4")
            received_at = state.channels["gaze"]["monotonic_at"]
            fresh = state.snapshot(now=received_at + 0.1)
            self.assertEqual(fresh["expression"]["gaze"]["left_x"], 8.0)
            stale = state.snapshot(
                now=received_at + simulation.GAZE_FRESH_SECONDS + 0.001
            )
            self.assertEqual(stale["expression"]["gaze"]["left_x"], 0.0)

    class FakeHttpResponse(io.BytesIO):
        def __init__(self, payload: bytes, headers: dict[str, str]):
            super().__init__(payload)
            self.headers = Message()
            for name, value in headers.items():
                self.headers[name] = value

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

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
        self.assertAlmostEqual(model["roll_link"], 0.2)
        self.assertAlmostEqual(model["pitch_link"], -0.1)

    def test_ear_degree_order_and_signs_match_agent_contract(self):
        physical, model, transition = simulation.ears_to_model("10 -20 19.775391 30 0.08")
        self.assertEqual(physical["right_roll"], 19.775391)
        self.assertAlmostEqual(model["leftear_roll_link"], math.radians(10))
        self.assertAlmostEqual(model["leftear_pitch_link"], math.radians(20))
        self.assertAlmostEqual(model["rightear_roll_link"], math.radians(19.775391))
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

    def test_state_accepts_all_output_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            face = root / "face.png"; face.write_bytes(b"png")
            audio = root / "voice.mp3"; audio.write_bytes(b"mp3")
            state = simulation.SimulationState(root, simulation.HostAudioPlayer(False))
            state.update_body("0.1 0.2 0.3")
            state.update_ears("1 2 3 4 0.08")
            state.update_display(f"image {face}")
            state.update_gaze("gaze 0 0 0 0")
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
            expected = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.3]
            state.update_agent(
                None,
                None,
                {
                    "hardware_enabled": True,
                    "targets": {
                        "raw_joints_rad": dict(zip(simulation.JOINT_NAMES, expected)),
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
            expected = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.3]
            state.update_agent(
                None, None,
                {"hardware_enabled": False, "targets": {
                    "raw_joints_rad": dict(zip(simulation.JOINT_NAMES, expected)),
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

    def test_start_script_ignores_runtime_python_bytecode_for_build_freshness(self):
        source = (ROOT / "start.sh").read_text(encoding="utf-8")
        self.assertIn("-name '__pycache__' -prune", source)
        self.assertIn("! -name '*.pyc'", source)
        self.assertIn("! -name '*.pyo'", source)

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
            self.assertEqual(cleared["clear_count"], 1)
            history = state.expression_history()
            self.assertEqual(
                [item["command"] for item in history["display_events"]],
                ["lottie", "clear"],
            )
            self.assertEqual(history["asset_switch_count"], 1)

    def test_expression_browser_diagnostics_are_retained_for_live_debugging(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            sequence = state.record_expression_diagnostic({
                "event": "black_frame_rejected",
                "client_time": "2026-08-14T12:00:00.000Z",
                "performance_ms": 1234,
                "details": {"asset_key": "lottie:7", "rejectedFrames": 1},
            })
            self.assertEqual(sequence, 1)
            history = state.expression_history(since_browser=0)
            self.assertEqual(
                history["browser_diagnostics"][0]["event"],
                "black_frame_rejected",
            )
            self.assertEqual(history["latest_browser_sequence"], 1)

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
                lottie_version = state.snapshot()["expression"]["asset_version"]
                with urlopen(f"{base_url}/api/expression", timeout=1.0) as response:
                    self.assertEqual(response.headers.get_content_type(), "application/json")
                    self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                    self.assertEqual(response.read(), lottie.read_bytes())

                state.update_display(f"image {png}")
                with urlopen(f"{base_url}/api/expression", timeout=1.0) as response:
                    self.assertEqual(response.headers.get_content_type(), "image/png")
                    self.assertEqual(response.read(), b"png")

                # A client that observed the previous state may request it
                # after the Agent has already switched resources. The version
                # URL must stay valid long enough to avoid a black frame.
                state.update_display("clear")
                with urlopen(
                    f"{base_url}/api/expression?v={lottie_version}", timeout=1.0
                ) as response:
                    self.assertEqual(response.headers.get_content_type(), "application/json")
                    self.assertEqual(response.read(), lottie.read_bytes())
            finally:
                context.stop()
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=1.0)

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

    def test_touch_input_changes_from_stroke_to_hold_after_800ms(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False)
            )
            state.update_touch_input(
                {"active": True, "area": "cheek_left"}, now=10.0
            )
            state.update_touch_input(
                {"active": True, "area": "cheek_left"}, now=10.79
            )
            stroke = state.physical_input_payload(now=10.79)
            self.assertEqual(stroke["touch"]["type"], "stroke")
            self.assertLess(stroke["touch"]["duration_ms"], 800)

            state.update_touch_input(
                {"active": True, "area": "cheek_left"}, now=10.81
            )
            held = state.physical_input_payload(now=10.81)
            self.assertEqual(held["touch"]["type"], "hold")
            self.assertGreaterEqual(held["touch"]["duration_ms"], 800)

            state.update_touch_input({"active": False}, now=10.82)
            released = state.physical_input_payload(now=10.82)
            self.assertEqual(released["touch"]["type"], "none")
            self.assertEqual(released["touch"]["duration_ms"], 0)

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

    def test_vision_poller_prefers_and_parses_upstream_mjpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            context = simulation.WebContext(
                state, "http://127.0.0.1:8878", "http://192.168.50.1:8878")
            body = (
                b"--orin-frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: 6\r\n"
                b"X-Bangboo-Captured-At: 123.5\r\n"
                b"X-Bangboo-Frame-Sequence: 9\r\n\r\n"
                b"jpeg-9\r\n"
                b"--orin-frame--\r\n"
            )
            response = self.FakeHttpResponse(
                body,
                {"Content-Type": "multipart/x-mixed-replace; boundary=orin-frame"},
            )
            poller = simulation.AgentVisionPoller(context, context.vision_api)
            with patch.object(simulation, "urlopen", return_value=response):
                with self.assertRaisesRegex(ConnectionError, "finished"):
                    poller._consume_stream()
            self.assertEqual(context.vision_snapshot()[0], b"jpeg-9")
            status = context.vision_status()
            self.assertEqual(status["source"], "mjpeg_stream")
            self.assertEqual(status["sequence"], "9")
            self.assertEqual(status["upstream"], "http://192.168.50.1:8878")
            self.assertTrue(status["fresh"])

    def test_vision_poller_falls_back_to_single_jpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            context = simulation.WebContext(
                state, "http://127.0.0.1:8878", "http://192.168.50.1:8878")
            response = self.FakeHttpResponse(
                b"fallback-jpeg",
                {
                    "Content-Type": "image/jpeg",
                    "X-Bangboo-Captured-At": "124.5",
                    "X-Bangboo-Frame-Sequence": "10",
                },
            )
            poller = simulation.AgentVisionPoller(context, context.vision_api)
            with patch.object(simulation, "urlopen", return_value=response):
                poller._fetch_frame()
            self.assertEqual(context.vision_snapshot()[0], b"fallback-jpeg")
            self.assertEqual(context.vision_status()["source"], "jpeg_frame")

    def test_vision_api_cli_is_independent_from_agent_api(self):
        parser = simulation.build_parser()
        args = parser.parse_args([
            "--web-root", "/tmp/web",
            "--action-root", "/tmp/actions",
            "--agent-api", "http://127.0.0.1:8878",
            "--vision-api", "http://192.168.50.1:8878",
        ])
        self.assertEqual(args.agent_api, "http://127.0.0.1:8878")
        self.assertEqual(args.vision_api, "http://192.168.50.1:8878")

    def test_runtime_source_does_not_reference_old_project(self):
        sources = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py"))
        self.assertNotIn("Bangboo_Rule_Based_Agent-Head_with_sim", sources)


if __name__ == "__main__":
    unittest.main()
