from __future__ import annotations

from functools import partial
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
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

    def test_expression_and_audio_paths_cannot_escape_action_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "face.png").write_bytes(b"png")
            (root / "voice.mp3").write_bytes(b"mp3")
            self.assertEqual(simulation.resolve_asset(root, str(root / "face.png"), ".png"), root / "face.png")
            moved = f"/home/another-machine/project/{root.name}/voice.mp3"
            self.assertEqual(
                simulation.resolve_asset(root, moved, ".mp3"),
                root / "voice.mp3",
            )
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
            state.update_gaze("gaze 8 -4 8 -4")
            state.update_speaker(f"play {audio}")
            snapshot = state.snapshot()
            self.assertTrue(all(item["received"] for item in snapshot["channels"].values()))
            self.assertEqual(snapshot["expression"]["name"], "face.png")
            self.assertEqual(snapshot["expression"]["type"], "image")
            self.assertEqual(
                snapshot["expression"]["gaze"],
                {
                    "left_x": 8.0,
                    "left_y": -4.0,
                    "right_x": 8.0,
                    "right_y": -4.0,
                    "sequence": 1,
                },
            )
            self.assertEqual(snapshot["audio"]["name"], "voice.mp3")

    def test_gaze_command_clamps_each_eye_axis_and_rejects_invalid_payloads(self):
        self.assertEqual(
            simulation.gaze_from_command("gaze 60 -30 -70 28"),
            {
                "left_x": 48.0,
                "left_y": -22.0,
                "right_x": -48.0,
                "right_y": 22.0,
            },
        )
        for payload in (
            "8 -4 8 -4",
            "look 8 -4 8 -4",
            "gaze 1 2 3",
            "gaze 1 2 3 4 5",
            "gaze nan 0 0 0",
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    simulation.gaze_from_command(payload)

    def test_invalid_gaze_does_not_replace_last_valid_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_gaze("gaze 9 -3 7 2")
            state.update_gaze("gaze bad 0 0 0")
            snapshot = state.snapshot()
            self.assertEqual(snapshot["expression"]["gaze"]["left_x"], 0.0)
            self.assertEqual(snapshot["expression"]["gaze"]["right_y"], 0.0)
            self.assertEqual(state.expression_gaze["left_x"], 9.0)
            self.assertEqual(state.expression_gaze["right_y"], 2.0)
            self.assertEqual(snapshot["expression"]["gaze"]["sequence"], 1)
            self.assertEqual(snapshot["channels"]["gaze"]["count"], 2)
            self.assertIsNotNone(snapshot["channels"]["gaze"]["error"])

    def test_stale_gaze_returns_to_center_without_losing_channel_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(
                Path(directory), simulation.HostAudioPlayer(False))
            state.update_gaze("gaze 18 -7 18 -7")
            received_at = state.channels["gaze"]["monotonic_at"]

            fresh = state.snapshot(now=received_at + 0.1)
            self.assertTrue(fresh["channels"]["gaze"]["fresh"])
            self.assertEqual(fresh["expression"]["gaze"]["left_x"], 18.0)

            stale = state.snapshot(
                now=received_at + simulation.GAZE_FRESH_SECONDS + 0.001)
            self.assertFalse(stale["channels"]["gaze"]["fresh"])
            self.assertEqual(
                stale["expression"]["gaze"],
                {
                    "left_x": 0.0,
                    "left_y": 0.0,
                    "right_x": 0.0,
                    "right_y": 0.0,
                    "sequence": 1,
                },
            )
            self.assertEqual(stale["channels"]["gaze"]["payload"],
                             "gaze 18 -7 18 -7")
            self.assertEqual(stale["channels"]["gaze"]["count"], 1)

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

    def test_vision_relay_cache_exposes_latest_single_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:8878")
            context.update_vision(
                b"jpeg-frame", "123.456", None, sequence="7", stale=False
            )
            self.assertEqual(context.vision_snapshot(), (b"jpeg-frame", "123.456", None))

    def test_runtime_source_does_not_reference_old_project(self):
        sources = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py"))
        self.assertNotIn("Bangboo_Rule_Based_Agent-Head_with_sim", sources)


if __name__ == "__main__":
    unittest.main()
