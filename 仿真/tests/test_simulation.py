from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("simulation_server", ROOT / "src" / "simulation_server.py")
simulation = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(simulation)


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
            self.assertEqual(snapshot["audio"]["name"], "voice.mp3")

    def test_touch_input_supports_front_back_and_deadman_release(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            state.update_touch_input({"active": True, "area": "head_front"}, now=10.0)
            front = state.physical_input_payload(now=10.2)
            self.assertTrue(front["touch"]["detected"])
            self.assertEqual(front["touch"]["area"], "head_front")
            self.assertEqual(front["touch"]["duration_ms"], 199)
            self.assertEqual(front["imu"], [0.0] * 6)

            state.update_touch_input({"active": True, "area": "head_back", "force": 0.7}, now=10.25)
            back = state.physical_input_payload(now=10.3)
            self.assertTrue(back["touch"]["detected"])
            self.assertEqual(back["touch"]["area"], "head_back")
            self.assertEqual(back["touch"]["force"], 0.7)
            expired = state.physical_input_payload(now=10.8)
            self.assertFalse(expired["touch"]["detected"])
            self.assertEqual(expired["touch"]["area"], "none")

    def test_touch_input_rejects_unknown_area(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "left"})

    def test_force_is_limited_to_top_back_head_and_belly(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            with self.assertRaises(ValueError):
                state.update_touch_input({"active": True, "area": "hand_left", "force": 0.5})
            state.update_touch_input({"active": True, "area": "belly", "force": 0.5})
            self.assertEqual(state.physical_input_payload()["touch"]["force"], 0.5)

    def test_vision_relay_cache_is_shared_and_wakes_stream_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            state = simulation.SimulationState(Path(directory), simulation.HostAudioPlayer(False))
            context = simulation.WebContext(state, "http://127.0.0.1:8878")
            context.update_vision(b"jpeg-frame", "123.456", None)
            self.assertEqual(context.vision_snapshot(), (b"jpeg-frame", "123.456", None))
            self.assertEqual(context.wait_vision(None, timeout=0.01)[:2],
                             (b"jpeg-frame", "123.456"))

    def test_runtime_source_does_not_reference_old_project(self):
        sources = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py"))
        self.assertNotIn("Bangboo_Rule_Based_Agent-Head_with_sim", sources)


if __name__ == "__main__":
    unittest.main()
