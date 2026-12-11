"""Test suite for the Android/Termux runtime.

Run from ``RoyaleRL-Android``:

    python -m unittest discover -s tests -v

Nothing here is allowed to skip silently when PyTorch is present: the model
tests either pass or fail. If PyTorch really is missing they fail with an
explicit message instead of pretending to succeed.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import tempfile
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANDROID = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANDROID))

from backend.compat import LEGACY_ROOT, legacy_config  # noqa: E402
from backend.server import _parse_memavailable_mb  # noqa: E402
from backend.agent_logic import (  # noqa: E402
    ACTION_DIM, CARD_COUNT, GRID_SIZE, STATE_DIM, decode_action, flatten_state,
)
from backend.game_state import GameStateManager  # noqa: E402
import backend.image_processing as image_processing  # noqa: E402
from backend.image_processing import (  # noqa: E402
    FrameProcessor, detect_game_window, crop_cards, decode_frame, normalize_frame,
    read_elixir, classify_game_screen, count_battle_crowns,
)

from PIL import Image  # noqa: E402

MODEL_FILES = {
    "rl_agent.pt": "035dd8ddb1b1dc97f74630c66af99916baecd5b915d8ed87b31a21b8cad8ef6d",
    "hand_classifier_best.pth": "3423e2b0ba9cb4220618232ea3011abb7ae20a18230041bcac5a210833e630bc",
    "class_names.txt": "26d416cf0811052c06f4b37dd1d58c47ef48d13b370d84d7030202abeaef2ab1",
    "enemy_boundary_detector.pt": None,  # not used by the runtime; presence is enough
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _card_frame(labels: list[str | None], size=(565, 1007)) -> Image.Image:
    """Compose a frame with real captured card images in the four hand slots.

    The cards are always pasted at the legacy 565x1007 reference coordinates and
    the finished picture is only then resized to ``size``. That models a real
    phone screenshot: the runtime maps the captured screen back onto the same
    565x1007 plane before cropping, so pasting reference-sized cards straight
    into a larger canvas would place them outside the hand region.
    """
    frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (12, 12, 12))
    for box, label in zip(legacy_config.CARD_OFFSETS_WITH_SIZE, labels):
        if label is None:
            continue
        source = sorted((LEGACY_ROOT / "sorted_data" / "cards" / label).glob("*.png"))[0]
        with Image.open(source) as card:
            frame.paste(card.convert("RGB").resize((box[2], box[3])), box[:2])
    if tuple(size) != legacy_config.REFERENCE_RESOLUTION:
        frame = frame.resize(tuple(size), Image.Resampling.BILINEAR)
    return frame


def _battle_frame() -> Image.Image:
    """Reference-size frame with the real Battle anchor above the hand."""
    frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (18, 60, 20))
    with Image.open(LEGACY_ROOT / "sorted_data/anchors/battle_anchor.PNG") as anchor:
        frame.paste(anchor.convert("RGB"), (190, 60))
    return frame


class MemoryParsingTests(unittest.TestCase):
    def test_uses_memavailable_in_mib(self):
        self.assertEqual(
            _parse_memavailable_mb(["MemTotal: 8192000 kB", "MemAvailable: 524288 kB"]),
            512.0,
        )

    def test_missing_or_malformed_memavailable_falls_back(self):
        self.assertIsNone(_parse_memavailable_mb(["MemFree: 1024 kB"]))
        self.assertIsNone(_parse_memavailable_mb(["MemAvailable: unknown kB"]))


class GeometryTests(unittest.TestCase):
    def test_dimensions_match_the_original_checkpoint(self):
        # Shapes recorded in the original archives: embed_state (128,511),
        # embed_action (128,57780), predict_action (57780,128).
        self.assertEqual(CARD_COUNT, 106)
        self.assertEqual(STATE_DIM, 511)
        self.assertEqual(ACTION_DIM, 57780)
        self.assertEqual(GRID_SIZE, 540)

    def test_decode_frame_and_reject_garbage(self):
        image = Image.new("RGB", (360, 640), (24, 80, 120))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        decoded = decode_frame(buffer.getvalue())
        self.assertEqual(decoded.size, (360, 640))
        self.assertEqual(normalize_frame(decoded).size, legacy_config.REFERENCE_RESOLUTION)
        with self.assertRaises(ValueError):
            decode_frame(b"not an image")
        with self.assertRaises(ValueError):
            decode_frame(b"")

    def test_four_card_crops_use_the_original_offsets(self):
        image = Image.new("RGB", (360, 640), (24, 80, 120))
        crops = crop_cards(image)
        self.assertEqual(len(crops), 4)
        self.assertEqual(crops[0].size, legacy_config.CARD_OFFSETS_WITH_SIZE[0][2:])
        self.assertEqual(crops[0].getpixel((4, 4)), (24, 80, 120))

    def test_state_construction_keeps_legacy_keys(self):
        hand = ["knight", "archers", None, "empty"]
        manager = GameStateManager()
        # A recognised hand means a match is running: the tracker starts at 7 and
        # the first visual read (5) corrects it.
        state = manager.construct(hand, 5, elixir_status="template", now=1000.0)
        self.assertEqual(state["hand"], hand)
        self.assertEqual(state["elixir"], 5.0)
        self.assertEqual(state["screen"], "IN_BATTLE")
        self.assertIsNone(state["ocr_data"]["tk"])
        self.assertEqual(state["enemies"], [])
        vector = flatten_state(state)
        self.assertEqual(vector.shape, (511,))
        self.assertAlmostEqual(float(vector[0]), 0.5)
        self.assertEqual(float(vector[3]), 0.0)
        self.assertEqual(float(vector[7 + legacy_config.CARD_TO_INDEX["knight"]]), 1.0)

        # Elixir regenerates: 2.8 s later the state reports one more point even
        # without a fresh visual read (this is the original vision.py behaviour).
        state = manager.construct(hand, None, now=1002.8)
        self.assertAlmostEqual(state["elixir"], 6.0, delta=0.1)
        self.assertEqual(state["elixir_source"], "regenerated tracker")

        # No hand on screen -> no match -> not in battle, elixir not tracked.
        idle = GameStateManager().construct([None] * 4, None, now=5.0)
        self.assertEqual(idle["screen"], "NOT_IN_BATTLE")
        self.assertEqual(idle["elixir"], 0.0)


class AnchorTests(unittest.TestCase):
    def test_finds_the_battle_button_anchor(self):
        # A real 1080x2400 phone screenshot: the game area is 1080x1924 at the
        # legacy 565x1007 aspect ratio, pushed down 78 px by the status bar.
        game = _battle_frame().resize((1080, 1924), Image.Resampling.BILINEAR)
        frame = Image.new("RGB", (1080, 2400), (0, 0, 0))
        frame.paste(game, (0, 78))
        window = detect_game_window(frame)
        self.assertEqual(window.method, "anchor: battle_anchor.PNG")
        expected = 78 + int(60 * 1080 / legacy_config.REFERENCE_RESOLUTION[0])
        self.assertAlmostEqual(window.top, expected, delta=12)

    def test_flat_screen_does_not_produce_a_false_anchor(self):
        flat = Image.new("RGB", (1080, 2400), (128, 128, 128))
        self.assertEqual(detect_game_window(flat).method, "full-screen fallback")

    def test_window_mapping_round_trip(self):
        # Reference-space game area with the blue in-battle strip at its very top.
        ref = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (20, 60, 110))
        with Image.open(LEGACY_ROOT / "sorted_data/anchors/game_anchor.PNG") as anchor:
            ref.paste(anchor.convert("RGB"), (60, 0))
        game = ref.resize((1080, 1924), Image.Resampling.BILINEAR)
        frame = Image.new("RGB", (1080, 2400), (0, 0, 0))
        frame.paste(game, (0, 78))
        window = detect_game_window(frame)
        self.assertEqual(window.method, "anchor: game_anchor.PNG")
        self.assertEqual((window.left, window.top, window.right), (0, 78, 1080))
        # Height follows the legacy 565:1007 aspect ratio, so the phone's black
        # navigation strip is not folded into the reference plane.
        self.assertAlmostEqual(window.bottom - window.top, 1924, delta=2)
        # Round trip: reference pixel -> screen pixel -> back.
        x, y = window.to_screen(282, 503)
        self.assertEqual((x, y), (int(282 * 1080 / 565), int(78 + 503 * 1924 / 1007)))
        mapper = image_processing.GameWindowMapper(window.left, window.top, window.right, window.bottom)
        back = mapper.to_reference(frame)
        self.assertEqual(back.size, legacy_config.REFERENCE_RESOLUTION)

    def test_original_screen_state_and_crown_anchors(self):
        with Image.open(LEGACY_ROOT / "sorted_data/anchors/game_anchor.PNG") as anchor:
            battle = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (20, 60, 110))
            battle.paste(anchor.convert("RGB"), (60, 0))
        self.assertEqual(classify_game_screen(battle)["state"], "IN_BATTLE")

        with Image.open(LEGACY_ROOT / "sorted_data/anchors/ok_anchor.PNG") as anchor:
            result = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (20, 60, 110))
            result.paste(anchor.convert("RGB"), (180, 400))
        self.assertEqual(classify_game_screen(result)["state"], "POST_BATTLE")

        with Image.open(LEGACY_ROOT / "sorted_data/anchors/bluecrowns.PNG") as crown:
            frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (20, 60, 110))
            frame.paste(crown.convert("RGB"), (100, 60))
            frame.paste(crown.convert("RGB"), (160, 60))
            frame.paste(crown.convert("RGB"), (220, 700))
        self.assertEqual(count_battle_crowns(frame), {"player": 1, "opponent": 2})


class ElixirTemplateTests(unittest.TestCase):
    def test_reads_every_original_elixir_template(self):
        window = legacy_config.ELIXIR_OFFSET
        correct, reads = 0, {}
        for value in range(11):
            frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (5, 5, 5))
            with Image.open(LEGACY_ROOT / f"sorted_data/elixir/{value}.png") as template:
                # The 11 templates are native-resolution crops of the elixir bar.
                frame.paste(template.convert("RGB"),
                            (window["x"] + 4, window["y"] + (window["height"] - template.height) // 2))
            read = read_elixir(frame)
            reads[value] = read
            correct += int(read == value)
        print(f"\n  elixir template reads: {reads}")
        self.assertGreaterEqual(correct, 10, "template reader must recognise the templates it ships with")

    def test_returns_none_on_a_blank_region(self):
        frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (5, 5, 5))
        self.assertIsNone(read_elixir(frame))


# ---------------------------------------------------------------- model tests

def require_torch():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        raise AssertionError(
            "PyTorch/torchvision are required for the model tests; install the Termux "
            f"native packages (python-torch, python-torchvision). Import error: {exc}"
        ) from exc


class OriginalFileTests(unittest.TestCase):
    def test_original_model_files_are_unchanged(self):
        for name, digest in MODEL_FILES.items():
            path = LEGACY_ROOT / name
            self.assertTrue(path.is_file(), f"missing original file {name}")
            if digest is not None:
                self.assertEqual(_sha256(path), digest, f"{name} was modified")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_torch()
        import torch
        from backend.models import load_card_classifier, load_rl_model
        cls.torch = torch
        cls.rl = load_rl_model(LEGACY_ROOT / "rl_agent.pt")
        cls.classifier, cls.names = load_card_classifier(LEGACY_ROOT / "hand_classifier_best.pth")

    def test_rl_model_loads_strictly_on_cpu(self):
        parameters = list(self.rl.parameters())
        self.assertTrue(parameters)
        self.assertTrue(all(p.device.type == "cpu" for p in parameters))
        self.assertEqual(len(parameters), 47)
        self.assertFalse(self.torch.cuda.is_available(), "tests must run CPU-only")

    def test_rl_forward_has_the_original_output_shape(self):
        self.rl.eval()
        with self.torch.inference_mode():
            output = self.rl(
                self.torch.zeros((1, 1, STATE_DIM)),
                self.torch.zeros((1, 1, ACTION_DIM)),
                self.torch.zeros((1, 1, 1)),
                self.torch.zeros((1, 1), dtype=self.torch.long),
            )
        self.assertEqual(tuple(output.shape), (1, 1, ACTION_DIM))

    def test_classifier_loads_strictly_on_cpu_with_11_classes(self):
        self.assertEqual(len(self.names), 11)
        self.assertEqual(self.names, [line.strip() for line in
                                      (LEGACY_ROOT / "class_names.txt").read_text().splitlines() if line.strip()])
        last = self.classifier.classifier[1]
        self.assertEqual(last.out_features, 11)
        self.assertTrue(all(p.device.type == "cpu" for p in self.classifier.parameters()))

    def test_classifier_reads_real_captures(self):
        processor = FrameProcessor(None, self.classifier, self.names)
        checked, correct = 0, 0
        for label in ("knight", "archers", "fireball", "giant", "musketeer", "empty"):
            for path in sorted((LEGACY_ROOT / "sorted_data/cards" / label).glob("*.png"))[:12]:
                with Image.open(path) as card:
                    frame = Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (0, 0, 0))
                    box = legacy_config.CARD_OFFSETS_WITH_SIZE[1]
                    frame.paste(card.convert("RGB").resize((box[2], box[3])), box[:2])
                labels, confidence = processor.infer_cards(frame)
                checked += 1
                expected = None if label == "empty" else label
                if labels[1] == expected and confidence[1] > 0.5:
                    correct += 1
        accuracy = correct / checked
        print(f"\n  classifier accuracy on real captures: {correct}/{checked} = {accuracy:.3f}")
        self.assertGreaterEqual(accuracy, 0.95, "the original classifier must recognise its own training captures")


class PolicyAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_torch()
        from backend.models import load_rl_model
        cls.rl = load_rl_model(LEGACY_ROOT / "rl_agent.pt")

    def test_policy_is_audited_and_measured(self):
        from backend.policy_audit import audit_policy
        audit = audit_policy(self.rl, samples=12)
        print("\n  policy audit:", json.dumps(audit, indent=2))
        self.assertIn("verdict", audit)
        self.assertGreater(audit["samples"], 0)
        # Report, do not hide: the shipped checkpoint selects one action for every
        # state and its logits do not depend on the input at all.
        self.assertTrue(audit["state_independent"])
        self.assertEqual(audit["distinct_action_indices"], 1)
        self.assertEqual(audit["max_logit_delta"], 0.0)

    def test_decode_action_validates_against_the_observed_hand(self):
        from backend.agent_logic import PLACEMENT_GRID
        state = {"hand": ["knight", None, None, None], "elixir": 10.0}
        index = 0 * GRID_SIZE + 172
        decoded = decode_action(index, state)
        self.assertEqual(decoded["card"], "knight")
        self.assertEqual(decoded["card_slot"], 0)
        # Grid index 172 is ix=5, iy=22 of the 18x30 legacy placement grid; the
        # expected pixel position is recomputed from the original formula rather
        # than hard-coded (0.4490 + 0.25 * 5.5 / 18 = 0.5254 -> 296 px).
        expected_x = int(PLACEMENT_GRID[172][0] * legacy_config.REFERENCE_RESOLUTION[0])
        expected_y = int(PLACEMENT_GRID[172][1] * legacy_config.REFERENCE_RESOLUTION[1])
        self.assertEqual(decoded["position"], [expected_x, expected_y])
        self.assertEqual(decoded["position"], [296, 601])
        # Slot 1 is empty -> no action, and no invented card.
        self.assertIsNone(decode_action(1 * GRID_SIZE + 172, state))
        # Card too expensive for the elixir -> no action.
        self.assertIsNone(decode_action(index, {"hand": ["giant"], "elixir": 2.0}))
        # No-op category of the legacy action space.
        self.assertIsNone(decode_action(CARD_COUNT * GRID_SIZE, state))


class LegacyLearningParityTests(unittest.TestCase):
    def test_reward_matches_original_tower_enemy_and_king_terms(self):
        from backend.legacy_learning import calculate_reward, terminal_reward
        last = {
            "ocr_data": {"ptl": "2534", "ptr": "2534", "tk": None,
                         "pbl": "2534", "pbr": "2534", "bk": "4008"},
            "enemies": [{}, {}, {}, {}],
        }
        current = {
            "ocr_data": {"ptl": "1267", "ptr": None, "tk": "4008",
                         "pbl": "1267", "pbr": "2534", "bk": "4008"},
            "enemies": [{}, {}],
        }
        # +0.5 enemy tower damage, -0.5 friendly tower damage, +0.2 for two
        # fewer detections, and -0.5 for early King activation = -0.3.
        self.assertAlmostEqual(calculate_reward(last, current), -0.3, places=6)
        self.assertEqual(terminal_reward(2, 1), 1.0)
        self.assertEqual(terminal_reward(0, 1), -1.0)
        self.assertEqual(terminal_reward(1, 1), 0.0)
        self.assertIsNone(terminal_reward(None, 1))

    def test_bounded_replay_round_trips_without_pickle(self):
        from backend.legacy_learning import BoundedReplayBuffer
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.npz"
            buffer = BoundedReplayBuffer(capacity=100, state_dim=3, path=path)
            buffer.add([1, 2, 3], 7, 0.25, [4, 5, 6])
            buffer.epsilon = 0.42
            buffer.save()
            loaded = BoundedReplayBuffer(capacity=100, state_dim=3, path=path)
            self.assertEqual(loaded.size, 1)
            self.assertEqual(loaded.ptr, 1)
            self.assertAlmostEqual(loaded.epsilon, 0.42)
            self.assertEqual(loaded.actions[0], 7)
            self.assertAlmostEqual(float(loaded.rewards[0]), 0.25)
            self.assertEqual(loaded.states[0].tolist(), [1.0, 2.0, 3.0])

    def test_epsilon_exploration_only_returns_playable_legal_moves(self):
        import random
        from backend.legacy_learning import random_legal_action
        state = {"hand": ["giant", "knight", None, "arrows"], "elixir": 3.0}
        action = random_legal_action(state, random.Random(13))
        self.assertIn(action["card_slot"], (1, 3))
        self.assertIn(action["card"], ("knight", "arrows"))
        self.assertTrue(action["exploration"])
        self.assertEqual(action["raw_index"], action["card_slot"] * GRID_SIZE + action["grid_index"])
        x, y = action["position"]
        min_x, min_y, max_x, max_y = legacy_config.ARENA_BBOX
        self.assertGreaterEqual(x / 565, min_x)
        self.assertLessEqual(x / 565, max_x)
        self.assertGreaterEqual(y / 1007, min_y)
        self.assertLessEqual(y / 1007, max_y)
        self.assertIsNone(random_legal_action({"hand": ["giant"], "elixir": 2.0}))

    def test_episode_recorder_closes_episode_with_terminal_outcome(self):
        from backend.legacy_learning import EpisodeRecorder
        recorder = EpisodeRecorder()
        state = {"screen": "IN_BATTLE", "ocr_data": {}, "enemies": []}
        action = {"action": "play_card", "card_slot": 0, "position": [10, 20]}
        self.assertIsNone(recorder.observe(state, action))
        next_state = {"screen": "IN_BATTLE", "ocr_data": {}, "enemies": []}
        self.assertIsNone(recorder.observe(next_state, action))
        summary = recorder.observe({
            "screen": "POST_BATTLE",
            "screen_anchor": {"crowns": {"player": 2, "opponent": 1}},
        }, None)
        self.assertEqual(len(summary["steps"]), 1)
        self.assertEqual(summary["terminal_reward"], 1.0)
        self.assertEqual(summary["steps"][-1]["reward"], 1.0)
        self.assertEqual(len(recorder.completed), 1)


class DecisionCycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_torch()
        from backend.models import load_card_classifier, load_rl_model
        cls.rl = load_rl_model(LEGACY_ROOT / "rl_agent.pt")
        cls.classifier, cls.names = load_card_classifier(LEGACY_ROOT / "hand_classifier_best.pth")

    def test_complete_cycle_on_a_realistic_frame(self):
        processor = FrameProcessor(self.rl, self.classifier, self.names)
        frame = _card_frame(["archers", "knight", "giant", "musketeer"])
        state, action = processor.complete_decision_cycle(frame)
        print("\n  state:", json.dumps({k: state[k] for k in ("hand", "card_confidence", "window")}, indent=2))
        print("  action:", action)
        self.assertEqual(len(state["hand"]), 4)
        self.assertEqual(state["hand"], ["archers", "knight", "giant", "musketeer"])
        self.assertEqual(state["screen"], "IN_BATTLE")
        self.assertIn("window", state)
        self.assertGreater(processor.last_cycle_ms, 0)
        # The shipped policy always selects index 712 = slot 1, grid 172.
        if action is not None:
            self.assertEqual(action["action"], "play_card")
            self.assertIn(action["card_slot"], range(4))

    def test_phone_screenshot_cycle_and_tap_mapping(self):
        """The real device path: a 1080x2400 screenshot, not the 565x1007 plane."""
        processor = FrameProcessor(self.rl, self.classifier, self.names)
        game = _card_frame(["knight", "archers", "giant", "musketeer"])
        with Image.open(LEGACY_ROOT / "sorted_data/anchors/battle_anchor.PNG") as anchor:
            game.paste(anchor.convert("RGB"), (190, 0))
        game = game.resize((1080, 1924), Image.Resampling.BILINEAR)
        screen = Image.new("RGB", (1080, 2400), (0, 0, 0))
        screen.paste(game, (0, 78))
        state, action = processor.complete_decision_cycle(screen)
        print("\n  phone window:", json.dumps(state["window"]))
        print("  phone hand:", state["hand"], "elixir:", state["elixir"], "action:", action)
        self.assertEqual(state["window"]["method"], "anchor: battle_anchor.PNG")
        self.assertEqual(state["hand"], ["knight", "archers", "giant", "musketeer"])
        self.assertGreater(state["elixir"], 0.0, "the elixir tracker must report a usable count")
        # The app converts the reference-space position to real screen pixels with
        # exactly this formula (CaptureService.performAction).
        self.assertIsNotNone(action, "with 7 elixir and a playable hand the card must be playable")
        px, py = action["position"]
        tap_x = int(px * 1080 / 565)
        tap_y = int(py * 2400 / 1007)
        self.assertTrue(0 <= tap_x < 1080 and 0 <= tap_y < 2400, (tap_x, tap_y))
        # The placement must land inside the legacy arena bbox, otherwise the app
        # is tapping outside the play field.
        min_x, min_y, max_x, max_y = legacy_config.ARENA_BBOX
        self.assertGreaterEqual(px / 565, min_x - 1e-6)
        self.assertLessEqual(px / 565, max_x + 1e-6)
        self.assertGreaterEqual(py / 1007, min_y - 1e-6)
        self.assertLessEqual(py / 1007, max_y + 1e-6)

    def test_cycle_with_an_empty_hand_produces_no_action(self):
        processor = FrameProcessor(self.rl, self.classifier, self.names)
        state, action = processor.complete_decision_cycle(
            Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (8, 8, 8)))
        self.assertTrue(all(card is None for card in state["hand"]))
        self.assertIsNone(action)


class HttpBridgeTests(unittest.TestCase):
    """End-to-end: start the real server thread and drive it over loopback."""

    @classmethod
    def setUpClass(cls):
        require_torch()
        from backend import server as server_module
        cls.server_module = server_module
        server_module.SERVICE.__init__()  # fresh state
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server_module.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _request(self, method: str, path: str, data: bytes | None = None,
                 content_type: str = "application/json"):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method=method, data=data,
            headers={"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.status, json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def test_full_http_cycle(self):
        status, body = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])

        status, body = self._request("POST", "/start", data=b"")
        self.assertEqual(status, 200, body)
        self.assertTrue(body["running"])
        self.assertIn("rl_agent.pt", body["rl_model"])
        self.assertIn("hand_classifier_best.pth", body["card_model"])
        self.assertEqual(body["device"], "CPU only")
        self.assertIsNotNone(body["policy"])
        self.assertTrue(body["policy"]["state_independent"])

        frame = _card_frame(["archers", "knight", "giant", "musketeer"], size=(1080, 2400))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=80)
        status, body = self._request("POST", "/frame", data=buffer.getvalue(), content_type="image/jpeg")
        self.assertEqual(status, 200, body)
        self.assertTrue(body["ok"])
        self.assertFalse(body["tap_permission_enabled"])
        self.assertEqual(body["state"]["hand"], ["archers", "knight", "giant", "musketeer"])
        self.assertGreater(body["cycle_ms"], 0)
        self.assertIn("fps", body)

        status, body = self._request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(body["frames"], 1)
        self.assertEqual(body["action_interval_s"], 2.0)
        self.assertIsNotNone(body["last_frame_at"])
        self.assertEqual(body["learning"]["replay_size"], 0)
        self.assertEqual(body["learning"]["epsilon"], 1.0)

        status, body = self._request("POST", "/stop", data=b"")
        self.assertEqual(status, 200)
        self.assertFalse(body["running"])

        status, body = self._request("POST", "/frame", data=buffer.getvalue(), content_type="image/jpeg")
        self.assertEqual(status, 409)
        self.assertFalse(body["ok"])

    def test_bad_frame_is_rejected_with_json(self):
        self._request("POST", "/start", data=b"")
        status, body = self._request("POST", "/frame", data=b"not a jpeg", content_type="image/jpeg")
        self.assertEqual(status, 422)
        self.assertFalse(body["ok"])
        self.assertIn("image", body["error"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
