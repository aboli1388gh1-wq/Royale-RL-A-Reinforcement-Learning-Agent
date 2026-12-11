from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANDROID = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANDROID))

from backend.compat import LEGACY_ROOT, legacy_config
from backend.agent_logic import ACTION_DIM, CARD_COUNT, GRID_SIZE, STATE_DIM, flatten_state
from backend.game_state import GameStateManager
from backend.image_processing import crop_cards, decode_frame, normalize_frame


class CoreTests(unittest.TestCase):
    def test_original_rl_checkpoint_dimensions_match_architecture(self):
        # Shapes recorded in the original checkpoint archives:
        # embed_state.weight=(128,511), embed_action.weight=(128,57780),
        # predict_action.0.weight=(57780,128).
        self.assertEqual(CARD_COUNT, 106)
        self.assertEqual(STATE_DIM, 511)
        self.assertEqual(ACTION_DIM, 57780)
        self.assertEqual(GRID_SIZE, 540)
        self.assertTrue((LEGACY_ROOT / "rl_agent.pt").is_file())
        self.assertTrue((LEGACY_ROOT / "rl_agent_final.pt").is_file())

    def test_constructs_legacy_shaped_state_and_flatten_vector(self):
        hand = ["knight", "archers", None, "empty"]
        state = GameStateManager().construct(hand, 5, elixir_status="template")
        self.assertEqual(state["hand"], hand)
        self.assertEqual(state["elixir"], 5.0)
        self.assertIsNone(state["ocr_data"]["tk"])
        vector = flatten_state(state)
        self.assertEqual(vector.shape, (511,))
        self.assertAlmostEqual(float(vector[0]), 0.5)
        self.assertEqual(float(vector[3]), 0.0)  # Legacy get_health_percentage(None, ...) maps to zero.
        self.assertEqual(float(vector[7 + legacy_config.CARD_TO_INDEX["knight"]]), 1.0)

    def test_processes_sample_image_and_extracts_four_card_crops(self):
        from PIL import Image
        image = Image.new("RGB", (360, 640), (24, 80, 120))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        decoded = decode_frame(buf.getvalue())
        normalized = normalize_frame(decoded)
        self.assertEqual(normalized.size, legacy_config.REFERENCE_RESOLUTION)
        crops = crop_cards(decoded)
        self.assertEqual(len(crops), 4)
        self.assertEqual(crops[0].size, legacy_config.CARD_OFFSETS_WITH_SIZE[0][2:])
        self.assertEqual(crops[0].getpixel((4, 4)), (24, 80, 120))

    def test_bad_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_frame(b"not an image")


class ModelTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except Exception as exc:
            self.skipTest(f"PyTorch unavailable in this sandbox: {exc}")

    def require_torchvision(self):
        try:
            import torchvision  # noqa: F401
        except Exception as exc:
            self.skipTest(f"torchvision unavailable in this sandbox: {exc}")

    def test_load_original_rl_model_on_cpu_and_infer(self):
        import torch
        from backend.models import load_rl_model
        from backend.agent_logic import infer_action
        model = load_rl_model(LEGACY_ROOT / "rl_agent.pt")
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        sample = GameStateManager().construct(["knight", "archers", "giant", "fireball"], 10)
        output = model(torch.zeros((1, 1, STATE_DIM)), torch.zeros((1, 1, ACTION_DIM)),
                       torch.zeros((1, 1, 1)), torch.zeros((1, 1), dtype=torch.long))
        self.assertEqual(tuple(output.shape), (1, 1, ACTION_DIM))
        action = infer_action(model, sample)
        self.assertTrue(action is None or action["action"] == "play_card")

    def test_load_original_card_classifier_and_infer_cpu(self):
        self.require_torchvision()
        from backend.models import load_card_classifier
        from backend.image_processing import FrameProcessor
        model, names = load_card_classifier(LEGACY_ROOT / "hand_classifier_best.pth")
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertEqual(len(names), 11)
        from PIL import Image
        processor = FrameProcessor(None, model, names)
        cards = processor.infer_cards(Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, "gray"))
        self.assertEqual(len(cards), 4)

    def test_one_complete_original_model_decision_cycle(self):
        self.require_torchvision()
        from backend.models import load_card_classifier, load_rl_model
        from backend.image_processing import FrameProcessor
        from PIL import Image
        rl = load_rl_model(LEGACY_ROOT / "rl_agent.pt")
        classifier, names = load_card_classifier(LEGACY_ROOT / "hand_classifier_best.pth")
        processor = FrameProcessor(rl, classifier, names)
        state, action = processor.complete_decision_cycle(
            Image.new("RGB", legacy_config.REFERENCE_RESOLUTION, (32, 64, 96))
        )
        self.assertEqual(len(state["hand"]), 4)
        self.assertEqual(state["screen"], "IN_BATTLE")
        self.assertTrue(action is None or action["action"] == "play_card")


if __name__ == "__main__":
    unittest.main()
