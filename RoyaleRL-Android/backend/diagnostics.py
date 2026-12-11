"""Run an explicit, non-tapping parity check on a Xiaomi/Termux screenshot.

Examples from RoyaleRL-Android:
    python -m backend.diagnostics --screenshot /path/to/Clash-Royale.png
    python -m backend.diagnostics --screenshot /path/to/Clash-Royale.png --full-vision

The full-vision option loads the original EasyOCR and Torch Hub YOLO path and
may consume substantial RAM/download models. It never dispatches Accessibility
taps, changes checkpoints, or starts online training.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


class _DiagnosticPolicy:
    """Mirror production's non-persistent fallback decision for diagnostics."""

    def __init__(self, model, audit: dict):
        self.model = model
        self.audit = audit

    def decide_action(self, state: dict, runtime):
        if self.audit.get("constant_action") is True:
            from .legacy_learning import heuristic_legal_action
            return heuristic_legal_action(state)
        from .agent_logic import infer_action
        return infer_action(self.model, state, runtime)

    @staticmethod
    def learn_from_game(game_log: dict) -> dict:
        return {"trained": False, "status": "diagnostic mode never trains"}


def run_diagnostics(screenshot: Path, full_vision: bool = False) -> dict:
    import torch

    from .compat import MODEL_DIR
    from .image_processing import FrameProcessor, decode_frame
    from .models import load_card_classifier, load_rl_model
    from .policy_audit import audit_constant_action_fallback, audit_policy

    started = time.perf_counter()
    report = {
        "diagnostic": "RoyaleRL Android parity check",
        "screenshot": str(screenshot),
        "full_vision_requested": full_vision,
        "taps_dispatched": False,
        "training_started": False,
        "checks": {},
    }
    report["checks"]["torch_cpu"] = {
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        report["checks"]["torch_cpu"]["warning"] = "CUDA visible; this Android port expects CPU-only execution"

    model = load_rl_model(MODEL_DIR / "rl_agent.pt")
    active_checkpoint = MODEL_DIR / "rl_agent.pt"
    adaptive_checkpoint = Path.home() / ".royalerl" / "rl_agent_android_adaptive_v2.pt"
    if adaptive_checkpoint.is_file():
        try:
            adaptive_weights = torch.load(adaptive_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(adaptive_weights, strict=True)
            model.eval()
            active_checkpoint = adaptive_checkpoint
        except Exception as exc:
            report["checks"]["adaptive_checkpoint"] = (
                f"ignored: {type(exc).__name__}: {exc}"
            )
    classifier, labels = load_card_classifier(MODEL_DIR / "hand_classifier_best.pth")
    report["checks"]["rl_checkpoint"] = f"strictly loaded: {active_checkpoint}"
    report["checks"]["card_classifier"] = {
        "status": "strictly loaded: hand_classifier_best.pth",
        "classes": len(labels),
    }
    policy = audit_policy(model, samples=8)
    report["checks"]["policy_audit"] = {
        key: policy.get(key) for key in
        ("state_independent", "constant_action", "distinct_action_indices",
         "max_logit_delta", "always_selects", "verdict")
    }
    if policy.get("constant_action"):
        report["checks"]["fallback_synthetic_audit"] = audit_constant_action_fallback(
            samples=500, seed=0
        )

    vision = None
    if full_vision:
        from .legacy_vision import OriginalVisionExtras
        vision = OriginalVisionExtras(MODEL_DIR)
        report["checks"]["original_vision"] = "EasyOCR + YOLOv9 loaded"
    else:
        report["checks"]["original_vision"] = "not requested (set --full-vision to test original OCR/YOLO)"

    processor = FrameProcessor(
        model, classifier, labels, original_vision=vision,
        learner=_DiagnosticPolicy(model, policy),
    )
    report["checks"]["policy_execution"] = (
        "heuristic fallback selected because the checkpoint top action is constant"
        if policy.get("constant_action") else "audited model policy"
    )
    image = decode_frame(screenshot.read_bytes())
    state, action = processor.complete_decision_cycle(image, record_experience=False)
    report["checks"]["screenshot"] = {
        "size": [image.width, image.height],
        "screen": state.get("screen"),
        "screen_anchor": state.get("screen_anchor"),
        "window": state.get("window"),
        "hand": state.get("hand"),
        "card_confidence": state.get("card_confidence"),
        "elixir": state.get("elixir"),
        "ocr_data": state.get("ocr_data"),
        "vision_status": state.get("vision_status"),
        "enemy_count": len(state.get("enemies", [])),
        "proposed_action": action,
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", required=True, type=Path,
                        help="local screenshot file from the Xiaomi device")
    parser.add_argument("--full-vision", action="store_true",
                        help="load the original EasyOCR + YOLOv9 dependencies/checkpoint")
    args = parser.parse_args(argv)
    if not args.screenshot.is_file():
        parser.error(f"screenshot file not found: {args.screenshot}")
    try:
        print(json.dumps(run_diagnostics(args.screenshot, args.full_vision),
                         ensure_ascii=False, indent=2, default=_json_default))
        return 0
    except Exception as exc:
        print(json.dumps({
            "diagnostic": "RoyaleRL Android parity check",
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "taps_dispatched": False,
            "training_started": False,
        }, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
