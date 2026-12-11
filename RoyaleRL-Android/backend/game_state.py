"""Legacy-shaped game state construction for inference-only Android runtime."""
from __future__ import annotations


class GameStateManager:
    """Keeps the established state keys and explicitly tracks unavailable data."""
    OCR_KEYS = ("ptl", "ptr", "pbl", "pbr", "tk", "bk", "time")

    def __init__(self):
        self.last_state = None

    def construct(self, hand, elixir, *, enemies=None, elixir_status="not recognized"):
        state = {
            "screen": "IN_BATTLE",
            "hand": list(hand[:4]),
            "elixir": float(elixir) if elixir is not None else 0.0,
            "ocr_data": {key: None for key in self.OCR_KEYS},
            "enemies": list(enemies or []),
            "vision_status": {
                "tower_ocr": "unavailable: original EasyOCR path is not Android-ready",
                "enemy_detection": "disabled: see model compatibility notes",
                "elixir": elixir_status,
            },
        }
        self.last_state = state
        return state
