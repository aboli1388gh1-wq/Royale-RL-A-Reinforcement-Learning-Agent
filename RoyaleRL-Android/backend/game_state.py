"""Legacy-shaped game state construction for the inference-only Android runtime."""
from __future__ import annotations


class ElixirTracker:
    """The original logical elixir tracker, ported from ``RoyaleRL/vision.py``.

    Elixir regenerates at a constant rate (1 point per 2.8 s), so between two
    visual reads the count is integrated over elapsed time. This matters because
    the shipped policy never places a card unless the state reports enough
    elixir, and a single failed template read would otherwise pin the state at 0
    forever.
    """

    RATE = 1.0 / 2.8
    MAX = 10.0
    START = 7.0

    def __init__(self):
        self.current = 0.0
        self.tracking = False
        self.last_update = None

    def start(self, value: float = START):
        if not self.tracking:
            self.tracking = True
            self.current = float(value)
            self.last_update = None

    def reset(self):
        self.tracking = False
        self.current = 0.0
        self.last_update = None

    def update(self, now: float) -> float:
        if not self.tracking:
            return self.current
        if self.last_update is None:
            self.last_update = now
            return self.current
        elapsed = max(0.0, now - self.last_update)
        self.last_update = now
        self.current = min(self.MAX, self.current + elapsed * self.RATE)
        return self.current

    def sync(self, visual: int | None) -> float:
        """Correct the logical count only when the whole number disagrees."""
        if self.tracking and visual is not None and int(self.current) != int(visual):
            self.current = min(self.MAX, float(visual))
        return self.current


class GameStateManager:
    """Keeps the established state keys and explicitly tracks unavailable data."""

    OCR_KEYS = ("ptl", "ptr", "pbl", "pbr", "tk", "bk", "time")

    def __init__(self):
        self.last_state = None
        self.elixir_tracker = ElixirTracker()

    def construct(self, hand, elixir, *, enemies=None, elixir_status="not recognized",
                  window=None, now: float | None = None):
        import time

        now = time.monotonic() if now is None else now
        tracker = self.elixir_tracker
        # The hand is only visible while a match is running, so a recognised
        # hand is the same "hand detected" trigger the original code used.
        if any(hand):
            tracker.start()
        tracker.update(now)
        tracker.sync(elixir)
        value = round(tracker.current, 1) if tracker.tracking else 0.0
        state = {
            "screen": "IN_BATTLE" if any(hand) else "NOT_IN_BATTLE",
            "hand": list(hand[:4]),
            "elixir": value,
            "elixir_source": "template + regenerated tracker" if elixir is not None
                             else ("regenerated tracker" if tracker.tracking else "not recognized"),
            "ocr_data": {key: None for key in self.OCR_KEYS},
            "enemies": list(enemies or []),
            "vision_status": {
                "tower_ocr": "unavailable: the original EasyOCR path is not Android-ready, so tower health stays None",
                "enemy_detection": "disabled: enemy_boundary_detector.pt is a pickled YOLO training object, not a loadable state_dict",
                "elixir": elixir_status,
                "window": (window or {}).get("method", "full-screen fallback"),
            },
        }
        self.last_state = state
        return state
