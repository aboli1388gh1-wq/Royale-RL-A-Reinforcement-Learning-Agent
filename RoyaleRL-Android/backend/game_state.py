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

    def construct(self, hand, elixir, *, enemies=None, ocr_data=None,
                  elixir_status="not recognized", window=None,
                  vision_status=None, screen_state=None, now: float | None = None):
        import time

        now = time.monotonic() if now is None else now
        tracker = self.elixir_tracker
        authoritative_outside = screen_state in {
            "MAIN_MENU", "POST_BATTLE", "POST_BATTLE_2", "LUCKY_BOX"
        }
        if authoritative_outside or (screen_state == "UNKNOWN" and not any(hand)):
            tracker.reset()
        # The hand is only a reliable battle signal when an explicit result/menu
        # anchor was not found.
        if any(hand) and not authoritative_outside:
            tracker.start()
        tracker.update(now)
        tracker.sync(elixir)
        value = round(tracker.current, 1) if tracker.tracking else 0.0
        state = {
            "screen": (screen_state if screen_state and screen_state != "UNKNOWN"
                       else ("IN_BATTLE" if any(hand) else
                             ("UNKNOWN" if screen_state == "UNKNOWN" else "NOT_IN_BATTLE"))),
            "hand": list(hand[:4]),
            "elixir": value,
            "elixir_source": "template + regenerated tracker" if elixir is not None
                             else ("regenerated tracker" if tracker.tracking else "not recognized"),
            "ocr_data": (dict(ocr_data) if ocr_data is not None
                         else {key: None for key in self.OCR_KEYS}),
            "enemies": list(enemies or []),
            "vision_status": {
                "tower_ocr": (vision_status or {}).get("tower_ocr", "unavailable"),
                "enemy_detection": (vision_status or {}).get("enemy_detection", "unavailable"),
                "elixir": elixir_status,
                "window": (window or {}).get("method", "full-screen fallback"),
            },
        }
        self.last_state = state
        return state
