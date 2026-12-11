"""Reward and episode bookkeeping ported from the desktop runbot.

This module deliberately does not train or overwrite checkpoints: the original
trainer allocates a 100,000-transition replay buffer and performs 500 large
optimizer updates after every match, which is not safe to run unattended on a
phone. The Android backend records the same shaped rewards and transitions so a
bounded, device-tested trainer can be added without inventing labels.
"""
from __future__ import annotations

from .compat import legacy_config as config


def total_tower_health(ocr_data: dict) -> tuple[float, float]:
    """Return (opponent, friendly) health fractions using original tower keys."""
    opponent = sum(
        config.get_health_percentage(ocr_data.get(key), kind)
        for key, kind in (("ptl", "princess"), ("ptr", "princess"), ("tk", "king"))
    )
    friendly = sum(
        config.get_health_percentage(ocr_data.get(key), kind)
        for key, kind in (("pbl", "princess"), ("pbr", "princess"), ("bk", "king"))
    )
    return opponent, friendly


def calculate_reward(last_state: dict, current_state: dict) -> float:
    """Port of ``RoyaleRL/runbot.py::calculate_reward`` with identical terms."""
    before_enemy, before_friendly = total_tower_health(last_state.get("ocr_data", {}))
    after_enemy, after_friendly = total_tower_health(current_state.get("ocr_data", {}))
    reward = max(0.0, before_enemy - after_enemy) - max(0.0, before_friendly - after_friendly)
    reward += (len(last_state.get("enemies", [])) - len(current_state.get("enemies", []))) * 0.1

    previous_ocr = last_state.get("ocr_data", {})
    current_ocr = current_state.get("ocr_data", {})
    king_was_inactive = not previous_ocr.get("tk")
    king_is_now_active = bool(current_ocr.get("tk"))
    both_princess_towers_alive = bool(previous_ocr.get("ptl")) and bool(previous_ocr.get("ptr"))
    if king_was_inactive and king_is_now_active and both_princess_towers_alive:
        reward -= 0.5
    return float(reward)


def terminal_reward(my_crowns: int | None, opponent_crowns: int | None) -> float | None:
    """Original terminal outcome: win +1, loss -1, draw 0; None if unreadable."""
    if my_crowns is None or opponent_crowns is None:
        return None
    return float((my_crowns > opponent_crowns) - (my_crowns < opponent_crowns))


class EpisodeRecorder:
    """Collect original-format transitions without silently claiming training."""

    MAX_EPISODES = 3

    def __init__(self):
        self.active = False
        self.steps: list[dict] = []
        self.completed: list[dict] = []
        self.previous_state = None
        self.previous_action = None

    def observe(self, state: dict, action: dict | None) -> dict | None:
        """Record one state transition; return a completed episode summary if ended."""
        screen = state.get("screen")
        if screen == "IN_BATTLE":
            self.active = True
            if self.previous_state is not None and self.previous_action is not None:
                self.steps.append({
                    "state": self.previous_state,
                    "action": self.previous_action,
                    "reward": calculate_reward(self.previous_state, state),
                    "next_state": state,
                })
            self.previous_state = state
            self.previous_action = action
            return None

        if self.active and screen in {"POST_BATTLE", "POST_BATTLE_2", "LUCKY_BOX", "MAIN_MENU"}:
            crowns = (state.get("screen_anchor") or {}).get("crowns") or {}
            outcome = terminal_reward(crowns.get("player"), crowns.get("opponent"))
            if self.steps and outcome is not None:
                self.steps[-1]["reward"] += outcome
            episode = {"steps": self.steps, "terminal_reward": outcome, "training": "not run"}
            if self.steps:
                self.completed.append(episode)
                self.completed = self.completed[-self.MAX_EPISODES:]
            self.active = False
            self.steps = []
            self.previous_state = None
            self.previous_action = None
            return {"steps": len(episode["steps"]), "terminal_reward": outcome,
                    "training": "not run; bounded on-device trainer not yet validated"}
        return None
