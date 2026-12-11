"""Inference-only version of the original DecisionTransformer agent."""
from __future__ import annotations

import numpy as np

from .compat import legacy_config as config
from .models import model_dimensions

GRID_X, GRID_Y = 18, 30
MIN_X, MIN_Y, MAX_X, MAX_Y = config.ARENA_BBOX
PLACEMENT_GRID = tuple(
    (MIN_X + (MAX_X - MIN_X) * (ix + 0.5) / GRID_X,
     MIN_Y + (MAX_Y - MIN_Y) * (iy + 0.5) / GRID_Y)
    for ix in range(GRID_X) for iy in range(GRID_Y)
)
GRID_SIZE = GRID_X * GRID_Y
STATE_DIM, ACTION_DIM, CARD_COUNT = model_dimensions()


def flatten_state(state: dict) -> np.ndarray:
    from .compat import legacy_config
    health = [
        legacy_config.get_health_percentage(state.get("ocr_data", {}).get(key), tower)
        for key, tower in (("ptl", "princess"), ("ptr", "princess"), ("tk", "king"),
                           ("pbl", "princess"), ("pbr", "princess"), ("bk", "king"))
    ]
    hand_vector = np.zeros(4 * CARD_COUNT, dtype=np.float32)
    for slot, card in enumerate(state.get("hand", [])[:4]):
        if card in config.CARD_TO_INDEX:
            hand_vector[slot * CARD_COUNT + config.CARD_TO_INDEX[card]] = 1.0
    enemy_vector = np.zeros(80, dtype=np.float32)
    for index, enemy in enumerate(state.get("enemies", [])[:20]):
        box = enemy.get("box", (0, 0, 0, 0))
        enemy_vector[index * 4:index * 4 + 4] = (
            box[0] / config.REFERENCE_RESOLUTION[0],
            box[1] / config.REFERENCE_RESOLUTION[1],
            box[2] / config.REFERENCE_RESOLUTION[0],
            box[3] / config.REFERENCE_RESOLUTION[1],
        )
    vector = np.concatenate((
        np.array([float(state.get("elixir", 0.0)) / 10.0], dtype=np.float32),
        np.asarray(health, dtype=np.float32), hand_vector, enemy_vector,
    ))
    if vector.size != STATE_DIM:
        raise ValueError(f"State vector mismatch: got {vector.size}, expected {STATE_DIM}")
    return vector


class DecisionRuntime:
    """Reusable CPU input tensors for the serialized frame-inference worker."""

    def __init__(self, model):
        import torch
        self.model = model
        self.state_tensor = torch.empty((1, 1, STATE_DIM), dtype=torch.float32, device="cpu")
        self.action_tensor = torch.zeros((1, 1, ACTION_DIM), dtype=torch.float32, device="cpu")
        self.reward_tensor = torch.zeros((1, 1, 1), dtype=torch.float32, device="cpu")
        self.timestep_tensor = torch.zeros((1, 1), dtype=torch.long, device="cpu")
        self.model.eval()

    def selected_index(self, vector: np.ndarray) -> int:
        import torch
        np.copyto(self.state_tensor.numpy()[0, 0], vector, casting="no")
        with torch.inference_mode():
            logits = self.model(self.state_tensor, self.action_tensor,
                                self.reward_tensor, self.timestep_tensor).reshape(-1)
            return int(torch.argmax(logits).item())


def infer_action(model, state: dict, runtime: DecisionRuntime | None = None) -> dict | None:
    """Run the original one-token, zero-history inference and decode its action.

    The returned dict is what the phone taps. Every rejection reason is logged by
    the caller, so a "no action" is explainable rather than mysterious.
    """
    vector = flatten_state(state)
    runtime = runtime or DecisionRuntime(model)
    selected = runtime.selected_index(vector)
    decoded = decode_action(selected, state)
    if decoded is None:
        return None
    decoded["raw_index"] = selected
    return decoded


def decode_action(selected: int, state: dict) -> dict | None:
    """Map a raw action index to a playable card slot and screen position."""
    # The checkpoint output includes (NUM_CARD_TYPES + 1) grid groups. The last
    # category is the legacy no-op. Training stored card-slot numbers, so only
    # the first four groups can safely identify a hand slot.
    if selected < 0 or selected >= CARD_COUNT * GRID_SIZE:
        return None
    slot, grid_index = divmod(selected, GRID_SIZE)
    hand = state.get("hand", [])
    if slot >= 4 or slot >= len(hand):
        return None
    card = hand[slot]
    if not card or card not in config.CARD_COSTS:
        return None
    if float(state.get("elixir", 0.0)) < config.CARD_COSTS[card]:
        return None
    x_pct, y_pct = PLACEMENT_GRID[grid_index]
    width, height = config.REFERENCE_RESOLUTION
    return {
        "action": "play_card",
        "card_slot": slot,
        "card": card,
        "position": [int(x_pct * width), int(y_pct * height)],
        "grid_index": grid_index,
        "elixir": round(float(state.get("elixir", 0.0)), 2),
    }
