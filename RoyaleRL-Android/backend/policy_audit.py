"""Verification helpers for the original checkpoints.

These functions answer, with measured numbers instead of assumptions:

  * does ``rl_agent.pt`` load strictly as the original DecisionTransformer?
  * does the classifier load strictly as an 11-class MobileNetV2?
  * **is the RL policy actually sensitive to the game state?**

The last point matters because a checkpoint can load perfectly and still be
useless for play. The audit in :func:`audit_policy` perturbs individual state
features, re-runs the policy and measures how much the pre-softmax logits and
the selected action move. If nothing moves, the app reports that in its status
instead of presenting a constant action as a decision.
"""
from __future__ import annotations

import random

import numpy as np

from .agent_logic import ACTION_DIM, GRID_SIZE, STATE_DIM, flatten_state, PLACEMENT_GRID
from .compat import legacy_config as config
from .models import model_dimensions


def _logits(model, vector: np.ndarray):
    import torch

    with torch.inference_mode():
        state = torch.from_numpy(np.ascontiguousarray(vector, dtype=np.float32)).reshape(1, 1, STATE_DIM)
        actions = torch.zeros((1, 1, ACTION_DIM), dtype=torch.float32)
        rewards = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.zeros((1, 1), dtype=torch.long)
        return model(state, actions, rewards, timesteps).reshape(-1).clone()


def audit_policy(model, samples: int = 40, seed: int = 0) -> dict:
    """Measure whether the loaded policy reacts to its input.

    Returns a dict that is safe to serialise into the HTTP status payload.
    """
    import torch

    rng = np.random.default_rng(seed)
    card_names = list(config.CARD_COSTS)
    actions = set()
    distinct_logit_vectors = 0
    max_logit_delta = 0.0
    last = None

    base_vector = np.zeros(STATE_DIM, dtype=np.float32)
    base_logits = _logits(model, base_vector)

    # 1. Vary whole states the way the game would (random hands and elixir).
    for _ in range(samples):
        hand = list(rng.choice(card_names, size=4, replace=False))
        state = {
            "hand": hand,
            "elixir": float(rng.integers(0, 11)),
            "ocr_data": {key: int(rng.integers(0, 4009)) for key in ("ptl", "ptr", "tk", "pbl", "pbr", "bk")},
            "enemies": [{"box": (int(rng.integers(0, 500)), int(rng.integers(0, 900)), 40, 60)}],
        }
        vector = flatten_state(state)
        logits = _logits(model, vector)
        if last is None or not torch.equal(logits, last):
            distinct_logit_vectors += 1
        last = logits
        max_logit_delta = max(max_logit_delta, float((logits - base_logits).abs().max()))
        actions.add(int(logits.argmax()))

    # 2. Extreme single-feature probes: the response should not be exactly zero.
    probes = []
    for index, label in ((0, "elixir 0 -> 10"), (1, "top-left princess 0 -> 100%"), (7, "hand slot 0 one-hot")):
        vector = base_vector.copy()
        vector[index] = 10.0 if index == 0 else 1.0
        delta = float((_logits(model, vector) - base_logits).abs().max())
        probes.append({"probe": label, "max_logit_delta": round(delta, 9)})

    selected = int(base_logits.argmax())
    static = max_logit_delta == 0.0
    constant_action = len(actions) == 1

    if static:
        verdict = "state-independent: output logits do not change for the tested state probes"
    elif constant_action:
        verdict = ("state-sensitive logits, but the same top action wins every tested probe; "
                   "the selected policy is still effectively constant")
    else:
        verdict = "state-sensitive logits and top action changes across tested probes"

    return {
        "samples": samples,
        "distinct_action_indices": len(actions),
        "actions": sorted(actions)[:8],
        "max_logit_delta": round(max_logit_delta, 9),
        "state_independent": static,
        "constant_action": constant_action,
        "always_selects": selected,
        "always_selects_decoded": decode_index(selected),
        "probes": probes,
        "verdict": verdict,
    }


def audit_constant_action_fallback(samples: int = 500, seed: int = 0) -> dict:
    """Compare legality/diversity on synthetic states, not gameplay outcomes.

    The legacy baseline is the audited constant raw index 712. The fallback is
    the production state-aware cycle/defense policy. This can show whether the
    fallback makes more legal, state-conditioned proposals; it cannot estimate
    match strength or win rate.
    """
    from .agent_logic import decode_action
    from .legacy_learning import heuristic_legal_action

    rng = random.Random(seed)
    cards = list(config.CARD_COSTS)
    baseline_legal = fallback_legal = 0
    baseline_actions, fallback_actions = set(), set()
    reasons: dict[str, int] = {}
    for _ in range(max(1, int(samples))):
        hand = rng.sample(cards, 4)
        state = {"hand": hand, "elixir": rng.uniform(0, 10), "enemies": []}
        if rng.random() < 0.5:
            x, y = rng.uniform(250, 400), rng.uniform(130, 758)
            state["enemies"] = [{"box": [x - 20, y - 20, x + 20, y + 20],
                                 "confidence": 0.8}]
        baseline = decode_action(712, state)
        fallback = heuristic_legal_action(state)
        if baseline is not None:
            baseline_legal += 1
            baseline_actions.add((baseline["card_slot"], baseline["grid_index"]))
        if fallback is not None:
            fallback_legal += 1
            fallback_actions.add(fallback["raw_index"])
            reason = fallback["policy_reason"]
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "states": max(1, int(samples)),
        "baseline": {"raw_index": 712, "legal_count": baseline_legal,
                     "distinct_actions": len(baseline_actions)},
        "heuristic_fallback": {"legal_count": fallback_legal,
                               "distinct_actions": len(fallback_actions),
                               "reasons": reasons},
        "metric_scope": "synthetic legality/diversity only; no gameplay or win-rate evidence",
    }


def decode_index(index: int) -> dict | None:
    """Map a raw action index to the legacy card-slot / grid meaning."""
    slot_count, grid = divmod(int(index), GRID_SIZE)
    if slot_count >= model_dimensions()[2]:
        return {"kind": "noop", "raw_index": int(index)}
    x_pct, y_pct = PLACEMENT_GRID[grid]
    width, height = config.REFERENCE_RESOLUTION
    return {
        "kind": "play_card",
        "raw_index": int(index),
        "card_slot": slot_count,
        "grid_index": grid,
        "position": [int(x_pct * width), int(y_pct * height)],
    }
