"""Reward, trajectory, and bounded on-device training adapters.

The original desktop runbot uses a DecisionTransformer cross-entropy trainer,
but its default MultiheadAttention layout leaks across the batch dimension and
its action targets are fed back as inputs. This port keeps strict-compatible
parameters while using batch-first causal attention, shifted action history,
within-episode discounted-return weights, terminal-safe windows, and a bounded
float32 replay. The modest update budget never overwrites the base checkpoint.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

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


def discounted_return_weights(rewards, gamma: float = 0.99) -> list[float]:
    """Conservative AWR-style weights: higher within-match returns get more CE weight.

    Centering within each episode prevents comparing incomparable matches. A
    constant/one-step episode carries no ranking evidence and therefore receives
    neutral weights rather than inventing a preference.
    """
    import math
    values = [float(value) for value in rewards]
    if not values:
        return []
    returns = [0.0] * len(values)
    running = 0.0
    for index in range(len(values) - 1, -1, -1):
        running = values[index] + float(gamma) * running
        returns[index] = running
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) ** 2 for value in returns) / len(returns)
    deviation = math.sqrt(variance)
    if deviation < 1e-8:
        return [1.0] * len(values)
    raw = [math.exp(max(-1.386294, min(1.386294, (value - mean) / deviation)))
           for value in returns]
    # Find a normalization scale while honoring per-sample bounds exactly.
    low, high = 0.0, 16.0
    for _ in range(48):
        scale = (low + high) / 2.0
        total = sum(max(0.25, min(4.0, value * scale)) for value in raw)
        if total < len(raw):
            low = scale
        else:
            high = scale
    scale = (low + high) / 2.0
    return [max(0.25, min(4.0, value * scale)) for value in raw]


def random_legal_action(state: dict, rng=random) -> dict | None:
    """Original epsilon-exploration move, constrained to a playable hand slot."""
    from .agent_logic import GRID_SIZE, PLACEMENT_GRID

    playable = [
        (slot, card) for slot, card in enumerate(state.get("hand", [])[:4])
        if card in config.CARD_COSTS and float(state.get("elixir", 0.0)) >= config.CARD_COSTS[card]
    ]
    if not playable:
        return None
    slot, card = rng.choice(playable)
    grid = rng.randrange(GRID_SIZE)
    x_pct, y_pct = PLACEMENT_GRID[grid]
    width, height = config.REFERENCE_RESOLUTION
    return {
        "action": "play_card", "card_slot": slot, "card": card,
        "position": [int(x_pct * width), int(y_pct * height)],
        "grid_index": grid, "elixir": round(float(state.get("elixir", 0.0)), 2),
        "raw_index": slot * GRID_SIZE + grid, "exploration": True,
    }


# Conservative tactical groups: a visible enemy triggers a low-cost response;
# without detections, use a low-commitment cycle unless elixir is nearly capped.
_DEFENSIVE_CARDS = {
    "archers", "archer_queen", "bomber", "cannon", "dart_goblin", "electro_wizard",
    "firecracker", "hunter", "ice_golem", "ice_wizard", "inferno_dragon",
    "inferno_tower", "knight", "mega_minion", "mini-pekka", "musketeer",
    "tesla", "tombstone", "valkyrie", "wizard", "zappy",
}
_SPELL_CARDS = {
    "arrows", "barbarian_barrel", "clone", "earthquake", "fireball", "freeze",
    "giant_snowball", "goblin_barrel", "graveyard", "mirror", "poison", "rage",
    "rocket", "royal_delivery", "the_log", "tornado", "zap",
}
_AREA_SPELLS = {
    "arrows", "barbarian_barrel", "fireball", "giant_snowball", "poison",
    "royal_delivery", "the_log", "tornado", "zap",
}
_TANK_ENEMIES = {
    "golem", "giant", "royal giant", "electro giant", "lava hound", "pekka",
    "mega knight", "giant skeleton", "electro giant", "lava hound",
}
_TANK_COUNTERS = {
    "inferno_tower", "inferno_dragon", "mini-pekka", "pekka", "hunter",
    "mighty_miner", "skeleton_army", "barbarian", "elite_barbarian",
}
_AIR_ENEMIES = {
    "balloon", "lava hound", "baby dragon", "inferno dragon", "electro dragon",
    "minions", "minion horde", "bats", "phoenix", "flying machine",
}
_ANTI_AIR = {
    "archers", "archer_queen", "dart_goblin", "electro_dragon", "electro_wizard",
    "firecracker", "flying_machine", "hunter", "inferno_dragon", "mega_minion",
    "minions", "minion_horde", "musketeer", "phoenix", "spear_goblin", "tesla",
    "wizard", "witch", "baby_dragon", "bats", "zappy", "little_prince", "princess",
}
_BUILDING_CARDS = {
    "barbarian_hut", "bomb_tower", "cannon", "elixir_collector", "furnace",
    "goblin_cage", "goblin_hut", "inferno_tower", "mortar", "tesla",
    "tombstone", "x_bow",
}
_PUSH_CARDS = {
    "balloon", "battle_ram", "electro_giant", "giant", "golem", "hog_rider",
    "lava_hound", "mortar", "ram_rider", "royal_giant", "royal_hog", "x_bow",
}
_BACK_PUSH_CARDS = {"electro_giant", "giant", "golem", "lava_hound"}
_BRIDGE_PUSH_CARDS = {"balloon", "battle_ram", "hog_rider", "ram_rider", "royal_giant", "royal_hog"}


def heuristic_legal_action(state: dict) -> dict | None:
    """State-aware, legal challenger when the learned top action is constant.

    This is a conservative rule baseline, not a claim of strategic strength. It
    prioritizes counters for named visible threats, only casts area spells at
    detected groups, starts a recognized push with elixir left in reserve, and
    otherwise cycles affordable troops. Defensive buildings use a central tile;
    other troops deploy on our half. Every target is clamped to the configured
    arena, and OCR may bias a quiet push toward the weaker enemy tower.
    """
    from .agent_logic import GRID_SIZE, PLACEMENT_GRID

    hand = state.get("hand", [])
    try:
        elixir = max(0.0, min(10.0, float(state.get("elixir", 0.0))))
    except (TypeError, ValueError):
        elixir = 0.0
    playable = [(slot, card) for slot, card in enumerate(hand[:4])
                if card in config.CARD_COSTS and elixir >= config.CARD_COSTS[card]]
    if not playable:
        return None

    enemies = []
    enemy_names = []
    for enemy in state.get("enemies", []):
        box = enemy.get("box") if isinstance(enemy, dict) else None
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
            confidence = float(enemy.get("confidence", 1.0))
        except (TypeError, ValueError):
            continue
        if confidence >= 0.30 and x2 > x1 and y2 > y1:
            enemies.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
            enemy_names.append(
                str(enemy.get("name", "")).strip().lower().replace("_", " ").replace("-", " ")
            )

    spell_target = False
    if enemies:
        tank_threat = any(name in _TANK_ENEMIES for name in enemy_names)
        air_threat = any(name in _AIR_ENEMIES for name in enemy_names)
        preferred = []
        if air_threat:
            preferred = [(slot, card) for slot, card in playable if card in _ANTI_AIR]
        if tank_threat and not preferred:
            preferred = [(slot, card) for slot, card in playable if card in _TANK_COUNTERS]
        defenders = preferred or [
            (slot, card) for slot, card in playable if card in _DEFENSIVE_CARDS
        ]
        nonspells = [(slot, card) for slot, card in playable if card not in _SPELL_CARDS]
        if defenders:
            slot, card = min(defenders, key=lambda item: (config.CARD_COSTS[item[1]], item[0]))
            if card in _BUILDING_CARDS:
                x = (config.ARENA_BBOX[0] + config.ARENA_BBOX[2]) * 0.5 * config.REFERENCE_RESOLUTION[0]
                y = 0.53 * config.REFERENCE_RESOLUTION[1]
                reason = "place_central_defensive_building"
            else:
                enemy_x, enemy_y = max(enemies, key=lambda point: point[1])
                x, y = enemy_x, enemy_y + 45.0
                reason = ("counter_air_threat" if air_threat and card in _ANTI_AIR else
                          "counter_tank_threat" if tank_threat and card in _TANK_COUNTERS else
                          "defend_visible_enemy")
        elif nonspells:
            slot, card = min(nonspells, key=lambda item: (config.CARD_COSTS[item[1]], item[0]))
            enemy_x, enemy_y = max(enemies, key=lambda point: point[1])
            x, y = enemy_x, enemy_y + 45.0
            reason = "respond_visible_enemy"
        elif len(enemies) >= 2:
            # Require a compact cluster; two unrelated boxes are not a reason to
            # spend an area spell. A 110-reference-pixel radius is conservative.
            clusters = [
                [other for other in enemies
                 if (other[0] - point[0]) ** 2 + (other[1] - point[1]) ** 2 <= 110.0 ** 2]
                for point in enemies
            ]
            cluster = max(clusters, key=len)
            area_spells = [(slot, card) for slot, card in playable if card in _AREA_SPELLS]
            if len(cluster) < 2 or not area_spells:
                return None
            slot, card = min(area_spells, key=lambda item: (config.CARD_COSTS[item[1]], item[0]))
            x = sum(point[0] for point in cluster) / len(cluster)
            y = sum(point[1] for point in cluster) / len(cluster)
            spell_target = True
            reason = "clear_visible_enemy_group"
        else:
            # Avoid wasting a spell on an unverified single target.
            return None
    else:
        nonspells = [(slot, card) for slot, card in playable if card not in _SPELL_CARDS]
        if not nonspells:
            return None
        if elixir >= 8.0:
            slot, card = max(nonspells, key=lambda item: (config.CARD_COSTS[item[1]], -item[0]))
            reason = "spend_near_elixir_cap"
        else:
            pushes = [(slot, card) for slot, card in nonspells
                      if card in _PUSH_CARDS and elixir >= config.CARD_COSTS[card] + 1.5]
            if elixir >= 6.0 and pushes:
                slot, card = max(pushes, key=lambda item: (config.CARD_COSTS[item[1]], -item[0]))
                reason = "start_win_condition_push"
            else:
                slot, card = min(nonspells, key=lambda item: (config.CARD_COSTS[item[1]], item[0]))
                reason = "cycle_lowest_cost"
        width, height = config.REFERENCE_RESOLUTION
        x_min, _, x_max, _ = config.ARENA_BBOX
        tower_data = state.get("ocr_data") or {}

        def _health_percent(key: str) -> float | None:
            raw = tower_data.get(key)
            digits = "".join(character for character in str(raw or "") if character.isdigit())
            if not digits:
                return None
            try:
                health = int(digits)
            except ValueError:
                return None
            return max(0.0, min(1.0, health / config.PRINCESS_TOWER_MAX_HEALTH))

        left_health, right_health = _health_percent("ptl"), _health_percent("ptr")
        target_lane = None
        lane_fraction = 0.5
        if left_health is not None and right_health is not None:
            if left_health + 0.05 < right_health:
                lane_fraction, target_lane = 0.20, "left"
            elif right_health + 0.05 < left_health:
                lane_fraction, target_lane = 0.80, "right"
        x = (x_min + lane_fraction * (x_max - x_min)) * width
        y = (0.54 if card in _BUILDING_CARDS else
             0.51 if card in _BRIDGE_PUSH_CARDS else 0.62) * height

    if enemies:
        target_lane = None
    width, height = config.REFERENCE_RESOLUTION
    min_x, min_y, max_x, max_y = config.ARENA_BBOX
    x = max(min_x * width, min(max_x * width, x))
    if spell_target:
        y = max(min_y * height, min(max_y * height, y))
    else:
        # Troops deploy just on our half; spells may target verified enemies.
        own_half_min = max(min_y, 0.50) * height
        own_half_max = min(max_y, 0.68) * height
        y = max(own_half_min, min(own_half_max, y))
    grid = min(range(GRID_SIZE), key=lambda index: (
        (PLACEMENT_GRID[index][0] * width - x) ** 2
        + (PLACEMENT_GRID[index][1] * height - y) ** 2
    ))
    x_pct, y_pct = PLACEMENT_GRID[grid]
    return {
        "action": "play_card", "card_slot": slot, "card": card,
        "position": [int(x_pct * width), int(y_pct * height)],
        "grid_index": grid, "elixir": round(elixir, 2),
        "raw_index": slot * GRID_SIZE + grid,
        "policy": "heuristic_fallback", "policy_reason": reason,
        "target_lane": target_lane,
    }


class EpisodeRecorder:
    """Collect original-format transitions without silently claiming training."""

    MAX_EPISODES = 3

    def __init__(self):
        self.active = False
        self.steps: list[dict] = []
        self.completed: list[dict] = []
        self.previous_state = None
        self.previous_action = None

    def _append_transition(self, next_state: dict, applied: bool):
        if applied and self.previous_state is not None and self.previous_action is not None:
            self.steps.append({
                "state": self.previous_state,
                "action": self.previous_action,
                "reward": calculate_reward(self.previous_state, next_state),
                "next_state": next_state,
            })

    def observe(self, state: dict, action: dict | None,
                previous_action_applied: bool = True) -> dict | None:
        """Record only transitions whose prior accessibility gestures completed."""
        screen = state.get("screen")
        if screen == "IN_BATTLE":
            self.active = True
            self._append_transition(state, previous_action_applied)
            self.previous_state = state
            self.previous_action = action
            return None

        if self.active and screen in {"POST_BATTLE", "POST_BATTLE_2", "LUCKY_BOX", "MAIN_MENU"}:
            self._append_transition(state, previous_action_applied)
            crowns = (state.get("screen_anchor") or {}).get("crowns") or {}
            outcome = terminal_reward(crowns.get("player"), crowns.get("opponent"))
            if self.steps:
                self.steps[-1]["done"] = True
                if outcome is not None:
                    self.steps[-1]["reward"] += outcome
            episode = {"steps": self.steps, "terminal_reward": outcome, "training": "not run"}
            if self.steps:
                self.completed.append(episode)
                self.completed = self.completed[-self.MAX_EPISODES:]
            self.active = False
            self.steps = []
            self.previous_state = None
            self.previous_action = None
            return episode
        return None


class BoundedReplayBuffer:
    """Float32 ring buffer with safe NPZ persistence and desktop-compatible samples."""

    def __init__(self, capacity: int = 1024, state_dim: int = 511, path: Path | None = None):
        import numpy as np
        self.np = np
        self.capacity = max(100, min(4096, int(capacity)))
        self.state_dim = int(state_dim)
        self.path = Path(path) if path else None
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.weights = np.ones(self.capacity, dtype=np.float32)
        self.terminals = np.zeros(self.capacity, dtype=np.bool_)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.epsilon = 1.0
        if self.path and self.path.is_file():
            self.load()

    def add(self, state, action: int, reward: float, next_state,
            weight: float = 1.0, done: bool = False):
        self.states[self.ptr] = state
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.weights[self.ptr] = max(0.25, min(4.0, float(weight)))
        self.terminals[self.ptr] = bool(done)
        self.next_states[self.ptr] = next_state
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _ordered_indices(self):
        if self.size < self.capacity:
            return self.np.arange(self.size, dtype=self.np.int64)
        return self.np.concatenate((self.np.arange(self.ptr, self.capacity),
                                    self.np.arange(0, self.ptr))).astype(self.np.int64)

    def valid_sequence_starts(self, context_len: int) -> list[int]:
        """Chronological offsets for windows that do not cross match terminals."""
        context_len = max(1, int(context_len))
        if self.size < context_len:
            return []
        ordered = self._ordered_indices()
        terminals = self.terminals[ordered]
        return [start for start in range(self.size - context_len + 1)
                if not terminals[start:start + context_len - 1].any()]

    def sample(self, batch_size: int, context_len: int):
        import torch
        valid_starts = self.valid_sequence_starts(context_len)
        if not valid_starts:
            return None, None, None, None, None
        ordered = self._ordered_indices()
        starts = self.np.random.choice(valid_starts, size=batch_size, replace=True)
        indices = self.np.stack([ordered[start:start + context_len] for start in starts])
        states = self.states[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices][..., None]
        weights = self.weights[indices]
        timesteps = self.np.tile(self.np.arange(context_len, dtype=self.np.int64), (batch_size, 1))
        return (
            torch.from_numpy(states.copy()), torch.from_numpy(actions.astype(self.np.int64, copy=True)),
            torch.from_numpy(rewards.copy()), torch.from_numpy(timesteps),
            torch.from_numpy(weights.copy()),
        )

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            self.np.savez_compressed(
                stream, states=self.states, actions=self.actions, rewards=self.rewards,
                next_states=self.next_states, weights=self.weights, terminals=self.terminals,
                ptr=self.ptr, size=self.size, capacity=self.capacity,
                state_dim=self.state_dim, epsilon=self.epsilon,
            )
        os.replace(temporary, self.path)

    def load(self):
        try:
            with self.np.load(self.path, allow_pickle=False) as archive:
                if int(archive["state_dim"]) != self.state_dim:
                    return
                # Old replay files have no episode boundaries and can create
                # training windows spanning unrelated matches. Reject them rather
                # than silently mixing episodes in the corrected trainer.
                if "terminals" not in archive:
                    self.size, self.ptr, self.epsilon = 0, 0, 1.0
                    return
                old_capacity = int(archive["capacity"])
                old_size = min(int(archive["size"]), old_capacity, self.capacity)
                old_ptr = int(archive["ptr"])
                old_states = archive["states"]
                old_actions = archive["actions"]
                old_rewards = archive["rewards"]
                old_next_states = archive["next_states"]
                old_weights = archive["weights"] if "weights" in archive else self.np.ones(old_capacity, dtype=self.np.float32)
                old_terminals = archive["terminals"] if "terminals" in archive else self.np.zeros(old_capacity, dtype=self.np.bool_)
                self.epsilon = float(archive["epsilon"]) if "epsilon" in archive else 1.0
                # Keep the newest transitions if the configured capacity changed.
                indices = [(old_ptr - old_size + i) % old_capacity for i in range(old_size)]
                if old_size > self.capacity:
                    indices = indices[-self.capacity:]
                count = len(indices)
                self.states[:count] = old_states[indices]
                self.actions[:count] = old_actions[indices]
                self.rewards[:count] = old_rewards[indices]
                self.weights[:count] = old_weights[indices]
                self.terminals[:count] = old_terminals[indices]
                self.next_states[:count] = old_next_states[indices]
                self.size = count
                self.ptr = count % self.capacity
        except (OSError, ValueError, KeyError, EOFError):
            # Corrupt or incompatible local data is ignored; the base checkpoint
            # remains untouched and a fresh buffer is used.
            self.size, self.ptr = 0, 0


class OnDeviceTrainer:
    """Reward-weighted action imitation with bounded replay and separate weights.

    Only gesture-confirmed trajectories enter replay. Per-episode discounted
    returns weight the cross-entropy targets; the model receives shifted prior
    actions, and causal attention prevents future-state/reward leakage. Training
    runs after 100 transitions by default when memory permits; set
    ROYALERL_TRAIN_ON_DEVICE=0 to disable. Ten batch-1 updates are used per battle
    (versus desktop 500 updates at batch 64). No win-rate improvement is assumed.
    """

    CONTEXT_LEN = 10
    MIN_TRANSITIONS = 100

    def __init__(self, model, base_checkpoint: Path, data_dir: Path | None = None):
        import torch
        from .models import model_dimensions
        self.torch = torch
        self.model = model
        self.base_checkpoint = Path(base_checkpoint)
        self.data_dir = Path(data_dir or (Path.home() / ".royalerl"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # Versioned because prior Android adapters trained with batch/action
        # leakage and are not valid starting points under corrected semantics.
        self.adaptive_checkpoint = self.data_dir / "rl_agent_android_adaptive_v2.pt"
        self.buffer = BoundedReplayBuffer(
            capacity=int(os.getenv("ROYALERL_REPLAY_CAPACITY", "1024")),
            state_dim=model_dimensions()[0], path=self.data_dir / "replay_buffer_android_v2.npz",
        )
        self.enabled = os.getenv("ROYALERL_TRAIN_ON_DEVICE", "1").strip().lower() not in {"0", "false", "no", "off"}
        self.updates = max(1, min(100, int(os.getenv("ROYALERL_TRAIN_UPDATES", "10"))))
        self.last_status = "enabled" if self.enabled else "disabled; set ROYALERL_TRAIN_ON_DEVICE=1"
        self.last_loss = None
        self.last_policy_audit = None
        self.adaptive_loaded = False
        self.epsilon = self.buffer.epsilon
        self._load_adaptive()

    def decide_action(self, state: dict, runtime) -> dict | None:
        """Use a strategic fallback until the learned policy changes its top action."""
        from .agent_logic import infer_action

        audit = self.last_policy_audit
        if audit and audit.get("constant_action") is True:
            action = heuristic_legal_action(state)
            if action is not None:
                return action
        if random.random() <= self.epsilon:
            return random_legal_action(state)
        action = infer_action(self.model, state, runtime)
        if action is not None:
            action["exploration"] = False
            return action
        # Desktop runbot falls back to a random legal play for invalid card slots.
        # The Android path extends that guard to empty/underfunded model outputs.
        fallback = random_legal_action(state)
        if fallback is not None:
            fallback["exploration"] = True
            fallback["fallback"] = "model action was not playable"
        return fallback

    def _load_adaptive(self):
        if not self.adaptive_checkpoint.is_file():
            return
        try:
            weights = self.torch.load(self.adaptive_checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights, strict=True)
            self.model.eval()
            self.adaptive_loaded = True
            self.last_status = "loaded saved Android adaptive checkpoint"
        except Exception as exc:
            self.last_status = f"adaptive checkpoint rejected: {type(exc).__name__}: {exc}"

    def learn_from_game(self, game_log: dict) -> dict:
        """Port Agent.learn_from_game and conditionally perform bounded CE updates."""
        import numpy as np
        from .agent_logic import GRID_SIZE, flatten_state

        steps = game_log.get("steps", [])
        returns_weights = discounted_return_weights(
            [step.get("reward", 0.0) for step in steps]
        )
        added = 0
        for step_index, step in enumerate(steps):
            action = step.get("action") or {}
            slot = action.get("card_slot")
            grid = action.get("grid_index")
            if grid is None and action.get("raw_index") is not None:
                slot, grid = divmod(int(action["raw_index"]), GRID_SIZE)
            if slot is None or grid is None or not (0 <= int(slot) < 4 and 0 <= int(grid) < GRID_SIZE):
                continue
            state = flatten_state(step["state"])
            next_state = flatten_state(step["next_state"])
            if state.dtype != np.float32:
                state = state.astype(np.float32)
            if next_state.dtype != np.float32:
                next_state = next_state.astype(np.float32)
            self.buffer.add(
                state, int(slot) * GRID_SIZE + int(grid),
                float(step.get("reward", 0.0)), next_state,
                weight=returns_weights[step_index], done=bool(step.get("done", False)),
            )
            added += 1
        # Do not decay epsilon merely because a game ended; only a successful
        # optimizer pass can reduce exploration, avoiding fallback to a known
        # state-independent policy when training is skipped for RAM/data reasons.
        self.buffer.save()
        if not self.enabled:
            self.last_status = (f"recorded {added} transitions; training disabled; "
                                f"epsilon={self.epsilon:.3f}")
            return {"added": added, "buffer_size": self.buffer.size,
                    "trained": False, "status": self.last_status}
        if added == 0:
            self.last_status = "no tap-authorized transitions in this episode; skipped training"
            return {"added": 0, "buffer_size": self.buffer.size,
                    "trained": False, "status": self.last_status}
        if self.buffer.size < self.MIN_TRANSITIONS:
            self.last_status = f"waiting for {self.MIN_TRANSITIONS} transitions ({self.buffer.size} collected)"
            return {"added": added, "buffer_size": self.buffer.size,
                    "trained": False, "status": self.last_status}
        return self._train(added)

    @staticmethod
    def _available_ram_mb() -> float | None:
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as source:
                for line in source:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            pass
        try:
            return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")) / (1024 * 1024)
        except (OSError, ValueError, AttributeError):
            return None

    def _train(self, added: int) -> dict:
        import torch.nn.functional as F

        torch = self.torch
        available = self._available_ram_mb()
        minimum_ram = float(os.getenv("ROYALERL_TRAIN_MIN_RAM_MB", "512"))
        if available is not None and available < minimum_ram:
            self.last_status = (f"training deferred: {available:.0f} MB available, "
                                f"need {minimum_ram:.0f} MB for safe optimizer allocation")
            return {"added": added, "buffer_size": self.buffer.size,
                    "trained": False, "status": self.last_status}
        batch_size = max(1, min(2, int(os.getenv("ROYALERL_TRAIN_BATCH_SIZE", "1"))))
        optimizer = None
        start = time.monotonic()
        self.model.train()
        losses = []
        try:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
            for _ in range(self.updates):
                states, actions, rewards, timesteps, weights = self.buffer.sample(
                    batch_size, self.CONTEXT_LEN
                )
                if states is None:
                    break
                # The action token at t receives only action_(t-1); feeding the
                # target action at t lets the model copy its answer during training.
                action_history = torch.zeros(
                    (*actions.shape, self.model.act_dim), dtype=torch.float32
                )
                if actions.shape[1] > 1:
                    action_history[:, 1:] = F.one_hot(
                        actions[:, :-1], num_classes=self.model.act_dim
                    ).to(dtype=torch.float32)
                predictions = self.model(states, action_history, rewards, timesteps)
                per_token = F.cross_entropy(
                    predictions.reshape(-1, self.model.act_dim), actions.reshape(-1),
                    reduction="none",
                ).reshape_as(weights)
                loss = (per_token * weights).sum() / weights.sum().clamp_min(1e-6)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if not losses:
                self.model.eval()
                self.last_status = "no trainable sequence sampled"
                return {"added": added, "buffer_size": self.buffer.size,
                        "trained": False, "status": self.last_status}

            temporary = self.adaptive_checkpoint.with_suffix(".pt.tmp")
            torch.save(self.model.state_dict(), temporary)
            os.replace(temporary, self.adaptive_checkpoint)
            self.adaptive_loaded = True
            self.model.eval()
            self.last_loss = sum(losses) / len(losses)
            try:
                from .policy_audit import audit_policy
                self.last_policy_audit = audit_policy(self.model, samples=8)
            except Exception as audit_exc:
                self.last_policy_audit = {"error": f"{type(audit_exc).__name__}: {audit_exc}"}
            responsive = (
                self.last_policy_audit.get("state_independent") is False
                and self.last_policy_audit.get("distinct_action_indices", 0) > 1
            )
            if responsive:
                self.epsilon = max(0.1, self.epsilon * 0.99)
                self.buffer.epsilon = self.epsilon
                self.buffer.save()
            audit_verdict = (self.last_policy_audit or {}).get("verdict", "audit unavailable")
            self.last_status = (f"trained {len(losses)} bounded updates; mean CE loss "
                                f"{self.last_loss:.4f}; policy={audit_verdict}; "
                                f"epsilon={self.epsilon:.3f}; "
                                f"{time.monotonic() - start:.1f}s")
            return {"added": added, "buffer_size": self.buffer.size, "trained": True,
                    "updates": len(losses), "mean_loss": self.last_loss,
                    "status": self.last_status}
        except Exception as exc:
            # Release optimizer tensors before reloading a checkpoint after an OOM.
            if optimizer is not None:
                try:
                    optimizer.zero_grad(set_to_none=True)
                except Exception:
                    pass
                del optimizer
            import gc
            gc.collect()
            # Never leave a partially updated model active if training fails.
            recovery_path = self.adaptive_checkpoint if self.adaptive_loaded else self.base_checkpoint
            try:
                weights = torch.load(recovery_path, map_location="cpu", weights_only=True)
                self.model.load_state_dict(weights, strict=True)
            except Exception:
                pass
            self.model.eval()
            self.last_status = f"training failed and weights reverted: {type(exc).__name__}: {exc}"
            return {"added": added, "buffer_size": self.buffer.size,
                    "trained": False, "status": self.last_status}
