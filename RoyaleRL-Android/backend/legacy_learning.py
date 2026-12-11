"""Reward, trajectory, and bounded on-device training adapters.

The original desktop runbot uses the same reward terms and a DecisionTransformer
cross-entropy trainer, but allocates a 100,000-item float64 replay buffer and runs
500 updates with batch size 64 after each battle. That footprint is unsafe on a
phone. This module preserves the original state/action/reward representation and
loss while providing an opt-in bounded float32 buffer and conservative update
budget. It never overwrites the repository's base checkpoint.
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
        """Record one state transition; return the completed episode if it ended."""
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
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.epsilon = 1.0
        if self.path and self.path.is_file():
            self.load()

    def add(self, state, action: int, reward: float, next_state):
        self.states[self.ptr] = state
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.next_states[self.ptr] = next_state
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, context_len: int):
        import torch
        if self.size < context_len:
            return None, None, None, None
        starts = self.np.random.randint(0, self.size - context_len + 1, size=batch_size)
        states = self.np.stack([self.states[i:i + context_len] for i in starts])
        actions = self.np.stack([self.actions[i:i + context_len] for i in starts])
        rewards = self.np.stack([self.rewards[i:i + context_len] for i in starts])[:, :, None]
        timesteps = self.np.tile(self.np.arange(context_len, dtype=self.np.int64), (batch_size, 1))
        return (
            torch.from_numpy(states.copy()), torch.from_numpy(actions.astype(self.np.int64, copy=True)),
            torch.from_numpy(rewards.copy()), torch.from_numpy(timesteps),
        )

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            self.np.savez_compressed(
                stream, states=self.states, actions=self.actions, rewards=self.rewards,
                next_states=self.next_states, ptr=self.ptr, size=self.size,
                capacity=self.capacity, state_dim=self.state_dim, epsilon=self.epsilon,
            )
        os.replace(temporary, self.path)

    def load(self):
        try:
            with self.np.load(self.path, allow_pickle=False) as archive:
                if int(archive["state_dim"]) != self.state_dim:
                    return
                old_capacity = int(archive["capacity"])
                old_size = min(int(archive["size"]), old_capacity, self.capacity)
                old_ptr = int(archive["ptr"])
                old_states = archive["states"]
                old_actions = archive["actions"]
                old_rewards = archive["rewards"]
                old_next_states = archive["next_states"]
                self.epsilon = float(archive["epsilon"]) if "epsilon" in archive else 1.0
                # Keep the newest transitions if the configured capacity changed.
                indices = [(old_ptr - old_size + i) % old_capacity for i in range(old_size)]
                if old_size > self.capacity:
                    indices = indices[-self.capacity:]
                count = len(indices)
                self.states[:count] = old_states[indices]
                self.actions[:count] = old_actions[indices]
                self.rewards[:count] = old_rewards[indices]
                self.next_states[:count] = old_next_states[indices]
                self.size = count
                self.ptr = count % self.capacity
        except (OSError, ValueError, KeyError, EOFError):
            # Corrupt or incompatible local data is ignored; the base checkpoint
            # remains untouched and a fresh buffer is used.
            self.size, self.ptr = 0, 0


class OnDeviceTrainer:
    """Original CE training objective, using a bounded replay and separate weights.

    Training runs after tap-authorized episodes by default when memory permits;
    set ROYALERL_TRAIN_ON_DEVICE=0 to disable it. Default budget is ten batch-1
    updates per battle (versus desktop 500 updates at batch 64). The buffer and
    adaptive checkpoint live outside the git checkout and base weights are intact.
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
        self.adaptive_checkpoint = self.data_dir / "rl_agent_android_adaptive.pt"
        self.buffer = BoundedReplayBuffer(
            capacity=int(os.getenv("ROYALERL_REPLAY_CAPACITY", "1024")),
            state_dim=model_dimensions()[0], path=self.data_dir / "replay_buffer_android.npz",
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
        """Mirror Agent.decide_action: epsilon-random legal move, else model."""
        from .agent_logic import infer_action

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
        added = 0
        for step in steps:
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
            self.buffer.add(state, int(slot) * GRID_SIZE + int(grid),
                            float(step.get("reward", 0.0)), next_state)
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
                states, actions, rewards, timesteps = self.buffer.sample(batch_size, self.CONTEXT_LEN)
                if states is None:
                    break
                one_hot = F.one_hot(actions, num_classes=self.model.act_dim).to(dtype=torch.float32)
                predictions = self.model(states, one_hot, rewards, timesteps)
                loss = F.cross_entropy(predictions.reshape(-1, self.model.act_dim), actions.reshape(-1))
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
