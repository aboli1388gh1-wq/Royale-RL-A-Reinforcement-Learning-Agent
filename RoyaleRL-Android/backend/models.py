"""Strict CPU-only loaders for the repository's unchanged state-dict weights.

Parameter names/shapes remain checkpoint-compatible with the legacy model, while
attention uses the intended batch-first causal sequence semantics. This corrects
a legacy train/inference mismatch: MultiheadAttention defaulted to sequence-first
although callers supplied batch-first tensors. This module avoids importing the
legacy training replay buffer (which eagerly reserves hundreds of MB).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .compat import MODEL_DIR, legacy_config as config


class ModelCompatibilityError(RuntimeError):
    pass


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # Termux PyTorch is a native package, not a pip wheel.
        raise RuntimeError(
            "CPU PyTorch is not installed in this Termux Python. Install a compatible "
            "ARM64 Termux PyTorch package first; see RoyaleRL-Android/README.md."
        ) from exc
    return torch, nn


def model_dimensions() -> tuple[int, int, int]:
    # Original representation: elixir + 6 towers + four hand one-hots + 20 boxes.
    state_dim = 1 + 6 + (4 * config.NUM_CARD_TYPES) + (20 * 4)
    # Original action space: 106 cards x 18x30 grid, plus one no-op card index.
    action_dim = (config.NUM_CARD_TYPES + 1) * 18 * 30
    return state_dim, action_dim, config.NUM_CARD_TYPES


def build_decision_transformer():
    torch, nn = _require_torch()

    class Block(nn.Module):
        def __init__(self, h_dim, n_heads, drop_p):
            super().__init__()
            # Inputs are batch-first throughout this port. The legacy module
            # omitted batch_first=True, which made a batch of one become a
            # one-token sequence and prevented attention across state/action/reward.
            self.attn = nn.MultiheadAttention(h_dim, n_heads, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(h_dim, 4 * h_dim), nn.GELU(),
                                    nn.Linear(4 * h_dim, h_dim), nn.Dropout(drop_p))
            self.ln1, self.ln2 = nn.LayerNorm(h_dim), nn.LayerNorm(h_dim)

        def forward(self, x):
            # Token order is state_t, previous_action_t, reward_t. Causal attention
            # prevents the action prediction from reading future states/rewards.
            token_count = x.shape[1]
            causal_mask = torch.triu(
                torch.ones((token_count, token_count), dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            x = x + self.attn(x, x, x, attn_mask=causal_mask, need_weights=False)[0]
            x = self.ln1(x)
            x = x + self.ff(x)
            return self.ln2(x)

    class DecisionTransformer(nn.Module):
        def __init__(self, state_dim, act_dim, n_blocks=3, h_dim=128,
                     context_len=10, n_heads=1, drop_p=0.1):
            super().__init__()
            self.state_dim, self.act_dim, self.h_dim = state_dim, act_dim, h_dim
            self.embed_state = nn.Linear(state_dim, h_dim)
            self.embed_action = nn.Linear(act_dim, h_dim)
            self.embed_reward = nn.Linear(1, h_dim)
            self.embed_timestep = nn.Embedding(context_len, h_dim)
            self.embed_ln = nn.LayerNorm(h_dim)
            self.transformer_blocks = nn.ModuleList(
                [Block(h_dim, n_heads, drop_p) for _ in range(n_blocks)])
            self.predict_action = nn.Sequential(nn.Linear(h_dim, act_dim), nn.Tanh())

        def forward(self, states, actions, rewards, timesteps):
            batch_size, seq_len, _ = states.shape
            # Preserve the original model's forward logic: its passed timestep
            # tensor is ignored and positions are generated from sequence length.
            timesteps = torch.arange(seq_len, device=states.device).unsqueeze(0).repeat(batch_size, 1)
            time_embs = self.embed_timestep(timesteps)
            state_embs = self.embed_state(states) + time_embs
            action_embs = self.embed_action(actions) + time_embs
            reward_embs = self.embed_reward(rewards) + time_embs
            stacked_inputs = torch.stack((state_embs, action_embs, reward_embs), dim=1)
            stacked_inputs = stacked_inputs.permute(0, 2, 1, 3).reshape(batch_size, 3 * seq_len, self.h_dim)
            x = self.embed_ln(stacked_inputs)
            for block in self.transformer_blocks:
                x = block(x)
            x = x.reshape(batch_size, seq_len, 3, self.h_dim).permute(0, 2, 1, 3)
            return self.predict_action(x[:, 1])

    return DecisionTransformer


def load_rl_model(path: str | Path | None = None):
    torch, _ = _require_torch()
    state_dim, action_dim, _ = model_dimensions()
    selected = Path(path) if path else MODEL_DIR / "rl_agent.pt"
    if not selected.is_file():
        raise FileNotFoundError(f"RL checkpoint not found: {selected}")
    net = build_decision_transformer()(state_dim, action_dim, 3, 128, 10, 1, 0.1)
    try:
        checkpoint = torch.load(str(selected), map_location="cpu", weights_only=True)
        net.load_state_dict(checkpoint, strict=True)
    except Exception as exc:
        raise ModelCompatibilityError(
            f"Checkpoint {selected.name} does not strictly match the original DecisionTransformer "
            f"(expected state={state_dim}, action={action_dim}, 3 blocks, hidden=128, context=10): {exc}"
        ) from exc
    net.to("cpu").eval()
    return net


def build_card_classifier(class_count: int):
    torch, nn = _require_torch()
    try:
        from torchvision import models
    except Exception as exc:
        raise RuntimeError(
            "The hand classifier architecture requires a torchvision build compatible with "
            "the installed CPU PyTorch."
        ) from exc
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, class_count)
    return net


def load_card_classifier(path: str | Path | None = None):
    torch, _ = _require_torch()
    selected = Path(path) if path else MODEL_DIR / "hand_classifier_best.pth"
    classes = [line.strip() for line in (MODEL_DIR / "class_names.txt").read_text().splitlines() if line.strip()]
    if not selected.is_file():
        raise FileNotFoundError(f"Card checkpoint not found: {selected}")
    net = build_card_classifier(len(classes))
    try:
        weights: Any = torch.load(str(selected), map_location="cpu", weights_only=True)
        net.load_state_dict(weights, strict=True)
    except Exception as exc:
        raise ModelCompatibilityError(
            f"{selected.name} is not a strict MobileNetV2 state_dict matching class_names.txt: {exc}"
        ) from exc
    net.to("cpu").eval()
    return net, classes
