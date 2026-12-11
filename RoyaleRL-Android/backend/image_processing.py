"""Pillow/NumPy image path; no desktop capture or OpenCV dependency."""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .compat import MODEL_DIR, legacy_config as config
from .game_state import GameStateManager

REFERENCE = config.REFERENCE_RESOLUTION
CARD_CLASSES_PATH = MODEL_DIR / "class_names.txt"


def decode_frame(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("Received an empty frame")
    try:
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Frame is not a supported image: {exc}") from exc


def normalize_frame(frame: Image.Image) -> Image.Image:
    """Map a full portrait capture to the legacy 565x1007 coordinate plane.

    The legacy game used a detected game-window rectangle; Android supplies the
    full display. Stretching to the reference plane keeps all placements mapped
    proportionally to that display and is the least surprising full-screen mode.
    """
    if frame.width < 1 or frame.height < 1:
        raise ValueError("Invalid frame dimensions")
    return frame.resize(REFERENCE, Image.Resampling.BILINEAR)


def crop_cards(frame: Image.Image) -> list[Image.Image]:
    image = normalize_frame(frame)
    cards = []
    for x, y, width, height in config.CARD_OFFSETS_WITH_SIZE:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(image.width, x + width), min(image.height, y + height)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Configured card crop is outside reference frame: {(x, y, width, height)}")
        cards.append(image.crop((x0, y0, x1, y1)))
    return cards


def _gray_u8(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _normalized_template_score(region: np.ndarray, template: np.ndarray) -> float:
    """Maximum zero-mean normalized cross-correlation over a small ROI."""
    height, width = template.shape
    if region.shape[0] < height or region.shape[1] < width:
        return -1.0
    windows = np.lib.stride_tricks.sliding_window_view(region, (height, width))
    # Flattened dot products, but avoid materializing a copy of the window tensor.
    dots = np.einsum("ijkl,kl->ij", windows.astype(np.float32), template.astype(np.float32), optimize=True)
    sums = windows.sum(axis=(-1, -2), dtype=np.float64)
    sums_sq = np.square(windows, dtype=np.float64).sum(axis=(-1, -2))
    count = height * width
    template_f = template.astype(np.float64)
    template_centered = template_f - template_f.mean()
    template_norm = float(np.sqrt(np.square(template_centered).sum()))
    window_var = np.maximum(sums_sq - (sums * sums / count), 1.0)
    numerator = dots - sums * float(template_f.mean())
    scores = numerator / np.sqrt(window_var * max(template_norm * template_norm, 1.0))
    return float(np.max(scores))


def read_elixir(frame: Image.Image, threshold: float = 0.80) -> int | None:
    normalized = normalize_frame(frame)
    spec = config.ELIXIR_OFFSET
    roi = normalized.crop((spec["x"], spec["y"], spec["x"] + spec["width"], spec["y"] + spec["height"]))
    pixels = _gray_u8(roi)
    best_label, best_score = None, threshold
    template_dir = MODEL_DIR / "sorted_data" / "elixir"
    for value in range(11):
        path = template_dir / f"{value}.png"
        if not path.exists():
            continue
        with Image.open(path) as source:
            template = _gray_u8(source)
        score = _normalized_template_score(pixels, template)
        if score > best_score:
            best_label, best_score = value, score
    return best_label


class FrameProcessor:
    """One reusable inference path, with models loaded exactly once per process."""
    def __init__(self, rl_model, card_model, class_names):
        self.rl_model = rl_model
        self.card_model = card_model
        self.class_names = list(class_names)
        self.started_at = time.monotonic()
        self.frame_count = 0
        self.last_fps = 0.0
        self.state_manager = GameStateManager()
        if rl_model is not None:
            from .agent_logic import DecisionRuntime
            self.agent_runtime = DecisionRuntime(rl_model)
        else:
            self.agent_runtime = None

    def infer_cards(self, frame: Image.Image) -> list[str | None]:
        import torch
        crops = crop_cards(frame)
        tensors = []
        for crop in crops:
            # Match torchvision Resize(128), CenterCrop(128), ToTensor, ImageNet norm.
            scale = 128.0 / min(crop.size)
            resized = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.BILINEAR)
            left = (resized.width - 128) // 2
            top = (resized.height - 128) // 2
            resized = resized.crop((left, top, left + 128, top + 128))
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())
            tensor = (tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            tensors.append(tensor)
        batch = torch.stack(tensors, dim=0)
        with torch.inference_mode():
            predictions = self.card_model(batch).argmax(dim=1).tolist()
        result = []
        for index in predictions:
            label = self.class_names[index]
            result.append(None if label.lower() == "empty" else label)
        return result

    def build_state(self, frame: Image.Image) -> dict:
        # The old OCR step depended on EasyOCR and desktop-oriented OpenCV. Do not
        # fabricate tower health/time: preserve the same keys, explicitly unknown.
        hand = self.infer_cards(frame)
        visual_elixir = read_elixir(frame)
        return self.state_manager.construct(
            hand, visual_elixir, enemies=[],
            elixir_status="template" if visual_elixir is not None else "not recognized",
        )

    def complete_decision_cycle(self, frame: Image.Image) -> tuple[dict, dict | None]:
        import torch
        from .agent_logic import infer_action
        if self.agent_runtime is None:
            raise RuntimeError("DecisionTransformer was not loaded")
        start = time.perf_counter()
        state = self.build_state(frame)
        action = infer_action(self.rl_model, state, self.agent_runtime)
        elapsed = max(time.perf_counter() - start, 1e-6)
        self.frame_count += 1
        instant_fps = 1.0 / elapsed
        self.last_fps = instant_fps if not self.last_fps else (0.75 * self.last_fps + 0.25 * instant_fps)
        return state, action
