"""Android frame processing using original models and game assets.

The default portable path uses CPU NumPy/Pillow, the trained card classifier,
and original elixir templates. ``ROYALERL_FULL_VISION=1`` additionally loads
EasyOCR and the original YOLOv9 checkpoint via ``legacy_vision``. Those runtime
dependencies are optional because their Termux compatibility and memory cost
remain unverified. When they are not loaded, tower/enemy fields remain
explicitly unavailable, never guessed.

Game-window and screen-state anchors are taken from ``sorted_data/anchors``;
coordinates are mapped onto the legacy 565x1007 plane and back to the capture.
"""
from __future__ import annotations

import io
import os
import time
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from .compat import MODEL_DIR, legacy_config as config
from .game_state import GameStateManager

REFERENCE = config.REFERENCE_RESOLUTION
CARD_CLASSES_PATH = MODEL_DIR / "class_names.txt"
ANCHOR_DIR = MODEL_DIR / "sorted_data" / "anchors"

# The elixir templates are native-resolution 34x26 crops of the potion readout,
# so they are matched directly against the 114x45 legacy crop (all 11 templates
# read back correctly at that scale).
ELIXIR_DEFAULT_THRESHOLD = 0.80

# Anchor templates used to find the game area on a phone screen.
# game_anchor.PNG is a 13x175 flat blue strip: its zero-variance interior makes a
# weak, easily faked correlation, so it needs a high threshold. The "Battle"
# button is a high-detail image and is reliable on the main menu.
GAME_WINDOW_ANCHORS = (("battle_anchor.PNG", 0.62), ("game_anchor.PNG", 0.93))
SCREEN_STATE_ANCHORS = (
    ("IN_BATTLE", "game_anchor.PNG", 0.93),
    ("MAIN_MENU", "battle_anchor.PNG", 0.62),
    ("POST_BATTLE", "ok_anchor.PNG", 0.82),
    ("POST_BATTLE_2", "ok_anchor2.PNG", 0.82),
    ("LUCKY_BOX", "luckybox2.PNG", 0.82),
)
# NOTE: bluecrowns.PNG / redcrowns.PNG are kept in the repository but are not used
# for window bounds: in grayscale the blue template matches the red strip at 0.97,
# so the two edges cannot be told apart. The game area is the full screen width.


def decode_frame(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("Received an empty frame")
    try:
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:  # Pillow raises many exception types here.
        raise ValueError(f"Frame is not a supported image: {exc}") from exc


def normalize_frame(frame: Image.Image) -> Image.Image:
    """Stretch a capture to the legacy 565x1007 coordinate plane."""
    if frame.width < 1 or frame.height < 1:
        raise ValueError("Invalid frame dimensions")
    return frame.resize(REFERENCE, Image.Resampling.BILINEAR)


# --------------------------------------------------------------- game window

@lru_cache(maxsize=8)
def _gray_template(path: str) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(source.convert("L"), dtype=np.float32)


def _correlate_same(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    fa = np.fft.rfft2(a, s=shape)
    fb = np.fft.rfft2(b, s=shape)
    return np.fft.irfft2(fa * np.conj(fb), s=shape)


def _correlate(search: np.ndarray, template: np.ndarray) -> np.ndarray | None:
    """Normalised cross-correlation map of one template over a search image."""
    th, tw = template.shape
    sh, sw = search.shape
    if th > sh or tw > sw:
        return None
    t = template.astype(np.float64)
    t_centered = t - t.mean()
    t_norm = float(np.sqrt((t_centered ** 2).sum()))
    if t_norm < 1e-6:
        return None
    search_f = search.astype(np.float64)
    fh, fw = sh - th + 1, sw - tw + 1

    integral = np.pad(search_f, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    integral_sq = np.pad(search_f * search_f, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def boxsum(ii: np.ndarray) -> np.ndarray:
        return (ii[th:th + fh, tw:tw + fw] - ii[0:fh, tw:tw + fw]
                - ii[th:th + fh, 0:fw] + ii[0:fh, 0:fw])

    win_sum = boxsum(integral)
    win_energy = boxsum(integral_sq)
    count = th * tw
    # Guard against flat windows: without variance the correlation is undefined
    # and would otherwise blow up into false matches.
    variance = np.maximum(win_energy - (win_sum ** 2) / count, 0.0)
    window_std = np.sqrt(variance)
    numerator = _correlate_same(search_f, t_centered, (sh, sw))[:fh, :fw]
    safe = window_std > 1.5 * np.sqrt(count)
    denominator = np.where(safe, t_norm * np.maximum(window_std, 1e-9), 1.0)
    correlation = np.where(safe, numerator / denominator, 0.0)
    return correlation


def _match_template(search: np.ndarray, template: np.ndarray, threshold: float) -> tuple[float, int, int] | None:
    """Pyramid match: coarse pass on a 4x downscale, then a local refinement.

    Returns (score, x, y) of the best match in full-resolution coordinates, or
    None when nothing reaches ``threshold``.
    """
    th, tw = template.shape
    if th > search.shape[0] or tw > search.shape[1]:
        return None

    factor = 4
    coarse_search = search[::factor, ::factor]
    coarse_template = template[::factor, ::factor]
    if coarse_template.shape[0] < 4 or coarse_template.shape[1] < 2:
        coarse_search, coarse_template = search, template
        factor = 1
    coarse = _correlate(coarse_search, coarse_template)
    if coarse is None:
        return None
    index = int(np.argmax(coarse))
    coarse_y, coarse_x = divmod(index, coarse.shape[1])
    score = float(coarse.flat[index])
    if score < threshold - 0.05:
        return None

    # Refine on the full-resolution image around the coarse peak.
    pad = factor * 2
    x0 = max(0, coarse_x * factor - pad)
    y0 = max(0, coarse_y * factor - pad)
    x1 = min(search.shape[1], coarse_x * factor + tw + pad)
    y1 = min(search.shape[0], coarse_y * factor + th + pad)
    fine = _correlate(search[y0:y1, x0:x1], template)
    if fine is None:
        return None
    fine_index = int(np.argmax(fine))
    fy, fx = divmod(fine_index, fine.shape[1])
    best = float(fine.flat[fine_index])
    if best < threshold:
        return None
    return best, x0 + fx, y0 + fy


def _save_debug(name: str, template, boxes=None) -> None:
    """Optional visual dumps, enabled with ROYALERL_DEBUG_VISION=1."""
    import os
    if os.getenv("ROYALERL_DEBUG_VISION") != "1":
        return
    from PIL import ImageDraw
    image = Image.fromarray(template.astype("uint8")).convert("RGB")
    if boxes:
        draw = ImageDraw.Draw(image)
        for box, label in boxes:
            draw.rectangle(box, outline=(255, 0, 0), width=3)
            draw.text((box[0] + 4, box[1] + 4), label, fill=(255, 0, 0))
    image.save(f"/tmp/royalerl_debug_{name}.png")


class GameWindowMapper:
    """Maps a phone screenshot onto the legacy 565x1007 coordinate plane.

    ``reference`` is the rectangle of the physical screen that corresponds to the
    legacy plane. When anchor detection succeeds, cards, elixir and taps all use
    that rectangle; otherwise the whole screen is used (the old behaviour) and the
    state carries ``window: "full-screen fallback"``.
    """

    def __init__(self, left: int = 0, top: int = 0, right: int | None = None,
                 bottom: int | None = None, method: str = "full-screen fallback",
                 score: float | None = None):
        self.left, self.top = left, top
        self.right = right
        self.bottom = bottom
        self.method = method
        self.score = score

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "score": None if self.score is None else round(self.score, 3),
            "box": [self.left, self.top, self.right, self.bottom],
        }

    def to_reference(self, frame: Image.Image) -> Image.Image:
        if self.right is None or self.bottom is None:
            return normalize_frame(frame)
        box = (max(0, self.left), max(0, self.top),
               min(frame.width, self.right), min(frame.height, self.bottom))
        if box[2] - box[0] < 100 or box[3] - box[1] < 100:
            return normalize_frame(frame)
        return frame.crop(box).resize(REFERENCE, Image.Resampling.BILINEAR)

    def to_screen(self, x_ref: float, y_ref: float) -> tuple[int, int]:
        if self.right is None or self.bottom is None:
            return int(x_ref), int(y_ref)
        width = max(1, self.right - self.left)
        height = max(1, self.bottom - self.top)
        return (int(self.left + x_ref * width / REFERENCE[0]),
                int(self.top + y_ref * height / REFERENCE[1]))


def detect_game_window(frame: Image.Image, min_score: float = 0.62) -> GameWindowMapper:
    """Locate the game area with the repository's own anchor screenshots.

    ``game_anchor.PNG`` is a 13x175 vertical blue strip that appears once a match
    is running; ``battle_anchor.PNG`` is the 187x109 "Battle" button on the main
    menu. Either one gives a vertical offset; the crown strips are then used for
    the horizontal bounds.

    The anchors were captured on a 565x1007 screen, but a phone screenshot is
    1080x2400 or larger, where a 187 px wide template matches nothing at all. The
    search therefore runs on a copy scaled to the legacy width, and every result
    is converted back to real screen pixels before it is stored.
    """
    scale = REFERENCE[0] / float(frame.width) if frame.width else 1.0
    if abs(scale - 1.0) > 1e-3:
        work = frame.resize((REFERENCE[0], max(1, int(round(frame.height * scale)))),
                            Image.Resampling.BILINEAR)
    else:
        work = frame
    gray = np.asarray(work.convert("L"), dtype=np.float32)
    _save_debug("frame", gray)

    best: tuple[float, str, int, int, np.ndarray] | None = None
    for name, threshold in GAME_WINDOW_ANCHORS:
        path = ANCHOR_DIR / name
        if not path.is_file():
            continue
        template = _gray_template(str(path))
        match = _match_template(gray, template, max(min_score, threshold))
        if match is None:
            continue
        score, x, y = match
        if best is None or score > best[0]:
            best = (score, name, x, y, template)

    if best is None:
        return GameWindowMapper(method="full-screen fallback", score=None)

    score, name, x, y, template = best
    # Back to real screen pixels. Clash Royale is rendered edge to edge, so the
    # game area is the full screen width; the blue and red crown strips are
    # almost identical in grayscale and cannot be used to bound it (measured:
    # the blue template matches the red strip at 0.97).
    top = max(0, int(round(y / scale)))
    left, right = 0, frame.width

    # The game area always has the legacy 565x1007 aspect ratio, so its height is
    # derived from its width instead of assuming it runs to the bottom of the
    # screen. That distinction matters on a phone with a navigation bar: the black
    # strip below the game would otherwise be squeezed into the reference plane and
    # push the hand and elixir regions out of place.
    height = int(round((right - left) * REFERENCE[1] / float(REFERENCE[0])))
    bottom = min(frame.height, top + height)
    if bottom - top < 0.5 * height:
        bottom = frame.height
    return GameWindowMapper(left, top, right, bottom, method=f"anchor: {name}", score=score)


def classify_game_screen(frame: Image.Image, mapper: GameWindowMapper | None = None) -> dict:
    """Classify the original menu/battle/result screens using legacy anchors."""
    reference = (mapper or GameWindowMapper()).to_reference(frame)
    gray = np.asarray(reference.convert("L"), dtype=np.float32)
    best = None
    for state, filename, threshold in SCREEN_STATE_ANCHORS:
        path = ANCHOR_DIR / filename
        if not path.is_file():
            continue
        template = _gray_template(str(path))
        match = _match_template(gray, template, threshold)
        if match is not None and (best is None or match[0] > best[0]):
            best = (match[0], state, filename)
    if best is None:
        return {"state": "UNKNOWN", "anchor": None, "score": None}
    return {"state": best[1], "anchor": best[2], "score": round(float(best[0]), 3)}


def promote_battle_from_hand(screen_info: dict, hand, confidence,
                             visual_elixir: int | None) -> dict:
    """Recover missed battle anchors from hand/elixir evidence, not a guess alone."""
    visible_cards = sum(card is not None and score >= 0.65
                        for card, score in zip(hand, confidence))
    plausible_cards = sum(card is not None and score >= 0.45
                          for card, score in zip(hand, confidence))
    if screen_info["state"] in {"MAIN_MENU", "UNKNOWN", "IN_BATTLE"} and visible_cards >= 3:
        return {"state": "IN_BATTLE", "anchor": "visible_hand", "score": None}
    if (screen_info["state"] == "UNKNOWN" and plausible_cards >= 2
            and visual_elixir is not None):
        # On a phone, the narrow in-battle anchor can be missed after scaling or
        # UI insets. Require multiple plausible hand cards and a template-confirmed
        # elixir read before using this weaker signal.
        return {"state": "IN_BATTLE", "anchor": "visible_hand_and_elixir", "score": None}
    return screen_info


def _count_template_matches(region: np.ndarray, template: np.ndarray, threshold: float = 0.90) -> int:
    scores = _correlate(region, template)
    if scores is None:
        return 0
    ys, xs = np.where(scores >= threshold)
    if not len(xs):
        return 0
    order = np.argsort(scores[ys, xs])[::-1]
    th, tw = template.shape
    kept = []
    for index in order:
        x, y = int(xs[index]), int(ys[index])
        box = (x, y, x + tw, y + th)
        duplicate = False
        for old in kept:
            ix1, iy1 = max(box[0], old[0]), max(box[1], old[1])
            ix2, iy2 = min(box[2], old[2]), min(box[3], old[3])
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area = (box[2] - box[0]) * (box[3] - box[1])
            old_area = (old[2] - old[0]) * (old[3] - old[1])
            union = area + old_area - intersection
            if union and intersection / union > 0.3:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return len(kept)


def count_battle_crowns(frame: Image.Image) -> dict | None:
    """Count filled blue crowns on each side, matching the original result path."""
    path = ANCHOR_DIR / "bluecrowns.PNG"
    if not path.is_file():
        return None
    gray = np.asarray(frame.convert("L"), dtype=np.float32)
    template = _gray_template(str(path))
    split = int(gray.shape[0] * 0.40)
    opponent = _count_template_matches(gray[:split, :], template)
    player = _count_template_matches(gray[split:, :], template)
    return {"player": player, "opponent": opponent}


# ------------------------------------------------------------------- cards ---

def crop_cards(frame: Image.Image, mapper: GameWindowMapper | None = None) -> list[Image.Image]:
    image = mapper.to_reference(frame) if mapper else normalize_frame(frame)
    cards = []
    for x, y, width, height in config.CARD_OFFSETS_WITH_SIZE:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(image.width, x + width), min(image.height, y + height)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Configured card crop is outside reference frame: {(x, y, width, height)}")
        cards.append(image.crop((x0, y0, x1, y1)))
    return cards


def card_tensor(crop: Image.Image):
    """Exactly torchvision Resize(128) + CenterCrop(128) + ToTensor + Normalize."""
    import torch

    scale = 128.0 / min(crop.size)
    resized = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                          Image.Resampling.BILINEAR)
    left = (resized.width - 128) // 2
    top = (resized.height - 128) // 2
    resized = resized.crop((left, top, left + 128, top + 128))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


def infer_cards(model, class_names, frame: Image.Image, mapper: GameWindowMapper | None = None):
    """Return (labels, confidences) for the four hand slots."""
    import torch

    crops = crop_cards(frame, mapper)
    batch = torch.stack([card_tensor(crop) for crop in crops], dim=0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)
        confidence, prediction = probabilities.max(dim=1)
    labels: list[str | None] = []
    for index in prediction.tolist():
        label = class_names[index]
        labels.append(None if label.lower() == "empty" else label)
    return labels, [round(float(value), 3) for value in confidence.tolist()]


# ------------------------------------------------------------------ elixir ---

def _normalized_template_score(region: np.ndarray, template: np.ndarray) -> float:
    match = _match_template(region, template, -1.0)
    return -1.0 if match is None else match[0]


def read_elixir(frame: Image.Image, mapper: GameWindowMapper | None = None,
                threshold: float = ELIXIR_DEFAULT_THRESHOLD) -> int | None:
    """Read the whole elixir count (0..10) from the original templates.

    The legacy region is 114x45 while the templates are 34x26, so the crop is
    first matched at the template's native scale; if that fails the crop itself
    is scaled by the template/crop height ratio (34/45 ~ 0.76), which is the
    scale the templates were actually captured at. Without the second attempt a
    real phone capture, where the elixir bar is ~45 px tall in reference space,
    never matches.
    """
    image = mapper.to_reference(frame) if mapper else normalize_frame(frame)
    spec = config.ELIXIR_OFFSET
    base = image.crop((spec["x"], spec["y"], spec["x"] + spec["width"], spec["y"] + spec["height"]))
    windows = [base]
    ratio = 34.0 / max(1, base.height)  # template width == template height 34x26
    scaled_height = max(20, int(round(base.height * ratio)))
    scaled_width = max(40, int(round(base.width * ratio)))
    if (scaled_width, scaled_height) != base.size:
        windows.append(base.resize((scaled_width, scaled_height), Image.Resampling.BILINEAR))

    template_dir = MODEL_DIR / "sorted_data" / "elixir"
    for window in windows:
        pixels = np.asarray(window.convert("L"), dtype=np.float32)
        best_label, best_score = None, threshold
        for value in range(11):
            path = template_dir / f"{value}.png"
            if not path.exists():
                continue
            with Image.open(path) as source:
                template = np.asarray(source.convert("L"), dtype=np.float32)
            score = _normalized_template_score(pixels, template)
            if score > best_score:
                best_label, best_score = value, score
        if best_label is not None:
            return best_label
    return None


# --------------------------------------------------------------- processing --

class FrameProcessor:
    """One reusable inference path, with models loaded exactly once per process."""

    def __init__(self, rl_model, card_model, class_names, use_anchor_detection: bool = True,
                 original_vision=None, learner=None):
        self.rl_model = rl_model
        self.card_model = card_model
        self.class_names = list(class_names)
        self.started_at = time.monotonic()
        self.frame_count = 0
        self.action_interval_s = max(0.5, float(os.getenv("ROYALERL_ACTION_INTERVAL_S", "2.0")))
        self.last_decision_at = None
        self.last_fps = 0.0
        self.last_cycle_ms = 0.0
        self.last_window = None
        self.use_anchor_detection = use_anchor_detection
        self.original_vision = original_vision
        self.learner = learner
        self.state_manager = GameStateManager()
        from .legacy_learning import EpisodeRecorder
        self.episode_recorder = EpisodeRecorder()
        self.last_episode = None
        if rl_model is not None:
            from .agent_logic import DecisionRuntime
            self.agent_runtime = DecisionRuntime(rl_model)
        else:
            self.agent_runtime = None

    def infer_cards(self, frame: Image.Image, mapper: GameWindowMapper | None = None):
        return infer_cards(self.card_model, self.class_names, frame, mapper)

    def build_state(self, frame: Image.Image, mapper: GameWindowMapper | None = None) -> dict:
        hand, confidence = self.infer_cards(frame, mapper)
        visual_elixir = read_elixir(frame, mapper)
        active_mapper = mapper or GameWindowMapper()
        window = active_mapper.as_dict()
        screen_info = classify_game_screen(frame, active_mapper)
        # A recognisable hand is an independent in-battle signal when no
        # authoritative result screen was matched (anchor-free synthetic/device
        # frames may otherwise remain UNKNOWN or inherit a menu match).
        screen_info = promote_battle_from_hand(
            screen_info, hand, confidence, visual_elixir
        )
        ocr_data, enemies = None, []
        vision_status = {
            "tower_ocr": "unavailable: full original vision dependencies are not loaded",
            "enemy_detection": "unavailable: full original vision dependencies are not loaded",
        }
        if self.original_vision is not None and screen_info["state"] == "IN_BATTLE":
            reference_frame = active_mapper.to_reference(frame)
            ocr_data, enemies = self.original_vision.analyze(reference_frame)
            vision_status = {
                "tower_ocr": "EasyOCR active (original OCR regions)",
                "enemy_detection": "YOLOv9 active (original checkpoint)",
            }
        elif self.original_vision is not None:
            vision_status = {
                "tower_ocr": "loaded; idle outside an identified battle",
                "enemy_detection": "loaded; idle outside an identified battle",
            }
        state = self.state_manager.construct(
            hand,
            visual_elixir,
            enemies=enemies,
            ocr_data=ocr_data,
            elixir_status="template" if visual_elixir is not None else "not recognized",
            window=window,
            vision_status=vision_status,
            screen_state=screen_info["state"],
        )
        if screen_info["state"] in {"POST_BATTLE", "POST_BATTLE_2", "LUCKY_BOX"}:
            state["screen_anchor"] = {**screen_info,
                                      "crowns": count_battle_crowns(active_mapper.to_reference(frame))}
        else:
            state["screen_anchor"] = screen_info
        state["card_confidence"] = confidence
        state["window"] = window
        return state

    def complete_decision_cycle(self, frame: Image.Image, *, record_experience: bool = True,
                                previous_action_applied: bool = True) -> tuple[dict, dict | None]:
        from .agent_logic import infer_action

        if self.agent_runtime is None:
            raise RuntimeError("DecisionTransformer was not loaded")
        start = time.perf_counter()
        mapper = detect_game_window(frame) if self.use_anchor_detection else GameWindowMapper()
        state = self.build_state(frame, mapper)
        now = time.monotonic()
        completed_episode = None
        if state["screen"] == "IN_BATTLE":
            should_decide = (self.last_decision_at is None or
                             now - self.last_decision_at >= self.action_interval_s)
            if should_decide:
                action = (self.learner.decide_action(state, self.agent_runtime)
                          if self.learner is not None
                          else infer_action(self.rl_model, state, self.agent_runtime))
                self.last_decision_at = now
                state["decision_status"] = "action_selected" if action is not None else "no_legal_action"
                completed_episode = self.episode_recorder.observe(
                    state, action if record_experience else None,
                    previous_action_applied=previous_action_applied,
                )
            else:
                action = None
                state["decision_status"] = "cooldown"
        else:
            action = None
            state["decision_status"] = "not_in_battle"
            self.last_decision_at = None
            completed_episode = self.episode_recorder.observe(
                state, None, previous_action_applied=previous_action_applied
            )
        if action is not None:
            state["decision_diagnostics"] = {
                "status": "action_selected",
                "reason": action.get("policy_reason", action.get("fallback", "model_action")),
            }
        elif state["decision_status"] == "cooldown":
            remaining = max(0.0, self.action_interval_s - (now - (self.last_decision_at or now)))
            state["decision_diagnostics"] = {
                "status": "cooldown",
                "reason": "action interval; waiting for next decision",
                "retry_in_seconds": round(remaining, 2),
            }
        elif state["screen"] != "IN_BATTLE":
            state["decision_diagnostics"] = {
                "status": "not_in_battle",
                "reason": "battle screen was not recognized",
                "screen": state["screen"],
                "screen_anchor": state.get("screen_anchor"),
            }
        else:
            known = [card for card in state.get("hand", []) if card in config.CARD_COSTS]
            affordable = [card for card in known
                          if float(state.get("elixir", 0.0)) >= config.CARD_COSTS[card]]
            if not known:
                reason = "no recognized cards in hand"
            elif not affordable:
                reason = "no recognized card is affordable at detected elixir"
            else:
                reason = "policy returned no action despite playable cards"
            state["decision_diagnostics"] = {
                "status": "no_legal_action",
                "reason": reason,
                "known_cards": known,
                "affordable_cards": affordable,
            }
        if completed_episode is not None:
            if self.learner is not None:
                learning = self.learner.learn_from_game(completed_episode)
                self.last_episode = {
                    "steps": len(completed_episode["steps"]),
                    "terminal_reward": completed_episode["terminal_reward"],
                    "training": learning,
                }
            else:
                self.last_episode = {
                    "steps": len(completed_episode["steps"]),
                    "terminal_reward": completed_episode["terminal_reward"],
                    "training": "not run; trainer is unavailable",
                }
        elapsed = max(time.perf_counter() - start, 1e-6)
        self.frame_count += 1
        self.last_cycle_ms = round(elapsed * 1000.0, 1)
        self.last_window = state["window"]
        instant_fps = 1.0 / elapsed
        self.last_fps = instant_fps if not self.last_fps else (0.75 * self.last_fps + 0.25 * instant_fps)
        return state, action
