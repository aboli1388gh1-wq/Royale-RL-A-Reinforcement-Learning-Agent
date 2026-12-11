"""Adapters for the original desktop agent's YOLOv9 and EasyOCR perception.

The Android port supplies frames from MediaProjection and maps them to the
legacy 565x1007 reference plane. This module reuses the original checkpoint and
algorithms rather than silently substituting empty enemy/tower observations.
It is loaded explicitly by the full-agent mode because EasyOCR/YOLO have large
native/runtime dependencies on Termux.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .compat import MODEL_DIR, legacy_config as config


class OriginalVisionExtras:
    """The original EasyOCR tower reader and custom YOLOv9 enemy detector."""

    TRAINING_RESOLUTION = (640, 640)
    CONFIDENCE = 0.30

    def __init__(self, model_dir: Path = MODEL_DIR):
        try:
            import torch
            import cv2
            import easyocr
        except Exception as exc:
            raise RuntimeError(
                "Full original vision needs Termux OpenCV and EasyOCR in addition "
                "to torch/torchvision. Install the full-vision dependencies; "
                "the agent will not pretend enemies or tower OCR are available."
            ) from exc

        self.torch = torch
        self.cv2 = cv2
        self.reader = easyocr.Reader(["en"], gpu=False)
        checkpoint = Path(model_dir) / "enemy_boundary_detector.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Original YOLO checkpoint not found: {checkpoint}")
        try:
            # This is the loading path used by the original vision.py. The file
            # is a serialized YOLO model, not a state_dict for weights_only=True.
            self.detector = torch.hub.load(
                "WongKinYiu/yolov9", "custom", path=str(checkpoint), trust_repo=True
            )
            self.detector.to("cpu")
            self.detector.eval()
        except Exception as exc:
            raise RuntimeError(
                "Could not load the original YOLOv9 checkpoint through the "
                f"original Torch Hub loader: {type(exc).__name__}: {exc}"
            ) from exc

        names = getattr(self.detector, "names", {})
        self.enemy_names = names if isinstance(names, (list, tuple)) else [
            names[key] for key in sorted(names)
        ] if isinstance(names, dict) else []
        self.ocr_keys = tuple(item["name"] for item in config.OCR_OFFSETS)

    def read_towers(self, frame: Image.Image) -> dict:
        """Read the original numeric OCR regions from a reference-size frame."""
        values = {}
        for spec in config.OCR_OFFSETS:
            x, y = int(spec["x_offset"]), int(spec["y_offset"])
            region = frame.crop((x, y, x + int(spec["width"]), y + int(spec["height"])))
            results = self.reader.readtext(np.asarray(region), allowlist="0123456789:")
            values[spec["name"]] = " ".join(str(row[1]) for row in results).strip() or None
        return values

    def detect_enemies(self, frame: Image.Image) -> list[dict]:
        """Run the original YOLO detector and return reference-space xyxy boxes."""
        rgb = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        original_h, original_w = rgb.shape[:2]
        resized = self.cv2.resize(rgb, self.TRAINING_RESOLUTION)
        with self.torch.inference_mode():
            results = self.detector(resized)
        detections = results.xyxy[0]
        if hasattr(detections, "detach"):
            detections = detections.detach().cpu().tolist()
        x_scale = original_w / self.TRAINING_RESOLUTION[0]
        y_scale = original_h / self.TRAINING_RESOLUTION[1]
        output = []
        for row in detections:
            x1, y1, x2, y2, confidence, class_id = row[:6]
            if float(confidence) < self.CONFIDENCE:
                continue
            class_index = int(class_id)
            name = (self.enemy_names[class_index]
                    if 0 <= class_index < len(self.enemy_names) else str(class_index))
            output.append({
                "name": name,
                "confidence": float(confidence),
                "box": (int(x1 * x_scale), int(y1 * y_scale),
                        int(x2 * x_scale), int(y2 * y_scale)),
            })
        return output

    def analyze(self, frame: Image.Image) -> tuple[dict, list[dict]]:
        return self.read_towers(frame), self.detect_enemies(frame)
