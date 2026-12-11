"""Compatibility helpers for importing the unchanged legacy configuration."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = REPO_ROOT / "RoyaleRL"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

import config as legacy_config  # noqa: E402

MODEL_DIR = LEGACY_ROOT
