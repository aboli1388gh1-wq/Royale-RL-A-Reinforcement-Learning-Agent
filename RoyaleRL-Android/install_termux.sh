#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

if ! command -v pkg >/dev/null 2>&1; then
  echo "Run this script inside Termux (pkg was not found)." >&2
  exit 1
fi

cd "$(dirname "$0")"
echo "Updating Termux packages. This may update Termux Python to the repository ABI."
pkg update
pkg upgrade -y
pkg install -y git python python-numpy python-pillow python-torch python-torchvision

# Ensure native Termux builds can import before creating the venv.
python - <<'PY'
import sys
import numpy
from PIL import Image
import torch
import torchvision
print("Python:", sys.version.split()[0])
print("NumPy:", numpy.__version__)
print("Pillow:", Image.__module__)
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    raise SystemExit("Expected CPU-only execution, but CUDA reports available")
PY

python -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --no-deps -r requirements.txt
python - <<'PY'
import torch, torchvision
print("Virtual environment sees native torch:", torch.__version__, torchvision.__version__)
PY

echo "Setup complete. Run: source .venv/bin/activate && python -m backend.server"
