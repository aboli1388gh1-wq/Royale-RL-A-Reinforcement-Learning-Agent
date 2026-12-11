#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

if ! command -v pkg >/dev/null 2>&1; then
  echo "Run this script inside Termux (pkg was not found)." >&2
  exit 1
fi

cd "$(dirname "$0")"

# Use Termux's own Python and native packages together. Package versions and
# Python ABIs vary over time; verify imports under the actual installed runtime
# rather than assuming a fixed Python version or using pip's manylinux wheels.
# Do not run `pkg upgrade` here: it can redownload/upgrade the whole Termux
# environment every time this setup script is rerun.
echo "Refreshing package metadata and installing missing native CPU dependencies."
pkg update
pkg install -y git python python-numpy python-pillow python-torch python-torchvision

# Ensure native Termux builds can import before creating the venv.
python - <<'PY'
import sys
import numpy
import PIL
import torch
import torchvision
print("Python:", sys.version.split()[0])
print("NumPy:", numpy.__version__)
print("Pillow:", PIL.__version__)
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
if python - <<'PY'
import torch, torchvision
print("Virtual environment sees native torch:", torch.__version__, torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
PY
then
  echo "Setup complete. Run: source .venv/bin/activate && python -m backend.server"
else
  echo "A required native package failed to import under the current Termux Python." >&2
  echo "Check the package versions and errors above; do not install pip manylinux torch wheels on Android." >&2
  exit 2
fi
