#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail

if ! command -v pkg >/dev/null 2>&1; then
  echo "Run this script inside Termux (pkg was not found)." >&2
  exit 1
fi

cd "$(dirname "$0")"

# Recorded behaviour (verified against Termux package metadata on 2026-12-11):
#   python-torch      2.15.0   built for Termux Python 3.14.10
#   python-torchvision 0.29.2   built for Termux Python 3.14.10
# A Python 3.13.13 interpreter CANNOT import them (wrong libpython ABI), and pip's
# manylinux cp313 wheels need glibc + nvidia-* CUDA libraries Android does not ship.
# So: the Termux packages work only after Termux upgrades Python to 3.14.x.
# If Python must stay at 3.13.13, skip this script; the backend still runs and
# reports the import error instead of pretending inference works.
echo "Updating Termux packages. This will update Termux Python to the 3.14 ABI that python-torch is built for."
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
if python - <<'PY'
import torch, torchvision
print("Virtual environment sees native torch:", torch.__version__, torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
PY
then
  echo "Setup complete. Run: source .venv/bin/activate && python -m backend.server"
else
  echo "PyTorch is not importable under this interpreter (expected on Python 3.13.13)." >&2
  echo "The backend and the Android app will report this instead of running inference." >&2
  echo "Run 'pkg install python-torch' and use Termux Python 3.14.x if you can accept the version change." >&2
  exit 2
fi
