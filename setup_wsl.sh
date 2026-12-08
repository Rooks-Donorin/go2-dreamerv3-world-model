#!/usr/bin/env bash
# One-time setup on Ubuntu (WSL2 on Windows, or native Linux) with an NVIDIA GPU.
#
# Before running this on Windows:
#   1. Install/update the normal NVIDIA Windows driver (it already supports WSL;
#      do NOT install a Linux NVIDIA driver inside WSL).
#   2. In PowerShell:  wsl --install -d Ubuntu-24.04   (then reboot if asked)
#   3. Inside Ubuntu, check the GPU is visible:  nvidia-smi
#
# Then, inside Ubuntu:
#   git clone --recursive https://github.com/Rooks-Donorin/go2-dreamerv3-world-model.git
#   cd go2-dreamerv3-world-model
#   bash setup_wsl.sh
set -euo pipefail

# A sourced ROS environment (e.g. /opt/ros/jazzy/setup.bash in ~/.bashrc)
# puts ROS's Python 3.12 packages on PYTHONPATH, which breaks this Python 3.11
# venv (pytest plugins, mismatched compiled modules). Ignore it here.
unset PYTHONPATH
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

sudo apt-get update
sudo apt-get install -y git ffmpeg libegl1 libgl1 libosmesa6 curl

# uv gives us Python 3.11 without touching the system Python.
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

git submodule update --init --recursive
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install "jax[cuda12]==0.4.33"
uv pip install -r requirements.txt

python - <<'PY'
import jax
print('JAX devices:', jax.devices())
assert any(d.platform == 'gpu' for d in jax.devices()), \
    'No GPU visible to JAX - check nvidia-smi inside WSL.'
PY
python -m pytest tests -q
echo
echo 'Setup done. Activate the environment with:  source .venv/bin/activate'
