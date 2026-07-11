#!/bin/bash
# One-shot environment setup for the Muninn + Diffuser benchmark.
#
# Prerequisites (cannot be automated):
#   - MuJoCo 2.1 binary at ~/.mujoco/mujoco210 (https://github.com/google-deepmind/mujoco/releases/tag/2.1.0)
#   - uv (https://docs.astral.sh/uv/)
#   - NVIDIA GPU + driver (CUDA 12.8 wheels are installed below)
#
# Creates .venv at the repo root with: muninn (editable), CUDA torch,
# gym 0.23 + mujoco-py 2.1 + d4rl, and the diffuser package (editable).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # integrations/diffuser
ROOT="$(cd "$HERE/../.." && pwd)"                       # repo root

cd "$ROOT"
uv venv --python 3.10 .venv
source .venv/bin/activate

# core: torch (CUDA), muninn
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch
uv pip install -e "$ROOT"

# benchmark deps
uv pip install "numpy==1.26.4" "Cython==0.29.37"
uv pip install gym==0.23.1 einops typed-argument-parser h5py termcolor click \
    matplotlib tqdm imageio imageio-ffmpeg gitpython scikit-video

# mujoco-py (compiles against ~/.mujoco/mujoco210)
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
uv pip install "mujoco-py==2.1.2.14" --no-build-isolation

# d4rl (its setup.py pins stale deps; install the needed ones manually)
uv pip install dm_control mujoco pybullet
uv pip install "git+https://github.com/aravindr93/mjrl@master" --no-deps
uv pip install "git+https://github.com/Farama-Foundation/d4rl@master" --no-deps

# the diffuser package itself
uv pip install -e "$HERE" --no-deps

# build the mujoco-py extension and check the envs
python -c "import mujoco_py; print('mujoco_py OK', mujoco_py.__version__)"
python -c "import gym, d4rl; gym.make('halfcheetah-medium-v2'); gym.make('walker2d-medium-v2'); print('d4rl envs OK')"

echo "Setup complete. Activate with:  source $HERE/env.sh"
