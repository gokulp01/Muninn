# source this before running the benchmark scripts
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # integrations/diffuser
_ROOT="$(cd "$_HERE/../.." && pwd)"                      # repo root

source "$_ROOT/.venv/bin/activate"
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
export D4RL_SUPPRESS_IMPORT_ERROR=1
