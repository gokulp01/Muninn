# Muninn × Diffuser benchmark

Muninn applied to [Diffuser](https://github.com/jannerm/diffuser) (Janner et
al., 2022) with value-guided sampling on the D4RL locomotion tasks. The
original Diffuser codebase lives in this directory unchanged apart from small
compatibility patches (its README is `README_DIFFUSER.md`); the Muninn side is
`muninn_diffuser/` (the adapter + policy) and the `scripts/muninn_*.py`
runners, built on the model-agnostic `muninn` package at the repo root.

## Adapter in a nutshell

`muninn_diffuser.DiffuserAdapter` maps Diffuser onto `muninn.DiffusionAdapter`:

- **probe** — time embedding + first down-block of the `TemporalUnet`,
  mean-pooled over the horizon (a few % of a full forward)
- **compute** — the expensive per-step work: n value-guide ascent steps + one
  denoiser evaluation (exactly `n_step_guided_p_sample`'s inner computation)
- **posterior** — `predict_start_from_noise` + `q_posterior` (affine DDPM update)
- **condition** — `apply_conditioning` (inpaints the observed state)

`muninn_diffuser.MuninnGuidedPolicy` is a drop-in replacement for
`sampling.GuidedPolicy`. In full-compute mode it reproduces the original
guided sampler **bit-for-bit** (`scripts/muninn_test.py`).

## Setup

```bash
# prerequisites: uv, MuJoCo 2.1 at ~/.mujoco/mujoco210, NVIDIA GPU
bash setup_env.sh          # creates .venv at the repo root
source env.sh              # activate + MuJoCo env vars
```

Pretrained models: download Diffuser's released checkpoints into
`logs/pretrained` (see `README_DIFFUSER.md`, "Downloading weights"). The D4RL
datasets download automatically on first use.

## Run

```bash
# 0. correctness checks (bitwise parity, budget mechanics)
python scripts/muninn_test.py --dataset halfcheetah-medium-v2 --logbase logs/pretrained --vis_freq -1

# 1. calibrate: full-compute rollouts + ghost bookkeeping -> conformal U_t tables
python scripts/muninn_calibrate.py --dataset halfcheetah-medium-v2 --logbase logs/pretrained --vis_freq -1

# 2. inspect the budget scale, pick eta
python scripts/muninn_eta_probe.py --dataset halfcheetah-medium-v2 --logbase logs/pretrained --vis_freq -1

# 3. evaluate Full vs Muninn
python scripts/muninn_eval.py --dataset halfcheetah-medium-v2 --logbase logs/pretrained --vis_freq -1 --mode full
python scripts/muninn_eval.py --dataset halfcheetah-medium-v2 --logbase logs/pretrained --vis_freq -1 --mode muninn --eta 4.2

# 4. results table
python scripts/muninn_report.py logs/pretrained/*/muninn/eval_*.json
```

Same commands with `--dataset walker2d-medium-v2` (use `--eta 10.3`).
Headline results are in the repo-root `RESULTS.md`.

Reported metrics: D4RL normalized score, wall-clock latency per planning call,
denoiser evaluations per diffusion step, and paired deviation `E[d]` /
violation rate `p_viol = P(d > eta)` measured against a full-compute chain on
the same noise sequence.
