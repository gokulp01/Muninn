'''
Correctness checks for the Muninn + Diffuser integration (no env stepping):
 1. analytic sensitivity coefficients are sane,
 2. full-compute mode of muninn.cached_sample_loop reproduces the original
    Diffuser guided sampler exactly (injected noise, bitwise),
 3. ghost recording produces (s, delta) pairs with sane magnitudes,
 4. muninn mode with a synthetic calibrator runs, respects forbidden regions,
    and reduces denoiser evaluations.
'''

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))                                      # integration root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(_here))))   # repo root (muninn)

import numpy as np
import torch

from muninn import Calibrator, cached_sample_loop, ddpm_sensitivity

import diffuser.sampling as sampling
import diffuser.utils as utils
from diffuser.models.helpers import apply_conditioning
from muninn_diffuser import MuninnGuidedPolicy, load_experiment


class Parser(utils.Parser):
    dataset: str = 'halfcheetah-medium-v2'
    config: str = 'config.locomotion'


args = Parser().parse_args('plan')

policy, dataset, diffusion = load_experiment(args)
adapter = policy.adapter
guide = policy.guide
T = diffusion.n_timesteps

## ---- 1. coefficients ----
coefs = ddpm_sensitivity(adapter.alphas_cumprod())
print('\n[test 1] coefficients (i: K, A):')
for i in [0, 1, 2, 5, 10, 15, 17, 19]:
    print(f'  i={i:2d} | K={coefs["K"][i]:.4f} A={coefs["A"][i]:.4f}')
assert coefs['A'][0] == 1.0 and np.all(np.diff(coefs['A']) >= 0)

## ---- 2. exact parity with the original guided sampler ----
## GPU kernels inside the guided step advance the CUDA RNG offset, so a
## pre-drawn noise pack cannot be bitwise-aligned with the original loop via
## seeding alone; instead we log the original chain's actual noise draws and
## inject them into the muninn loop, which must then match exactly.
observation = dataset.env.reset()
conditions = {0: observation}

B = args.batch_size
cond_t = policy._format_conditions(
    {k: policy.preprocess_fn(v) for k, v in conditions.items()}, B)
shape = adapter.sample_shape(B)
device = adapter.device
sk = dict(scale=args.scale, t_stopgrad=args.t_stopgrad,
          n_guide_steps=args.n_guide_steps, scale_grad_by_std=args.scale_grad_by_std)

noises_logged = []
_orig_randn_like = torch.randn_like
def _logging_randn_like(x, **kw):
    n = _orig_randn_like(x, **kw)
    noises_logged.append(n.clone())
    return n
torch.randn_like = _logging_randn_like

utils.set_seed(42)
x = torch.randn(*shape, device=device)
x_T = x.clone()
x = apply_conditioning(x, cond_t, diffusion.action_dim)
with torch.no_grad():
    for i in reversed(range(T)):
        t = torch.full((B,), i, device=device, dtype=torch.long)
        x, y = sampling.n_step_guided_p_sample(diffusion, x, cond_t, t, guide, **sk)
        x = apply_conditioning(x, cond_t, diffusion.action_dim)
torch.randn_like = _orig_randn_like
x_orig, y_orig = x, y

noise_pack = {'x_T': x_T,
              'noises': [noises_logged[T - 1 - i] for i in range(T)]}
result = cached_sample_loop(adapter, B, cond_t, noise_pack=noise_pack)
err_x = (result.trajectories - x_orig).abs().max().item()
err_y = (result.aux - y_orig).abs().max().item()
print(f'\n[test 2] exact parity with original sampler (injected noise) | '
      f'traj err {err_x:.2e} | value err {err_y:.2e}')
assert err_x < 1e-5 and err_y < 1e-4, 'full mode must match original sampler'

## ---- 3. ghost recording ----
records = []
utils.set_seed(7)
policy(conditions, batch_size=B, record=records)
ts = sorted(set(r['t'] for r in records))
print(f'\n[test 3] ghost records at timesteps {ts[0]}..{ts[-1]} ({len(records)} steps)')
for r in records[:3] + records[-3:]:
    print(f'  t={r["t"]:2d} | s: med {np.median(r["score"]):.4f} '
          f'| delta: med {np.median(r["delta"]):.4f} max {r["delta"].max():.4f}')
assert ts == list(range(0, T - 1)), 'ghost records should cover t in [0, T-2]'

## ---- 4. muninn mode with synthetic calibrator ----
tables = {i: (np.array([0.0, 10.0]), np.array([0.01, 0.01]), 0.0)
          for i in range(2, T - 2)}
calib = Calibrator(tables, {})
policy_m = MuninnGuidedPolicy(
    guide=guide, diffusion_model=diffusion, normalizer=dataset.normalizer,
    preprocess_fns=args.preprocess_fns, calibrator=calib, eta=1e9,
    prefix_forbid=2, suffix_forbid=2,
    scale=args.scale, t_stopgrad=args.t_stopgrad,
    n_guide_steps=args.n_guide_steps, scale_grad_by_std=args.scale_grad_by_std)

utils.set_seed(42)
a_m, _ = policy_m(conditions, batch_size=B, paired_full=True)
info = policy_m.last_info
print(f'\n[test 4] muninn (eta=inf): evals/traj {info.n_evals.mean():.2f}/{T} | '
      f'recompute per step {info.recompute_per_step.tolist()}')
assert info.n_evals.mean() == 4.0, 'with infinite budget only forbidden steps recompute'
assert all(info.recompute_per_step[i] == B for i in [0, 1, T - 2, T - 1])
assert all(info.recompute_per_step[i] == 0 for i in range(2, T - 2))
print(f'  paired deviation: mean {policy_m.last_deviation.mean():.4f} '
      f'max {policy_m.last_deviation.max():.4f}')

## tight budget -> everything recomputes -> zero deviation
policy_m.eta = 0.0
utils.set_seed(42)
policy_m(conditions, batch_size=B, paired_full=True)
info0 = policy_m.last_info
print(f'  muninn (eta=0): evals/traj {info0.n_evals.mean():.2f}/{T} | '
      f'paired deviation max {policy_m.last_deviation.max():.2e}')
assert info0.n_evals.mean() == T
assert policy_m.last_deviation.max() < 1e-5

print('\nALL TESTS PASSED')
