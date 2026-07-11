'''
Inspect a saved Muninn calibrator and suggest a grid of eta_traj values.

The budget needed to reuse *every* cacheable step at typical scores is
    B_full = sum_{t in T_cache} Gamma * A_t * U_t(s_med_t),
so fractions of B_full give principled operating points on the
speed--fidelity knob.
'''

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))                                      # integration root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(_here))))   # repo root (muninn)

import numpy as np

from muninn import Calibrator, ddpm_sensitivity

import diffuser.utils as utils
from muninn_diffuser import load_experiment, calibrator_path


class Parser(utils.Parser):
    dataset: str = 'halfcheetah-medium-v2'
    config: str = 'config.locomotion'
    alpha: float = 0.05


args = Parser().parse_args('plan')
calib = Calibrator.load(calibrator_path(args))

policy, dataset, diffusion = load_experiment(args)
A = ddpm_sensitivity(policy.adapter.alphas_cumprod())['A']
gamma = policy.adapter.gamma

total = 0.0
print(f'{args.dataset} | alpha={calib.meta["alpha"]} '
      f'(alpha_step={calib.meta["alpha_step"]:.2e})')
print(' t | A_t    | U_t(s_med) | c_hat_t')
for i in calib.meta['t_cache']:
    st = calib.meta['stats'][str(i)]
    u = calib.U(i, np.array([st['s_med']]))[0]
    c = gamma * A[i] * u
    total += c
    print(f'{i:3d} | {A[i]:6.3f} | {u:10.4f} | {c:7.4f}')

print(f'\nB_full (reuse all cacheable steps at median scores) = {total:.3f}')
print('suggested eta grid:', [round(total * f, 2) for f in (0.125, 0.25, 0.5, 1.0, 2.0)])
