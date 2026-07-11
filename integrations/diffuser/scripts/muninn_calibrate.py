'''
Muninn stage 1: collect (score, potential-reuse-error) pairs from full-compute
guided planning episodes (ghost-reuse bookkeeping), then fit the per-timestep
split-conformal error bounds U_t and save the calibrator.

Usage:
  python scripts/muninn_calibrate.py --dataset halfcheetah-medium-v2 \
      --logbase logs/pretrained --vis_freq -1
'''

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))                                      # integration root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(_here))))   # repo root (muninn)

import numpy as np
import torch

from muninn import Calibrator

import diffuser.utils as utils
from muninn_diffuser import load_experiment, calibrator_path


class Parser(utils.Parser):
    dataset: str = 'halfcheetah-medium-v2'
    config: str = 'config.locomotion'
    ## muninn calibration
    n_calib_episodes: int = 3
    calib_subsample: int = 3
    alpha: float = 0.05
    prefix_forbid: int = 2
    suffix_forbid: int = 2
    calib_seed_base: int = 1000


args = Parser().parse_args('plan')

policy, dataset, diffusion = load_experiment(args)
env = dataset.env
T = diffusion.n_timesteps

records = []
for ep in range(args.n_calib_episodes):
    seed = args.calib_seed_base + ep
    utils.set_seed(seed)
    env.seed(seed)
    observation = env.reset()

    total_reward = 0
    for step in range(args.max_episode_length):
        record = records if step % args.calib_subsample == 0 else None
        action, samples = policy(
            {0: observation}, batch_size=args.batch_size, record=record)
        observation, reward, terminal, _ = env.step(action)
        total_reward += reward
        if step % 100 == 0:
            print(f'[ calib ep {ep} ] step {step} | R {total_reward:.1f} | '
                  f'records {len(records)}', flush=True)
        if terminal:
            break
    score = env.get_normalized_score(total_reward)
    print(f'[ calib ep {ep} ] done | R {total_reward:.1f} | score {score:.3f} | '
          f'records {len(records)}', flush=True)

t_cache = list(range(args.suffix_forbid, T - args.prefix_forbid))
calibrator = Calibrator.fit(
    records, alpha=args.alpha, t_cache=t_cache, seed=0,
    meta={'dataset': args.dataset, 'horizon': diffusion.horizon, 'T': T,
          'prefix_forbid': args.prefix_forbid, 'suffix_forbid': args.suffix_forbid,
          'n_calib_episodes': args.n_calib_episodes,
          'calib_subsample': args.calib_subsample,
          'calib_seed_base': args.calib_seed_base},
)
calibrator.save(calibrator_path(args))

for i in t_cache:
    st = calibrator.meta['stats'][i]
    print(f'  t={i:2d} | n={st["n"]:6d} | q={st["q"]:.4f} | '
          f's_med={st["s_med"]:.4f} | d_med={st["d_med"]:.4f} | d_p99={st["d_p99"]:.4f}')
