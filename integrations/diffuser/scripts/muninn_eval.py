'''
Muninn stage 2: evaluate Full-compute vs Muninn-cached planning.

Reports, per episode and aggregated: D4RL normalized score, wall-clock latency
per planning call, denoiser evaluations per diffusion step, and (for muninn
mode, on subsampled calls) the realized paired deviation d(tau_full, tau_muninn)
with the empirical violation rate p_viol = P(d > eta).

Usage:
  python scripts/muninn_eval.py --dataset halfcheetah-medium-v2 \
      --logbase logs/pretrained --mode muninn --eta 0.1
'''

import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))                                      # integration root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(_here))))   # repo root (muninn)

import numpy as np
import torch

from muninn import Calibrator

import diffuser.utils as utils
from muninn_diffuser import load_experiment, calibrator_path, muninn_dir


class Parser(utils.Parser):
    dataset: str = 'halfcheetah-medium-v2'
    config: str = 'config.locomotion'
    ## muninn evaluation
    mode: str = 'full'              # 'full' | 'muninn'
    eta: float = 0.1
    alpha: float = 0.05
    prefix_forbid: int = 2
    suffix_forbid: int = 2
    n_eval_episodes: int = 10
    eval_seed_base: int = 0
    paired_every: int = 10          # measure paired deviation every k-th call (muninn)
    tag: str = ''


args = Parser().parse_args('plan')
assert args.mode in ('full', 'muninn')

calibrator = None
eta = None
if args.mode == 'muninn':
    calibrator = Calibrator.load(calibrator_path(args))
    eta = args.eta

policy, dataset, diffusion = load_experiment(
    args, calibrator=calibrator, eta=eta,
    prefix_forbid=args.prefix_forbid, suffix_forbid=args.suffix_forbid,
)
env = dataset.env
T = diffusion.n_timesteps

episodes = []
for ep in range(args.n_eval_episodes):
    seed = args.eval_seed_base + ep
    utils.set_seed(seed)
    env.seed(seed)
    observation = env.reset()

    total_reward = 0
    latencies, evals_per_step, deviations = [], [], []
    steps = 0
    for step in range(args.max_episode_length):
        paired = (args.mode == 'muninn') and (step % args.paired_every == 0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        action, samples = policy(
            {0: observation}, batch_size=args.batch_size, paired_full=paired)
        torch.cuda.synchronize()
        if not paired:
            latencies.append(time.perf_counter() - t0)

        evals_per_step.append(float(policy.last_info.n_evals.mean()) / T)
        if paired and policy.last_deviation is not None:
            deviations.append(policy.last_deviation)

        observation, reward, terminal, _ = env.step(action)
        total_reward += reward
        steps = step + 1
        if step % 100 == 0:
            print(f'[ {args.mode} ep {ep} ] step {step} | R {total_reward:.1f} | '
                  f'lat {1e3 * np.mean(latencies):.1f} ms | '
                  f'evals/t {np.mean(evals_per_step) * T:.1f}/{T}', flush=True)
        if terminal:
            break

    score = env.get_normalized_score(total_reward)
    dev = np.concatenate(deviations) if deviations else np.array([])
    episode = {
        'seed': seed,
        'steps': steps,
        'total_reward': float(total_reward),
        'score': float(score),
        'latency_ms_mean': float(1e3 * np.mean(latencies)),
        'evals_per_step_mean': float(np.mean(evals_per_step) * T),
        'deviation_mean': float(dev.mean()) if len(dev) else None,
        'deviation_p95': float(np.quantile(dev, 0.95)) if len(dev) else None,
        'p_viol': float((dev > args.eta).mean()) if len(dev) else None,
        'n_paired': int(len(dev)),
    }
    episodes.append(episode)
    print(f'[ {args.mode} ep {ep} ] DONE | score {score:.3f} | '
          f'lat {episode["latency_ms_mean"]:.1f} ms | '
          f'evals/t {episode["evals_per_step_mean"]:.2f} | '
          f'E[d] {episode["deviation_mean"]} | p_viol {episode["p_viol"]}', flush=True)

scores = np.array([e['score'] for e in episodes])
lats = np.array([e['latency_ms_mean'] for e in episodes])
evals = np.array([e['evals_per_step_mean'] for e in episodes])
all_dev = np.array([d for e in episodes if e['deviation_mean'] is not None
                    for d in [e['deviation_mean']]])
all_pviol = np.array([e['p_viol'] for e in episodes if e['p_viol'] is not None])

summary = {
    'dataset': args.dataset,
    'mode': args.mode,
    'eta': args.eta if args.mode == 'muninn' else None,
    'alpha': args.alpha if args.mode == 'muninn' else None,
    'n_episodes': len(episodes),
    'score_mean': float(100 * scores.mean()),
    'score_err': float(100 * scores.std() / np.sqrt(len(scores))),
    'latency_ms': float(lats.mean()),
    'evals_per_step': float(evals.mean()),
    'deviation_mean': float(all_dev.mean()) if len(all_dev) else None,
    'p_viol': float(all_pviol.mean()) if len(all_pviol) else None,
    'episodes': episodes,
}

tag = f'_{args.tag}' if args.tag else ''
name = (f'eval_{args.mode}{tag}.json' if args.mode == 'full'
        else f'eval_{args.mode}_eta{args.eta}{tag}.json')
outpath = os.path.join(muninn_dir(args), name)
with open(outpath, 'w') as f:
    json.dump(summary, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != 'episodes'}, indent=2))
print(f'[ muninn/eval ] saved {outpath}')
