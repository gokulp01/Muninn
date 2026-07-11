'''Shared experiment loading for the benchmark scripts (mirrors scripts/plan_guided.py).'''

import os

import diffuser.utils as utils

from .adapter import MuninnGuidedPolicy


def load_experiment(args, calibrator=None, eta=None,
                    prefix_forbid=2, suffix_forbid=2):
    diffusion_experiment = utils.load_diffusion(
        args.loadbase, args.dataset, args.diffusion_loadpath,
        epoch=args.diffusion_epoch, device=args.device, seed=args.seed,
    )
    value_experiment = utils.load_diffusion(
        args.loadbase, args.dataset, args.value_loadpath,
        epoch=args.value_epoch, device=args.device, seed=args.seed,
    )
    utils.check_compatibility(diffusion_experiment, value_experiment)

    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset

    guide_config = utils.Config(args.guide, model=value_experiment.ema, verbose=False)
    guide = guide_config()

    policy = MuninnGuidedPolicy(
        guide=guide,
        diffusion_model=diffusion,
        normalizer=dataset.normalizer,
        preprocess_fns=args.preprocess_fns,
        calibrator=calibrator,
        eta=eta,
        prefix_forbid=prefix_forbid,
        suffix_forbid=suffix_forbid,
        scale=args.scale,
        t_stopgrad=args.t_stopgrad,
        n_guide_steps=args.n_guide_steps,
        scale_grad_by_std=args.scale_grad_by_std,
    )
    return policy, dataset, diffusion


def muninn_dir(args):
    path = os.path.join(args.logbase, args.dataset, 'muninn')
    os.makedirs(path, exist_ok=True)
    return path


def calibrator_path(args):
    return os.path.join(muninn_dir(args), f'calibrator_a{args.alpha}.npz')
