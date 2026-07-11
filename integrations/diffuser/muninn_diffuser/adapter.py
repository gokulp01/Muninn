'''
Muninn adapter for Janner et al.'s Diffuser (value-guided GaussianDiffusion).

Maps Diffuser's guided sampler onto the muninn.DiffusionAdapter interface:
  - probe   : time embedding + first down-block of the TemporalUnet, mean-pooled
  - compute : n value-guide ascent steps + one denoiser evaluation (exactly
              sampling.functions.n_step_guided_p_sample's expensive part)
  - posterior: predict_start_from_noise + q_posterior (affine DDPM update)
  - condition: apply_conditioning (inpaint the observed state)
'''

import einops
import numpy as np
import torch

from muninn import DiffusionAdapter, cached_sample_loop, make_noise_pack

from diffuser.models.helpers import apply_conditioning, extract
from diffuser.datasets.preprocessing import get_policy_preprocess_fn
from diffuser.sampling.policies import Trajectories
import diffuser.utils as utils


class DiffuserAdapter(DiffusionAdapter):

    def __init__(self, diffusion, guide, scale=0.1, t_stopgrad=2,
                 n_guide_steps=2, scale_grad_by_std=True):
        self.diffusion = diffusion
        self.guide = guide
        self.scale = scale
        self.t_stopgrad = t_stopgrad
        self.n_guide_steps = n_guide_steps
        self.scale_grad_by_std = scale_grad_by_std

        self.n_timesteps = diffusion.n_timesteps
        self.device = diffusion.betas.device
        ## deviation metric d = ||.||_F / sqrt(H)  =>  Gamma = 1/sqrt(H)
        self.gamma = 1.0 / np.sqrt(diffusion.horizon)

    def sample_shape(self, batch_size):
        return (batch_size, self.diffusion.horizon, self.diffusion.transition_dim)

    def alphas_cumprod(self):
        return self.diffusion.alphas_cumprod.detach().cpu().numpy()

    @torch.no_grad()
    def probe(self, x, t):
        unet = self.diffusion.model
        h = einops.rearrange(x, 'b h t -> b t h')
        temb = unet.time_mlp(t)
        resnet, resnet2, attn, _ = unet.downs[0]
        h = resnet(h, temb)
        h = resnet2(h, temb)
        h = attn(h)
        return h.mean(dim=-1)

    @torch.no_grad()
    def compute(self, x, t, ctx):
        diffusion = self.diffusion
        model_var = torch.exp(extract(
            diffusion.posterior_log_variance_clipped, t, x.shape))

        for _ in range(self.n_guide_steps):
            with torch.enable_grad():
                y, grad = self.guide.gradients(x, ctx, t)
            if self.scale_grad_by_std:
                grad = model_var * grad
            grad[t < self.t_stopgrad] = 0
            x = x + self.scale * grad
            x = apply_conditioning(x, ctx, diffusion.action_dim)

        model_out = diffusion.model(x, ctx, t)
        return x, model_out, y.detach()

    def posterior(self, x, model_out, t):
        diffusion = self.diffusion
        x_recon = diffusion.predict_start_from_noise(x, t=t, noise=model_out)
        if diffusion.clip_denoised:
            x_recon = x_recon.clamp(-1., 1.)
        mean, _, log_var = diffusion.q_posterior(x_start=x_recon, x_t=x, t=t)
        return mean, log_var

    def condition(self, x, ctx):
        return apply_conditioning(x, ctx, self.diffusion.action_dim)

    def subset(self, ctx, idx):
        return {k: v[idx] for k, v in ctx.items()}


class MuninnGuidedPolicy:
    '''
    Drop-in replacement for sampling.GuidedPolicy running the Muninn cached
    sampler (full-compute when calibrator/eta is None). Exposes `last_info`
    (denoiser evals, recompute pattern) and, when called with
    paired_full=True, `last_deviation`: the realized per-trajectory deviation
    d(tau_full, tau_muninn) under a shared noise sequence.
    '''

    def __init__(self, guide, diffusion_model, normalizer, preprocess_fns,
                 calibrator=None, eta=None, prefix_forbid=2, suffix_forbid=2,
                 **sample_kwargs):
        self.adapter = DiffuserAdapter(diffusion_model, guide, **sample_kwargs)
        self.diffusion_model = diffusion_model
        self.guide = guide
        self.normalizer = normalizer
        self.action_dim = diffusion_model.action_dim
        self.preprocess_fn = get_policy_preprocess_fn(preprocess_fns)
        self.calibrator = calibrator
        self.eta = eta
        self.prefix_forbid = prefix_forbid
        self.suffix_forbid = suffix_forbid
        self.last_info = None
        self.last_deviation = None

    @property
    def device(self):
        return next(self.diffusion_model.parameters()).device

    def _format_conditions(self, conditions, batch_size):
        conditions = utils.apply_dict(
            self.normalizer.normalize, conditions, 'observations')
        conditions = utils.to_torch(conditions, dtype=torch.float32, device=self.device)
        conditions = utils.apply_dict(
            einops.repeat, conditions, 'd -> repeat d', repeat=batch_size)
        return conditions

    def __call__(self, conditions, batch_size=1, verbose=False,
                 paired_full=False, record=None):
        conditions = {k: self.preprocess_fn(v) for k, v in conditions.items()}
        conditions = self._format_conditions(conditions, batch_size)

        adapter = self.adapter
        noise_pack = make_noise_pack(
            adapter.sample_shape(batch_size), adapter.n_timesteps, adapter.device)

        result, info = cached_sample_loop(
            adapter, batch_size, conditions,
            calibrator=self.calibrator, eta=self.eta,
            prefix_forbid=self.prefix_forbid, suffix_forbid=self.suffix_forbid,
            noise_pack=noise_pack, record=record, return_info=True,
        )
        self.last_info = info

        ## paired full-compute chain on the same noise, for deviation metrics
        ## (evaluation-only; excluded from latency measurements by the caller)
        self.last_deviation = None
        if paired_full:
            full_result = cached_sample_loop(
                adapter, batch_size, conditions, noise_pack=noise_pack)
            diff = (result.trajectories - full_result.trajectories).reshape(batch_size, -1)
            self.last_deviation = (adapter.gamma * diff.norm(dim=-1)).cpu().numpy()

        ## sort by (final-step) value, as in the original p_sample_loop
        inds = torch.argsort(result.aux, descending=True)
        trajectories = utils.to_np(result.trajectories[inds])
        values = result.aux[inds]

        actions = trajectories[:, :, :self.action_dim]
        actions = self.normalizer.unnormalize(actions, 'actions')
        action = actions[0, 0]

        normed_observations = trajectories[:, :, self.action_dim:]
        observations = self.normalizer.unnormalize(normed_observations, 'observations')

        return action, Trajectories(actions, observations, values)
