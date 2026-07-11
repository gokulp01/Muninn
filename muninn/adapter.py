'''
The adapter interface: everything Muninn needs from a diffusion planner.

Muninn is model-agnostic. To wrap a new trajectory diffusion model, implement
`DiffusionAdapter` for it (see integrations/diffuser for a complete example).
The adapter exposes:

  - the DDPM schedule (`alphas_cumprod`) from which Muninn derives the analytic
    sampler sensitivity coefficients,
  - a cheap probe of the denoiser's input-processing stem,
  - the expensive per-step computation (denoiser + any guidance),
  - the (affine) posterior update that maps a model output back to a mean,
  - an optional conditioning projection.
'''

from abc import ABC, abstractmethod

import numpy as np
import torch


class DiffusionAdapter(ABC):
    '''Minimal interface between Muninn and a trajectory diffusion sampler.

    Shapes: trajectories `x` are [batch x ...]; timesteps `t` are [batch] long
    tensors; `ctx` is an arbitrary per-call context (conditioning, goals, ...).
    '''

    #: number of reverse-diffusion steps T
    n_timesteps: int
    #: torch device the model lives on
    device: torch.device
    #: metric constant Gamma such that d(tau, tau') = Gamma * ||tau - tau'||_F
    gamma: float

    @abstractmethod
    def sample_shape(self, batch_size):
        '''Shape of one batch of trajectories, e.g. (B, horizon, transition_dim).'''

    @abstractmethod
    def alphas_cumprod(self):
        '''The DDPM schedule cumulative alphas, numpy [T].'''

    @abstractmethod
    def probe(self, x, t):
        '''Cheap stem probe F_t = Psi(x, t): [B x d_F]. Should cost a few
        percent of a full denoiser forward.'''

    @abstractmethod
    def compute(self, x, t, ctx):
        '''The expensive part of one diffusion step (guidance + denoiser) on a
        (sub)batch. Returns (x, model_out, aux): x possibly modified by
        guidance, the denoiser output, and an optional per-element auxiliary
        tensor [B] (e.g. value estimates; may be None).'''

    @abstractmethod
    def posterior(self, x, model_out, t):
        '''Posterior update inputs -> (mean, log_var) of p(x_{t-1} | x_t).'''

    def condition(self, x, ctx):
        '''Projection applied after every update (e.g. inpainting the observed
        state). Identity by default. May modify x in place and return it.'''
        return x

    def subset(self, ctx, idx):
        '''Restrict the context to batch indices idx. Default: shared context.'''
        return ctx
