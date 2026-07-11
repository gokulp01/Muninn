'''
The Muninn cached reverse-diffusion loop (Algorithm 1), model-agnostic.

At every step it computes a cheap probe of the denoiser stem and scores how
much the internal representation moved since the previous step. A calibrated,
distribution-free upper bound U_t(s_t) converts the score into a certified
per-step trajectory cost c_hat_t = Gamma * A_t * U_t(s_t); reuse of the most
recent computed denoiser output is allowed while the running deviation budget
B_rem (initialized to eta_traj) covers it. Recompute steps refresh the cache.

Full-compute mode (calibrator=None or eta=None) recomputes every step and can
record ghost-reuse (score, delta) pairs for calibration; it reproduces the
wrapped sampler exactly.
'''

from collections import namedtuple

import numpy as np
import torch

from .coefficients import ddpm_sensitivity


DEFAULT_OMEGA = 1e-6

CacheInfo = namedtuple('CacheInfo', 'n_evals recompute_per_step budget_spent')
SampleResult = namedtuple('SampleResult', 'trajectories aux')


def probe_score(F, F_prev, omega=DEFAULT_OMEGA):
    '''s_t = ||F_t - F_{t+1}||_1 / (||F_{t+1}||_1 + omega), per batch element.'''
    num = (F - F_prev).abs().sum(dim=-1)
    den = F_prev.abs().sum(dim=-1) + omega
    return num / den


def make_noise_pack(shape, n_timesteps, device, generator=None):
    '''Pre-draws x_T and the per-step sampler noises so that a full-compute and
    a cached chain can be run as a paired process (identical xi sequence).
    Noises are drawn in reverse-step order (i = T-1 first).'''
    x_T = torch.randn(*shape, device=device, generator=generator)
    noises = [None] * n_timesteps
    for i in reversed(range(n_timesteps)):
        noises[i] = torch.randn(*shape, device=device, generator=generator)
    return {'x_T': x_T, 'noises': noises}


def _zeroed_at_condition(adapter, mean_a, mean_b, ctx):
    '''||P(mean_a) - P(mean_b)||_F per element, where P is the adapter's
    conditioning projection (identical values in both chains).'''
    diff = adapter.condition(mean_a.clone(), ctx) - adapter.condition(mean_b.clone(), ctx)
    return diff.reshape(len(diff), -1).norm(dim=-1)


@torch.no_grad()
def cached_sample_loop(
    adapter, batch_size, ctx,
    calibrator=None, eta=None,
    prefix_forbid=2, suffix_forbid=2,
    omega=DEFAULT_OMEGA,
    noise_pack=None,
    record=None,
    return_info=False,
):
    '''
    Run the reverse diffusion process with Muninn caching.

    adapter    : DiffusionAdapter for the wrapped model
    ctx        : per-call context passed through to the adapter
    calibrator : muninn.Calibrator (with eta, enables caching); None = full compute
    eta        : trajectory deviation budget eta_traj
    record     : optional list; in full-compute mode, ghost-reuse bookkeeping
                 appends dicts (t, score, delta) used to build calibration sets
    noise_pack : optional pre-drawn noise (paired chains); fresh noise if None

    Returns SampleResult (trajectories in original batch order, aux from the
    adapter's last full-batch compute), plus CacheInfo if return_info.
    '''
    device = adapter.device
    B = batch_size
    T = adapter.n_timesteps
    shape = adapter.sample_shape(B)

    muninn_mode = (calibrator is not None) and (eta is not None)
    recording = record is not None
    need_probe = muninn_mode or recording

    A = ddpm_sensitivity(adapter.alphas_cumprod())['A']

    if noise_pack is None:
        noise_pack = make_noise_pack(shape, T, device)
    x = noise_pack['x_T'].clone()
    x = adapter.condition(x, ctx)

    B_rem = torch.full((B,), float(eta) if muninn_mode else 0.0, device=device)
    cached_m = None                       # most recent computed model output, per element
    F_prev = None
    aux_last = None
    n_evals = torch.zeros(B, device=device)
    recompute_per_step = np.zeros(T, dtype=int)

    for i in reversed(range(T)):
        t = torch.full((B,), i, device=device, dtype=torch.long)

        s = None
        if need_probe:
            F = adapter.probe(x, t)
            if F_prev is not None:
                s = probe_score(F, F_prev, omega)
            F_prev = F

        ## ---- decide recompute vs reuse ----
        forbidden = (i >= T - prefix_forbid) or (i < suffix_forbid)
        if muninn_mode and not forbidden and cached_m is not None and s is not None:
            c_hat = adapter.gamma * A[i] * calibrator.U(i, s.cpu().numpy())
            c_hat = torch.as_tensor(c_hat, dtype=torch.float32, device=device)
            recompute = c_hat > B_rem
            B_rem[~recompute] -= c_hat[~recompute]
        else:
            recompute = torch.ones(B, dtype=torch.bool, device=device)

        ## ---- ghost-reuse mean, from the pre-guidance state and the old cache ----
        ghost = recording and (s is not None) and (cached_m is not None)
        if ghost:
            mean_reuse, _ = adapter.posterior(x, cached_m, t)

        ## ---- expensive computation on the recompute subset ----
        if recompute.any():
            idx = recompute.nonzero(as_tuple=True)[0]
            x_sub, m_sub, aux_sub = adapter.compute(
                x[idx], t[idx], adapter.subset(ctx, idx))
            if cached_m is None:
                cached_m = torch.zeros_like(x)
            x[idx] = x_sub
            cached_m[idx] = m_sub
            if aux_sub is not None:
                if aux_last is None:
                    aux_last = torch.zeros(B, device=device)
                aux_last[idx] = aux_sub
            n_evals[idx] += 1
        recompute_per_step[i] = int(recompute.sum().item())

        ## ---- posterior update with the outputs actually used ----
        mean, log_var = adapter.posterior(x, cached_m, t)

        if ghost:
            record.append({
                't': i,
                'score': s.cpu().numpy().copy(),
                'delta': _zeroed_at_condition(adapter, mean, mean_reuse, ctx).cpu().numpy(),
            })

        if i == 0:
            x = mean
        else:
            x = mean + torch.exp(0.5 * log_var) * noise_pack['noises'][i]
        x = adapter.condition(x, ctx)

    result = SampleResult(x, aux_last)
    if return_info:
        info = CacheInfo(
            n_evals=n_evals.cpu().numpy(),
            recompute_per_step=recompute_per_step,
            budget_spent=(float(eta) - B_rem).cpu().numpy() if muninn_mode else None,
        )
        return result, info
    return result
