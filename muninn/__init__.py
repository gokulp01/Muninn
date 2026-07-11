'''
Muninn: a training-free caching wrapper for trajectory diffusion planners.

Muninn accelerates any DDPM-style trajectory diffusion sampler by reusing
cached denoiser outputs at steps where a calibrated, distribution-free error
bound certifies that the final trajectory stays within a user-chosen deviation
budget eta_traj of the full-compute result, with risk at most alpha.

Core pieces:
  - DiffusionAdapter : the interface a backend implements (adapter.py)
  - cached_sample_loop : the budgeted caching loop, Algorithm 1 (sampler.py)
  - Calibrator : split-conformal per-step error bounds (calibration.py)
  - ddpm_sensitivity : analytic sampler sensitivity coefficients (coefficients.py)

See integrations/diffuser for a complete backend (Janner et al.'s Diffuser).
'''

from .adapter import DiffusionAdapter
from .calibration import Calibrator
from .coefficients import ddpm_sensitivity
from .sampler import (
    cached_sample_loop,
    make_noise_pack,
    probe_score,
    CacheInfo,
    SampleResult,
    DEFAULT_OMEGA,
)

__version__ = '0.1.0'
