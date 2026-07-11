'''
Analytic per-step sensitivity coefficients of DDPM-style samplers.

For an affine reverse update, an error injected in the model output at step t
propagates to the final trajectory scaled by the product of the later steps'
sensitivities K_j. We use the epsilon-equivalent form K_j = 1/sqrt(alpha_j),
valid for both epsilon- and x0-parameterizations, so the pathwise
amplification of step t (code timesteps i in [0, T-1], reverse process runs
i = T-1..0) is

    A[i] = prod_{j<i} K[j] = sqrt(1 / alphas_cumprod[i-1]),   A[0] = 1.

Early steps therefore amplify more: reuse there is charged a higher price.
'''

import numpy as np


def ddpm_sensitivity(alphas_cumprod):
    '''alphas_cumprod: array [T] -> dict with per-step K and pathwise A.'''
    ac = np.asarray(alphas_cumprod, dtype=np.float64)

    alphas = np.empty_like(ac)
    alphas[0] = ac[0]
    alphas[1:] = ac[1:] / ac[:-1]
    K = 1.0 / np.sqrt(alphas)

    A = np.ones_like(ac)
    A[1:] = np.sqrt(1.0 / ac[:-1])

    return {'K': K, 'A': A}
