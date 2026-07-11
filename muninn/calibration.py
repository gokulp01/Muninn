'''
Split-conformal calibration of Muninn's per-step reuse error.

For each cacheable timestep i we collect score--error pairs (s_i, delta_i)
from full-compute chains with ghost-reuse bookkeeping, fit an isotonic
regressor m_i(s) on a training split, and compute the split-conformal
residual quantile q_i at level 1 - alpha_step on a held-out split, with
alpha_step = alpha / |T_cache|. The deployed upper bound is

    U_i(s) = max(m_i(s) + q_i, 0),

which satisfies P(delta_i <= U_i(s_i)) >= 1 - alpha_step under
exchangeability, and hence the trajectory-level risk bound
P(d(tau_full, tau_muninn) > eta_traj) <= alpha via the union bound.
'''

import json
import numpy as np
from sklearn.isotonic import IsotonicRegression


class Calibrator:

    def __init__(self, tables=None, meta=None):
        ## tables: {timestep i: (xs, ys, q)} where (xs, ys) are the isotonic
        ## regression breakpoints and q the conformal residual quantile
        self.tables = tables or {}
        self.meta = meta or {}

    def U(self, i, s):
        '''Upper bound U_i(s) for score array s (numpy) at code timestep i.'''
        xs, ys, q = self.tables[i]
        m = np.interp(s, xs, ys)
        return np.maximum(m + q, 0.0)

    @classmethod
    def fit(cls, records, alpha, t_cache, seed=0, meta=None):
        '''
        records : list of dicts {t, score [B], delta [B]} from ghost bookkeeping
        alpha   : global risk level; per-step level is alpha / len(t_cache)
        t_cache : iterable of code timesteps where reuse will be permitted
        '''
        t_cache = sorted(set(int(t) for t in t_cache))
        alpha_step = alpha / len(t_cache)
        rng = np.random.default_rng(seed)

        by_t = {i: ([], []) for i in t_cache}
        for rec in records:
            i = int(rec['t'])
            if i in by_t:
                by_t[i][0].append(np.asarray(rec['score'], dtype=np.float64))
                by_t[i][1].append(np.asarray(rec['delta'], dtype=np.float64))

        tables = {}
        stats = {}
        for i in t_cache:
            s = np.concatenate(by_t[i][0])
            d = np.concatenate(by_t[i][1])
            n = len(s)
            assert n >= 4 * int(1 / alpha_step), (
                f'timestep {i}: {n} calibration pairs is too few for '
                f'alpha_step={alpha_step:.2e}; collect more episodes')

            perm = rng.permutation(n)
            half = n // 2
            tr, cal = perm[:half], perm[half:]

            iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
            iso.fit(s[tr], d[tr])
            xs = np.asarray(iso.X_thresholds_, dtype=np.float64)
            ys = np.asarray(iso.y_thresholds_, dtype=np.float64)

            resid = d[cal] - np.interp(s[cal], xs, ys)
            n_cal = len(resid)
            ## finite-sample split-conformal quantile: ceil((n+1)(1-a))/n
            k = int(np.ceil((n_cal + 1) * (1 - alpha_step)))
            if k > n_cal:
                q = float(resid.max())
            else:
                q = float(np.sort(resid)[k - 1])

            tables[i] = (xs, ys, q)
            stats[i] = {
                'n': int(n), 'q': q,
                's_med': float(np.median(s)), 'd_med': float(np.median(d)),
                'd_p99': float(np.quantile(d, 0.99)),
            }

        meta = dict(meta or {})
        meta.update({'alpha': alpha, 'alpha_step': alpha_step,
                     't_cache': t_cache, 'stats': stats})
        return cls(tables, meta)

    def save(self, path):
        arrays = {}
        for i, (xs, ys, q) in self.tables.items():
            arrays[f'xs_{i}'] = xs
            arrays[f'ys_{i}'] = ys
            arrays[f'q_{i}'] = np.array(q)
        arrays['t_cache'] = np.array(sorted(self.tables.keys()))
        arrays['meta_json'] = np.array(json.dumps(self.meta))
        np.savez(path, **arrays)
        print(f'[ muninn/calibration ] Saved calibrator to {path}')

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        t_cache = data['t_cache'].tolist()
        tables = {
            int(i): (data[f'xs_{i}'], data[f'ys_{i}'], float(data[f'q_{i}']))
            for i in t_cache
        }
        meta = json.loads(str(data['meta_json']))
        return cls(tables, meta)
