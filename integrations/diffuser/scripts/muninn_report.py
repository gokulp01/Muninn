'''
Aggregate muninn eval JSONs into a results table.

Usage: python scripts/muninn_report.py logs/pretrained/*/muninn/eval_*.json
'''

import json
import sys

rows = []
for path in sys.argv[1:]:
    with open(path) as f:
        r = json.load(f)
    rows.append({
        'dataset': r['dataset'],
        'mode': r['mode'] + (f" (eta={r['eta']})" if r['eta'] is not None else ''),
        'score': f"{r['score_mean']:.1f} ± {r['score_err']:.1f}",
        'lat_ms': f"{r['latency_ms']:.1f}",
        'evals/t': f"{r['evals_per_step']:.1f}",
        'E[d]': f"{r['deviation_mean']:.3f}" if r['deviation_mean'] is not None else '--',
        'p_viol': f"{r['p_viol']:.3f}" if r['p_viol'] is not None else '--',
        'n_ep': r['n_episodes'],
    })

rows.sort(key=lambda x: (x['dataset'], x['mode']))
cols = ['dataset', 'mode', 'score', 'lat_ms', 'evals/t', 'E[d]', 'p_viol', 'n_ep']
widths = {c: max(len(c), max((len(str(r[c])) for r in rows), default=0)) for c in cols}
print(' | '.join(c.ljust(widths[c]) for c in cols))
print('-+-'.join('-' * widths[c] for c in cols))
for r in rows:
    print(' | '.join(str(r[c]).ljust(widths[c]) for c in cols))
