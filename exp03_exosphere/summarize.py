import json, numpy as np, sys
from scipy.stats import beta

def cp(k, n):  # Clopper-Pearson 95%
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi

rows = []
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
for f, name in [('r_flood.json', 'Floods (SYN/ICMP/UDP)'), ('r_amp.json', 'Floods + amplification'),
                ('r_flood_reseg.json', 'Floods, offload undone'), ('r_amp_reseg.json', 'Floods + amp, offload undone')]:
    R = json.load(open(f))
    print(f'\n== {name}  ({len(R)} runs = 3 folds x 3 seeds)')
    print('  in-distribution val: TPR %.3f-%.3f, FPR %.4f-%.4f' % (
        min(r['val']['TPR'] for r in R), max(r['val']['TPR'] for r in R),
        min(r['val']['FPR'] for r in R), max(r['val']['FPR'] for r in R)))
    for cfg in ['Held-out classical', 'Falcon-512', 'Dilithium2', 'SPHINCS+']:
        pk = np.array([r['test'][cfg]['pkt_flag'] for r in R])
        rp = np.array([r['test'][cfg]['replay_flag'] for r in R])
        med = np.array([r['test'][cfg]['median_logit'] for r in R])
        a = [r['test'][cfg].get('auc_vs_heldout') for r in R]
        npk = R[0]['test'][cfg]['n_pkts']
        astr = '   n/a' if a[0] is None else f'{np.mean(a):.2f} ({min(a):.2f}-{max(a):.2f})'
        print(f'  {cfg:20s} pkts flagged median {np.median(pk)*100:5.1f}% mean {pk.mean()*100:5.1f}% (range {pk.min()*100:4.1f}-{pk.max()*100:4.1f}); '
              f'replays w/ alert median {np.median(rp)*100:5.1f}% mean {rp.mean()*100:5.1f}% (range {rp.min()*100:4.1f}-{rp.max()*100:4.1f}); '
              f'median logit {med.mean():6.2f}; AUC {astr}; pkts/run {npk}')
        rows.append(dict(setup=name, cfg=cfg, pkt=pk.mean(), pkt_lo=pk.min(), pkt_hi=pk.max(),
                         rep=rp.mean(), rep_lo=rp.min(), rep_hi=rp.max(),
                         auc=None if a[0] is None else float(np.mean(a)),
                         auc_lo=None if a[0] is None else min(a), auc_hi=None if a[0] is None else max(a)))
json.dump(rows, open('summary.json', 'w'), indent=1)
