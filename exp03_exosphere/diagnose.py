"""Which packets does Exosphere flag? One model (floods only, fold 0, seed 777)."""
import numpy as np, sys
sys.argv = ['x']
import run_exosphere as R

rng = np.random.default_rng(777 * 100 + 0)
caps = {n: R.load_capture(n) for n in R.CLASSICAL + sum(R.PQ.values(), [])}
train = [caps['capture1-rsa1'], caps['capture1-ecdsa']]
net, val = R.train_model(R.featurize(R.build_train(train, ['syn', 'icmp', 'udp'], rng)), 777)
print('val', val)
for name in ['capture1-rsa', 'capture1-falcon', 'capture1-dili', 'capture1-sphincs']:
    cap = caps[name]
    trace, rid, _ = R.replay(cap, 300, np.random.default_rng(1))
    segs = R.featurize(trace)
    X, _, M = R.to_tensor(segs)
    s = R.score(net, X)[M]
    n = len(s)
    ln = np.array([x[1] for x in trace])[:n]
    t = np.array([x[0] for x in trace])[:n]
    iat = np.r_[1.0, np.diff(t)] * 1e6
    fl = s > 0
    big = ln >= 1400
    fast = iat < 100
    pos = np.tile(np.arange(len(cap)), 300)[:n]
    print(f'\n{name}: {fl.mean()*100:.1f}% flagged; of flagged: {big[fl].mean()*100:.0f}% are >=1400 B, '
          f'{fast[fl].mean()*100:.0f}% arrive <100us after previous')
    for cond, lab in [(big & fast, '>=1400B and <100us'), (big & ~fast, '>=1400B, slower'),
                      (~big & fast, '<1400B, <100us'), (~big & ~fast, '<1400B, slower')]:
        if cond.sum():
            print(f'   {lab:22s} n/replay={cond.sum()/300:5.1f}  flagged {fl[cond].mean()*100:5.1f}%')
    # which packet positions get flagged most
    rate = np.array([fl[pos == k].mean() for k in range(len(cap))])
    top = np.argsort(-rate)[:8]
    print('   most-flagged positions (pos:len:rate):', ' '.join(f'{k}:{cap[k][1]}:{rate[k]:.2f}' for k in top if rate[k] > 0))
