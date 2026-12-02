#!/usr/bin/env python3
"""Exosphere (Fu et al., CCS 2024) on cohort-B benign captures.

Uses the unmodified Exosphere model (model.py) and loss (loss.py) from
github.com/FIND-Lab/Exosphere, and re-implements its featurization from data.py
exactly (per packet: -IAT/100us and len/1500, interleaved; segments of 1000).

Exosphere is supervised, so it needs attack traffic. The authors' dataset host is
unreachable from this workspace, so floods are synthesized (see make_attack).

Design (mirrors the Kitsune pilot):
  folds  : leave one classical capture out (3 folds) x 3 seeds
  train  : the 2 remaining classical captures, replayed, + synthetic floods
  test   : held-out classical and each PQ capture, each replayed on its own timeline,
           all packets benign -> every alert is a false positive
  alert  : logit > waterline (0.0, as in the released configs)
"""
import sys, os, json, random, math, argparse
import numpy as np
import torch

EXO = os.environ.get('EXOSPHERE_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Exosphere'))
sys.path.insert(0, EXO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Exosphere          # noqa: E402  (unmodified)
from loss import calc_loss           # noqa: E402  (unmodified)
from pcaputil import pkts            # noqa: E402

T_MAX, ETH_MTU, SEG = 100, 1500, 1000   # from data.py / configs
PCAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'pcap')
CLASSICAL = ['capture1-rsa', 'capture1-rsa1', 'capture1-ecdsa']
PQ = {'Falcon-512': ['capture1-falcon', 'capture1-falcon1'],
      'Dilithium2': ['capture1-dili', 'capture1-dili1'],
      'SPHINCS+':   ['capture1-sphincs', 'capture1-sphincs1']}


RESEG = False


def load_capture(name):
    P = pkts(f'{PCAP}/{name}.pcap')
    t0 = P[0][0]
    out = []
    for p in P:
        ts, ln = p[0] - t0, p[1]
        if RESEG and ln > 1514:
            # undo segmentation offload: split into on-wire frames (1448 B payload + 66 B headers),
            # spaced by the 1 Gb/s serialization time of a 1514 B frame (~12 us)
            pay = ln - 66
            k = 0
            while pay > 0:
                seg = min(1448, pay); out.append((ts + k * 12e-6, seg + 66)); pay -= seg; k += 1
        else:
            out.append((ts, ln))
    return out                                      # (seconds, frame length)


def replay(cap, n_rep, rng, t_start=0.0):
    """Repeat one capture n_rep times; gap 0.5-5 s between replays (IAT is capped at 100us anyway)."""
    out, t, rid = [], t_start, []
    dur = cap[-1][0]
    for r in range(n_rep):
        for (ts, ln) in cap:
            out.append((t + ts, ln, 0)); rid.append(r)
        t += dur + rng.uniform(0.5, 5.0)
    return out, rid, t


def make_attack(kind, t0, n, rng):
    """Synthetic flood episode. Inter-arrival ~ Exp(mean 2-50 us)."""
    mean_iat = rng.uniform(2e-6, 50e-6)
    if kind == 'syn':
        size = lambda: 60
    elif kind == 'icmp':
        size = lambda: 98
    elif kind == 'udp':
        s = int(rng.uniform(64, 1400)); size = lambda: s
    elif kind == 'amp':                                    # reflection/amplification: large, near-MTU
        s = int(rng.uniform(1000, 1514)); size = lambda: s + int(rng.integers(-20, 21))
    t, out = t0, []
    for _ in range(n):
        t += rng.exponential(mean_iat)
        out.append((t, max(42, size()), 1))
    return out


def featurize(trace):
    """Exact re-implementation of Exosphere data.py (time_base=1e-6)."""
    trace = sorted(trace, key=lambda x: x[0])
    tim = [math.floor(a * 1e6) for a, _, _ in trace]
    ln = [min(b, ETH_MTU) / ETH_MTU for _, b, _ in trace]
    lab = [int(c) for _, _, c in trace]
    iat, start = [0], tim[0]
    for i in range(1, len(tim)):
        iat.append(min(max(tim[i] - start, 0), T_MAX)); start = max(start, tim[i])
    feat, flab, ispkt = [], [], []
    for i in range(len(iat)):
        feat += [-iat[i] / T_MAX, ln[i]]; flab += [0, lab[i]]; ispkt += [0, 1]
    segs = [(feat[i:i+SEG], flab[i:i+SEG], ispkt[i:i+SEG])
            for i in range(0, len(feat), SEG) if i + SEG < len(feat)]
    return segs


def to_tensor(segs):
    X = torch.FloatTensor([s[0] for s in segs]).unsqueeze(1)
    Y = torch.FloatTensor([s[1] for s in segs]).unsqueeze(1)
    M = np.array([s[2] for s in segs], dtype=bool)
    return X, Y, M


def build_train(train_caps, attack_kinds, rng, n_benign_reps=400):
    """Benign replays of the training captures with flood episodes overlaid on ~40% of the timeline."""
    trace, t = [], 0.0
    for r in range(n_benign_reps):
        cap = train_caps[r % len(train_caps)]
        part, _, t = replay(cap, 1, rng, t)
        trace += part
    t_end = t
    # overlay attack episodes
    n_atk = int(0.67 * len(trace))       # ~40% of all packets are attack
    while n_atk > 0:
        k = attack_kinds[rng.integers(len(attack_kinds))]
        n = int(min(n_atk, rng.integers(300, 3000)))
        trace += make_attack(k, rng.uniform(0, t_end), n, rng)
        n_atk -= n
    return trace


def train_model(segs, seed, epochs=15, batch=10, lr=1e-3):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    random.shuffle(segs)
    cut = int(0.8 * len(segs))
    tr, va = segs[:cut], segs[cut:]
    Xtr, Ytr, _ = to_tensor(tr)
    net = Exosphere(in_ch=1, out_ch=1)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for e in range(epochs):
        net.train()
        for i in range(0, Xtr.size(0), batch):
            if i + batch >= Xtr.size(0):
                continue
            opt.zero_grad()
            loss = calc_loss(net(Xtr[i:i+batch]), Ytr[i:i+batch])
            loss.backward(); opt.step()
    # in-distribution validation (packet positions only)
    Xva, Yva, Mva = to_tensor(va)
    s = score(net, Xva)
    y = Yva.squeeze(1).numpy()[Mva]; p = s[Mva]
    val = {'TPR': float((p[y == 1] > 0).mean()), 'FPR': float((p[y == 0] > 0).mean()),
           'n_attack': int((y == 1).sum()), 'n_benign': int((y == 0).sum())}
    return net, val


@torch.no_grad()
def score(net, X, bs=40):
    net.eval()
    out = [net(X[i:i+bs]).squeeze(1).numpy() for i in range(0, X.size(0), bs)]
    return np.concatenate(out)


def eval_capture(net, cap, rng, n_rep):
    trace, rid, _ = replay(cap, n_rep, rng)
    order = np.argsort([x[0] for x in trace], kind='stable')
    rid = np.array(rid)[order]
    segs = featurize(trace)
    X, _, M = to_tensor(segs)
    s = score(net, X)[M]                     # one logit per packet, in time order
    r = rid[:len(s)]
    flagged = s > 0.0
    per_replay = np.array([flagged[r == k].any() for k in np.unique(r)])
    return s, float(flagged.mean()), float(per_replay.mean()), int(len(s)), int(len(per_replay))


def auc(neg, pos):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['flood', 'flood+amp'], required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[777, 1, 2])
    ap.add_argument('--out', required=True)
    ap.add_argument('--reseg', action='store_true')
    a = ap.parse_args()
    RESEG = a.reseg
    kinds = ['syn', 'icmp', 'udp'] + (['amp'] if a.variant == 'flood+amp' else [])
    caps = {n: load_capture(n) for n in CLASSICAL + sum(PQ.values(), [])}
    results = []
    for fold, held in enumerate(CLASSICAL):
        train_caps = [caps[n] for n in CLASSICAL if n != held]
        for seed in a.seeds:
            rng = np.random.default_rng(seed * 100 + fold)
            segs = featurize(build_train(train_caps, kinds, rng))
            net, val = train_model(segs, seed)
            rec = {'variant': a.variant, 'reseg': a.reseg, 'fold': fold, 'held_out': held, 'seed': seed,
                   'n_train_segments': len(segs), 'val': val, 'test': {}}
            ers = np.random.default_rng(seed + 12345)
            s_held, pf, rf, npk, nrep = eval_capture(net, caps[held], ers, n_rep=300)
            rec['test']['Held-out classical'] = {'files': [held], 'pkt_flag': pf, 'replay_flag': rf,
                                                 'median_logit': float(np.median(s_held)), 'n_pkts': npk, 'n_replays': nrep}
            for cfg, files in PQ.items():
                ss, pfs, rfs, n1, n2 = [], [], [], 0, 0
                for f in files:
                    s, pf, rf, npk, nrep = eval_capture(net, caps[f], ers, n_rep=300)
                    ss.append(s); pfs.append(pf); rfs.append(rf); n1 += npk; n2 += nrep
                s = np.concatenate(ss)
                rec['test'][cfg] = {'files': files, 'pkt_flag': float(np.mean(pfs)), 'replay_flag': float(np.mean(rfs)),
                                    'pkt_flag_per_file': pfs, 'median_logit': float(np.median(s)),
                                    'auc_vs_heldout': auc(s_held, s), 'n_pkts': n1, 'n_replays': n2}
            results.append(rec)
            print(json.dumps({k: rec[k] for k in ['variant', 'fold', 'seed', 'val']}),
                  {c: round(v['pkt_flag'], 3) for c, v in rec['test'].items()}, flush=True)
    json.dump(results, open(a.out, 'w'), indent=1)
