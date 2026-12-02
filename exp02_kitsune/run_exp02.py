#!/usr/bin/env python3
"""Experiment 2: Kitsune (Mirsky et al., NDSS 2018) trained on classical TLS only.

Uses netStat/AfterImage (feature extraction, 100 features) and KitNET (ensemble of
autoencoders) from github.com/ymirsky/Kitsune-py, commit 7c8ea51, unmodified.
Packets are parsed with Kitsune's own tshark field list.

Cohort B: 192.168.235.11 -> 192.168.233.16:4435, X25519, TLS 1.3.
  classical : capture1-rsa, capture1-rsa1, capture1-ecdsa   (3 handshakes each)
  PQ        : falcon, falcon1 / dili, dili1 / sphincs, sphincs1

Protocol
  folds     : leave one classical capture out (3 folds)
  training  : the two other classical captures, alternated and repeated 40x
              (3,600 packets), 10 s gap between segments; FMgrace=360, ADgrace=3239,
              maxAE=10. KitNET's autoencoders use a fixed RandomState(1234).
  threshold : 99th percentile of RMSE on an in-sample replay of the two training captures
  testing   : v2 (main): each test capture on its own timeline, continuing from a copy
              of the trained state after a 10 s gap.
              v1 (carry-over check): all test captures on one timeline, 10 s gaps.
"""
import sys, os, copy, json, subprocess, csv
import numpy as np
from sklearn.metrics import roc_auc_score

KIT = os.environ.get('KITSUNE_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Kitsune-py'))
sys.path.insert(0, KIT)
# Kitsune-py (2018) uses np.Inf, removed in NumPy 2.0; alias it (no behavioral change).
if not hasattr(np, 'Inf'):
    np.Inf = np.inf
import netStat as ns                       # noqa: E402
from KitNET.KitNET import KitNET           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PCAP = os.path.join(HERE, '..', 'data', 'pcap')
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
TSV = os.path.join(HERE, 'tsv'); os.makedirs(TSV, exist_ok=True)

CLASSICAL = ['capture1-rsa', 'capture1-rsa1', 'capture1-ecdsa']
PQ = {'Falcon-512': ['capture1-falcon', 'capture1-falcon1'],
      'Dilithium2': ['capture1-dili', 'capture1-dili1'],
      'SPHINCS+': ['capture1-sphincs', 'capture1-sphincs1']}
FIELDS = ('frame.time_epoch frame.len eth.src eth.dst ip.src ip.dst tcp.srcport tcp.dstport udp.srcport '
          'udp.dstport icmp.type icmp.code arp.opcode arp.src.hw_mac arp.src.proto_ipv4 arp.dst.hw_mac '
          'arp.dst.proto_ipv4 ipv6.src ipv6.dst').split()
GAP = 10.0


def load_rows(name):
    """Parse a capture with Kitsune's tshark field list; timestamps relative to the first packet."""
    tsv = os.path.join(TSV, name + '.tsv')
    if not os.path.exists(tsv):
        cmd = ['tshark', '-r', os.path.join(PCAP, name + '.pcap'), '-T', 'fields', '-E', 'header=y', '-E', 'occurrence=f']
        for f in FIELDS: cmd += ['-e', f]
        with open(tsv, 'w') as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.DEVNULL, check=True)
    rows = list(csv.reader(open(tsv), delimiter='\t'))[1:]
    t0 = float(rows[0][0])
    for r in rows: r[0] = float(r[0]) - t0
    return rows


def parse(row, ts):
    """Same logic as Kitsune FeatureExtractor.get_next_vector (TSV branch)."""
    IPtype = np.nan; framelen = row[1]; srcIP = dstIP = ''
    if row[4] != '': srcIP, dstIP, IPtype = row[4], row[5], 0
    elif row[17] != '': srcIP, dstIP, IPtype = row[17], row[18], 1
    srcproto = row[6] + row[8]; dstproto = row[7] + row[9]
    srcMAC, dstMAC = row[2], row[3]
    if srcproto == '':
        if row[12] != '': srcproto = dstproto = 'arp'; srcIP, dstIP, IPtype = row[14], row[16], 0
        elif row[10] != '': srcproto = dstproto = 'icmp'; IPtype = 0
        elif srcIP + srcproto + dstIP + dstproto == '': srcIP, dstIP = row[2], row[3]
    return (IPtype, srcMAC, dstMAC, srcIP, srcproto, dstIP, dstproto, int(framelen), float(ts))


class Det:
    def __init__(self):
        self.ns = ns.netStat(np.nan, 100000000000, 100000000000)
        self.kn = KitNET(len(self.ns.getNetStatHeaders()), 10, 360, 3239)
        self.t = 0.0                     # current end of timeline

    def feed(self, rows, mode):
        start = self.t + GAP if self.t > 0 else 0.0
        out = []
        for r in rows:
            x = self.ns.updateGetStats(*parse(r, start + r[0]))
            out.append(self.kn.train(x) if mode == 'train' else self.kn.execute(x))
        self.t = start + rows[-1][0]
        return np.array(out)


def run():
    caps = {n: load_rows(n) for n in CLASSICAL + sum(PQ.values(), [])}
    results, carry = [], []
    for fold, held in enumerate(CLASSICAL):
        tr = [n for n in CLASSICAL if n != held]
        d = Det()
        for k in range(40):
            for n in tr:
                d.feed(caps[n], 'train')
        assert d.kn.n_trained == 40 * sum(len(caps[n]) for n in tr)
        snap = copy.deepcopy(d)

        th = copy.deepcopy(snap)
        ins = np.concatenate([th.feed(caps[n], 'exec') for n in tr])
        tau = float(np.percentile(ins, 99))

        def score(name):
            e = copy.deepcopy(snap)
            return e.feed(caps[name], 'exec')

        held_s = score(held)
        rec = {'fold': fold, 'held_out': held, 'train': tr, 'threshold_p99': tau, 'n_train_packets': int(d.kn.n_trained),
               'configs': {'Held-out classical': {'files': [held], 'median_rmse': float(np.median(held_s)),
                                                  'pkt_alert_rate': float((held_s > tau).mean()),
                                                  'n_pkts': int(len(held_s))}}}
        for cfg, files in PQ.items():
            per = [score(f) for f in files]
            s = np.concatenate(per)
            y = np.r_[np.zeros(len(held_s)), np.ones(len(s))]
            rec['configs'][cfg] = {
                'files': files, 'median_rmse': float(np.median(s)),
                'median_rmse_per_file': [float(np.median(p)) for p in per],
                'ratio_vs_heldout': float(np.median(s) / np.median(held_s)),
                'auc_vs_heldout': float(roc_auc_score(y, np.r_[held_s, s])),
                'pkt_alert_rate': float((s > tau).mean()),
                'pkt_alert_rate_per_file': [float((p > tau).mean()) for p in per], 'n_pkts': int(len(s))}
        results.append(rec)

        # v1-style single timeline: shows carry-over of damped statistics
        order = [held, 'capture1-sphincs', 'capture1-falcon', 'capture1-dili', 'capture1-sphincs1', 'capture1-falcon1', 'capture1-dili1']
        e = copy.deepcopy(snap)
        single = {n: float(np.median(e.feed(caps[n], 'exec'))) for n in order}
        carry.append({'fold': fold, 'single_timeline_order': order, 'median_rmse_single_timeline': single,
                      'median_rmse_own_timeline': {n: float(np.median(score(n))) for n in order}})
        print(json.dumps({'fold': fold, 'tau': round(tau, 4),
                          **{c: (round(v['median_rmse'], 3), round(v.get('auc_vs_heldout', float('nan')), 3),
                                 round(v['pkt_alert_rate'], 2)) for c, v in rec['configs'].items()}}), flush=True)
    json.dump(results, open(os.path.join(OUT, 'results_v2_own_timeline.json'), 'w'), indent=1)
    json.dump(carry, open(os.path.join(OUT, 'carryover_check.json'), 'w'), indent=1)

    # summary table (averages over folds, ranges)
    lines = ['| Config | Median RMSE (mean of folds) | x held-out (ratio of means) | AUC vs held-out (range) | Packet alert rate (range) |',
             '|---|---|---|---|---|']
    for cfg in ['Held-out classical'] + list(PQ):
        m = np.mean([r['configs'][cfg]['median_rmse'] for r in results])
        ratio = m / np.mean([r['configs']['Held-out classical']['median_rmse'] for r in results])
        a = [r['configs'][cfg].get('auc_vs_heldout') for r in results]
        pr = [r['configs'][cfg]['pkt_alert_rate'] for r in results]
        astr = 'n/a' if a[0] is None else f'{min(a):.2f}-{max(a):.2f}'
        lines.append(f'| {cfg} | {m:.3f} | {ratio:.1f} | {astr} | {min(pr):.2f}-{max(pr):.2f} |')
    open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    for c in carry:
        st, ow = c['median_rmse_single_timeline'], c['median_rmse_own_timeline']
        print('fold', c['fold'], ' '.join(f"{n.replace('capture1-','')}: {st[n]:.2f} vs {ow[n]:.2f}" for n in st))


if __name__ == '__main__':
    run()
