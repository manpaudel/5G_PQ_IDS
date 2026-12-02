#!/usr/bin/env python3
"""Experiment 1: does a Random Forest trained on 5G-NIDD raise false positives
on our benign classical and post-quantum TLS captures?

Steps
  1. Inventory every capture in ../data/pcap: MD5, TLS version and key-share group
     (tshark), signature scheme (from the file name).
  2. Keep one capture per MD5 (byte-identical duplicates removed).
  3. Convert each unique capture to flows with Argus 3.0.8.2, using the same field
     list as the original convert_all.sh plus addresses and ports. Output names keep
     the extension, so foo.pcap and foo.pcapng no longer overwrite each other.
  4. Score every flow with the two saved 5G-NIDD models (v1: with Seq/Offset;
     v2: without them, plus State_ECO and sMeanPktSz). All flows are benign.
  5. Diagnostics: feature importances, the TTL 64->63 test, and per-signature
     server->client bytes vs. P(malicious).

Run with scikit-learn 1.6.1 (the version the models were saved with):
    python run_exp01.py
Requires: argus, ra, tshark on PATH.
"""
import hashlib, os, re, subprocess, glob, json
import numpy as np, pandas as pd, joblib
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
PCAP = os.path.join(HERE, '..', 'data', 'pcap')
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
FLOWS = os.path.join(HERE, 'flows'); os.makedirs(FLOWS, exist_ok=True)
TLS_PORTS = {443, 4433, 4435}

FIELDS = ('seq dur runtime mean sum min max proto stos dtos sdsb ddsb sttl dttl shops dhops cause '
          'pkts spkts dpkts bytes sbytes dbytes offset smeansz dmeansz load sload dload loss sloss dloss '
          'ploss sgap dgap rate srate drate state swin dwin svid dvid stcpb dtcpb tcprtt synack ackdat '
          'saddr daddr sport dport').split()


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def signature(name):
    n = name.lower()
    for key, lab in [('sphincs', 'SPHINCS+'), ('dili', 'Dilithium2'), ('dil2', 'Dilithium2'),
                     ('falcon', 'Falcon-512'), ('ecdsa', 'ECDSA'), ('rsa', 'RSA')]:
        if key in n:
            return lab
    if 'no-tls' in n or 'no_tls' in n:
        return 'No TLS'
    return 'Unknown'


def tls_info(path):
    out = subprocess.run(['tshark', '-r', path, '-Y', 'tls.handshake.type==2', '-T', 'fields',
                          '-e', 'tls.handshake.extensions_key_share_group',
                          '-e', 'tls.handshake.extensions.supported_version', '-e', 'tls.handshake.version'],
                         capture_output=True, text=True).stdout.split('\n')
    groups, vers = set(), set()
    for line in out:
        if not line.strip():
            continue
        g, sv, v = (line.split('\t') + ['', '', ''])[:3]
        if g: groups.add(g.split(',')[0])
        ver = sv or v
        if ver: vers.add({'0x0304': '1.3', '0x0303': '1.2'}.get(ver.split(',')[0], ver))
    return ';'.join(sorted(groups)), ';'.join(sorted(vers))


# ---------------------------------------------------------------- 1-2 inventory
rows = []
for p in sorted(glob.glob(os.path.join(PCAP, '*.pcap*'))):
    md5 = hashlib.md5(open(p, 'rb').read()).hexdigest()
    g, v = tls_info(p)
    rows.append(dict(capture=os.path.basename(p), md5=md5, signature=signature(os.path.basename(p)),
                     key_share_group=g, tls_version=v))
inv = pd.DataFrame(rows)
inv['duplicate_of'] = inv.groupby('md5')['capture'].transform('first')
inv.loc[inv.duplicate_of == inv.capture, 'duplicate_of'] = ''
inv.to_csv(os.path.join(OUT, 'capture_inventory.csv'), index=False)
uniq = inv[inv.duplicate_of == ''].copy()
print(f'{len(inv)} captures, {len(uniq)} unique after removing {len(inv) - len(uniq)} byte-identical duplicates')

# ---------------------------------------------------------------- 3 Argus
frames = []
for _, r in uniq.iterrows():
    src = os.path.join(PCAP, r.capture)
    a = os.path.join(FLOWS, r.capture + '.argus'); c = os.path.join(FLOWS, r.capture + '.csv')
    if not os.path.exists(c):
        r_ = subprocess.run(['argus', '-Z', '-r', src, '-w', a], capture_output=True)
        if r_.returncode != 0:
            # some pcapng files crash argus; retry after converting to classic pcap
            tmp = os.path.join(FLOWS, r.capture + '.tmp.pcap')
            subprocess.run(['editcap', '-F', 'pcap', src, tmp], check=True, capture_output=True)
            if os.path.exists(a): os.remove(a)
            r_ = subprocess.run(['argus', '-Z', '-r', tmp, '-w', a], capture_output=True)
            os.remove(tmp)
            if r_.returncode != 0:
                print('ARGUS FAILED:', r.capture); continue
            print('converted to pcap first:', r.capture)
        with open(c, 'w') as fh:
            subprocess.run(['ra', '-M', 'noman', '-n', '-c', ',', '-r', a, '-s'] + FIELDS, check=True, stdout=fh,
                           stderr=subprocess.DEVNULL)
    try:
        df = pd.read_csv(c, low_memory=False)
    except pd.errors.EmptyDataError:
        continue
    if len(df) == 0:
        continue
    for k in ['capture', 'signature', 'key_share_group', 'tls_version']:
        df[k] = r[k]
    frames.append(df)
flows = pd.concat(frames, ignore_index=True)
flows['Sport'] = pd.to_numeric(flows['Sport'], errors='coerce')
flows['Dport'] = pd.to_numeric(flows['Dport'], errors='coerce')


def role(r):
    ports = {r.Sport, r.Dport}
    if str(r.Proto).strip() == 'tcp' and ports & TLS_PORTS: return 'TLS tunnel'
    if ports & {22}: return 'SSH'
    if ports & {53}: return 'DNS'
    if str(r.Proto).strip() == 'sctp': return 'SCTP (NGAP)'
    if ports & {2152}: return 'GTP-U'
    if ports & {7777, 80}: return 'SBI/HTTP'
    return 'Other'
flows['role'] = flows.apply(role, axis=1)


# ---------------------------------------------------------------- 4 scoring
def prepare(df):
    d = df.copy()
    proto = d['Proto'].astype('string').str.strip().str.lower()
    state = d['State'].astype('string').str.strip().str.upper()
    for p in ['tcp', 'udp', 'icmp']: d[f'Proto_{p}'] = (proto == p).astype(int)
    for s in ['RST', 'INT', 'ECO']: d[f'State_{s}'] = (state == s).astype(int)
    for col in ['Seq', 'Offset', 'sTtl', 'AckDat', 'TcpRtt', 'sMeanPktSz', 'DstBytes', 'TotPkts']:
        d[col] = pd.to_numeric(d[col], errors='coerce')
    return d

M = os.path.join(HERE, 'models')
models = {
    'v1': (joblib.load(f'{M}/5gnidd_rf_model.joblib'), joblib.load(f'{M}/5gnidd_features.joblib'),
           joblib.load(f'{M}/5gnidd_training_medians.joblib')),
    'v2': (joblib.load(f'{M}/5gnidd_rf_no_seq_offset.joblib'), joblib.load(f'{M}/5gnidd_features_no_seq_offset.joblib'),
           joblib.load(f'{M}/5gnidd_medians_no_seq_offset.joblib')),
}
X = prepare(flows)
for v, (rf, feats, med) in models.items():
    Xi = X[feats].fillna(med)
    flows[f'p_{v}'] = rf.predict_proba(Xi)[:, 1]
    flows[f'alert_{v}'] = rf.predict(Xi)
flows.to_csv(os.path.join(OUT, 'flow_scores.csv'), index=False)

summary = {}
for subset, mask in [('all flows', np.ones(len(flows), bool)), ('TLS tunnel flows', flows.role == 'TLS tunnel')]:
    n = int(mask.sum()); s = {'flows': n}
    for v in models:
        k = int(flows.loc[mask, f'alert_{v}'].sum()); lo, hi = cp(k, n)
        s[v] = dict(alerts=k, rate=k / n, ci95=[lo, hi])
    summary[subset] = s
alerts_v2 = flows[flows.alert_v2 == 1][['capture', 'role', 'Proto', 'SrcAddr', 'Sport', 'DstAddr', 'Dport', 'TotPkts', 'TotBytes', 'p_v2']]
alerts_v2.to_csv(os.path.join(OUT, 'v2_alerts.csv'), index=False)

# ---------------------------------------------------------------- 5 diagnostics
imp = {v: dict(sorted(zip(f, map(float, rf.feature_importances_)), key=lambda x: -x[1]))
       for v, (rf, f, _) in models.items()}

rf2, f2, m2 = models['v2']
tls = flows.role == 'TLS tunnel'
Xt = X.loc[tls, f2].fillna(m2)
base = float(rf2.predict(Xt).mean())
Xt63 = Xt.copy(); Xt63.loc[Xt63.sTtl == 64, 'sTtl'] = 63
Xall63 = Xt.copy(); Xall63['sTtl'] = 63
ttl = dict(flagged_ttl_as_captured=base, flagged_ttl_64_to_63=float(rf2.predict(Xt63).mean()),
           flagged_all_ttl_set_63=float(rf2.predict(Xall63).mean()),
           n_tls_flows=int(tls.sum()), n_with_ttl64=int((Xt.sTtl == 64).sum()))
sweep = {}
for val in [60, 200, 600, 1000, 1500]:
    Xs = Xt.copy(); Xs['sMeanPktSz'] = val; sweep[val] = float(rf2.predict(Xs).mean())

sel = tls & (flows.tls_version == '1.3') & (flows.key_share_group == '29') & (pd.to_numeric(flows.TotPkts, errors='coerce') >= 8)
per_sig = (flows[sel].assign(DstBytes=pd.to_numeric(flows.DstBytes, errors='coerce'))
           .groupby('signature').agg(flows=('p_v2', 'size'), median_server_to_client_bytes=('DstBytes', 'median'),
                                     mean_p_malicious_v2=('p_v2', 'mean')))
order = ['ECDSA', 'RSA', 'Falcon-512', 'Dilithium2', 'SPHINCS+']
per_sig = per_sig.reindex([o for o in order if o in per_sig.index])
per_sig.to_csv(os.path.join(OUT, 'per_signature.csv'))
cfg_counts = flows[tls].groupby('signature').size().to_dict()

res = dict(summary=summary, feature_importance=imp, ttl_test=ttl, sMeanPktSz_sweep_flag_rate=sweep,
           tls_flows_per_signature=cfg_counts, n_unique_captures=len(uniq), n_captures=len(inv))
json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
print(alerts_v2.to_string(index=False))
print('TTL test:', ttl); print('sMeanPktSz sweep:', sweep)
print(per_sig.round(3).to_string())
print('importances v1 top3:', list(imp['v1'].items())[:3]); print('importances v2 top3:', list(imp['v2'].items())[:3])
