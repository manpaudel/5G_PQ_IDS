# PQ-TLS and Intrusion Detection in the 5G Control Plane: Experiments 1–3

Code, data and results behind the progress report *Analysis of Intrusion Detection
System for 5G Networks During the Post-Quantum TLS Migration* (Paudel, Koltak, Vemireddy).

All three experiments ask the same question: **what does an existing IDS do with benign
post-quantum (PQ) TLS traffic from our Open5GS/UERANSIM testbed?** Every test packet or flow is
benign, so every alert is a false positive.

| | Detector | Type | Trained on | Main result | Failure mode |
|---|---|---|---|---|---|
| Exp 1 | Random Forest (5G-NIDD) | Supervised, flow features (Argus) | Public 5G-NIDD dataset | 0 false alarms on PQ TLS, but score is flat while server→client bytes grow 8× | **Blind** |
| Exp 2 | Kitsune (NDSS 2018) | Unsupervised, 100 damped packet-size/timing statistics | Our classical TLS only | Scores rise with signature size; AUC vs held-out classical 0.63–0.71 (Falcon), 0.93 (Dilithium), 0.98 (SPHINCS+) | **Brittle** |
| Exp 3 | Exosphere (CCS 2024) | Supervised CNN on packet-length/timing sequences | Our classical TLS + synthetic floods | Classical ≈0% flagged; ≈100% of PQ replays raise an alert; 38% of SPHINCS+ packets flagged | **Brittle** |

## Folder layout

```
README.md                  this file
requirements.txt           Python packages
data/pcap/                 107 testbed captures (shared by all experiments)
exp01_5gnidd_rf/           Experiment 1: 5G-NIDD Random Forest
  run_exp01.py             full pipeline: inventory -> Argus -> scoring -> diagnostics
  models/                  the two saved 5G-NIDD Random Forests (v1, v2) + feature lists + medians
  flows/                   Argus flow CSVs, one per unique capture
  results/                 capture_inventory.csv, flow_scores.csv, v2_alerts.csv,
                           per_signature.csv, summary.json
  original_scripts/        the original training/testing scripts the models came from
exp02_kitsune/             Experiment 2: Kitsune pilot
  run_exp02.py             3-fold protocol, own-timeline scoring, carry-over check
  Kitsune-py/              Kitsune-py (MIT), commit 7c8ea51, unmodified
  results/                 results_v2_own_timeline.json, carryover_check.json, summary.md
report/                    progress_report.tex (final report, LaTeX source) + new bib entry
exp03_exosphere/           Experiment 3: Exosphere
  run_exosphere.py         training with synthetic floods, per-capture evaluation
  pcaputil.py              minimal pcap reader (dpkt)
  summarize.py, diagnose.py
  Exosphere/               Exosphere demo code (GPL-3.0), commit d9d7c83, unmodified
  results/                 r_*.json (4 setups x 9 models), summary.json
```

## Setup

Tested on Ubuntu 24.04, Python 3.13, CPU only.

```bash
sudo apt-get install argus-client argus-server tshark    # Exp 1 (Argus 3.0.8.2), Exp 1-2 (tshark)
pip install -r requirements.txt
# Exp 1 loads models pickled with scikit-learn 1.6.1; use that exact version for it:
python -m venv venv_sk161 && venv_sk161/bin/pip install scikit-learn==1.6.1 pandas joblib scipy
```

## Running

```bash
cd exp01_5gnidd_rf && ../venv_sk161/bin/python run_exp01.py      # ~1 min (flow CSVs are cached in flows/)
cd exp02_kitsune  && python run_exp02.py                          # ~10 s
cd exp03_exosphere
python run_exosphere.py --variant flood      --out results/r_flood.json         # ~2 min per setup
python run_exosphere.py --variant flood+amp  --out results/r_amp.json
python run_exosphere.py --variant flood --reseg      --out results/r_flood_reseg.json
python run_exosphere.py --variant flood+amp --reseg  --out results/r_amp_reseg.json
python summarize.py
```

All three were re-run from this folder and reproduce the numbers in the report.

## The captures (`data/pcap`)

Captured on the testbed of Hanna et al. (2024): VPN-over-TLS tunnels between 5G network functions,
with RSA, ECDSA, Falcon-512, Dilithium2 and SPHINCS+ certificates. `exp01_5gnidd_rf/results/capture_inventory.csv`
lists every file with its MD5, signature scheme (from the file name), TLS version and key-share group (from tshark).

Known issues, found in the data audit and handled in the code:

- **7 byte-identical duplicates** (e.g. `capture1-rsa2.pcap` = `capture1-rsa.pcap`). Exp 1 keeps one per MD5; Exps 2–3 use only unique files.
- **Mixed key exchange and TLS versions.** Key-share group 29 (X25519) in 47 captures, group 570 (0x023A, an OQS code point, believed to be Kyber-512; to be confirmed) in 16 (`*-good*`, port 4433); 10 captures are TLS 1.2.
- **Missing handshakes.** Some captures (`CP-Boot-TLS`, `nrf-to-scpd`, `nfboottls`) start after the tunnel was up.
- **Background traffic.** Cloud captures contain SSH from internet scanners and DNS bursts.
- **Segmentation offload was on**: TCP frames up to 2,882 B. Exp 3 tests the effect by splitting them (`--reseg`).
- **Argus fails on 3 pcapng files** (`nonipsec_reg`, `nonipsec_to_ipsec_call`, `volte`), also in the original pipeline; they are skipped.
- The original `convert_all.sh` wrote `foo.pcap` and `foo.pcapng` to the same CSV, losing 6 captures; `run_exp01.py` keeps the extension in output names.

**Cohort B** (Exps 2–3): host pair 192.168.235.11 → 192.168.233.16:4435, X25519, TLS 1.3, captured 2025-05-05.
Classical: `capture1-rsa`, `capture1-rsa1`, `capture1-ecdsa`. PQ: `capture1-falcon`, `-falcon1`, `-dili`, `-dili1`, `-sphincs`, `-sphincs1`.
Each file holds 3 TLS connections (45–71 packets).

---

## Experiment 1: Random Forest trained on 5G-NIDD

**Question.** Does a supervised IDS trained on the public 5G-NIDD dataset raise false positives on our benign classical and PQ TLS flows?

**Models.** Two Random Forests (scikit-learn defaults, `random_state=0`) trained on 5G-NIDD `Encoded.csv` (70/30 split) by the scripts in `original_scripts/`:
- **v1**: top-10 ANOVA features: `Seq, Offset, sTtl, Proto_tcp, AckDat, Proto_udp, State_RST, State_INT, TcpRtt, Proto_icmp`.
- **v2**: v1 without `Seq`/`Offset`, plus `State_ECO` and `sMeanPktSz`.

`Encoded.csv` is not included (download 5G-NIDD separately to retrain).

**Pipeline** (`run_exp01.py`): MD5 inventory and deduplication → Argus 3.0.8.2 with the original field list plus addresses/ports → flow roles from ports (TLS 443/4433/4435, SSH, DNS, …) → scoring with both models (missing values filled with the 5G-NIDD training medians) → diagnostics.

**Results** (100 unique captures, 915 flows, 107 TLS tunnel flows):

| | Flows | v1 alerts | v2 alerts |
|---|---|---|---|
| All flows | 915 | 0 (0.0%, 95% CI 0–0.4%) | 5 (0.55%) |
| TLS tunnel flows | 107 | 0 (0.0%, 95% CI 0–3.4%) | 1 (0.9%) |

- The 5 v2 alerts: 4 SSH flows from internet hosts to the cloud VM (probably real scanners) and 1 three-packet TLS fragment scored P = 0.51.
- **No PQ configuration produced a false positive, but the model does not respond to PQ** (TLS 1.3 + X25519 flows with ≥ 8 packets):

| Signature | Flows | Median server→client bytes | v2 mean P(malicious) |
|---|---|---|---|
| ECDSA | 7 | 2,367 | 0.11 |
| RSA | 12 | 3,309 | 0.10 |
| Falcon-512 | 17 | 4,352 | 0.12 |
| Dilithium2 | 13 | 8,109 | 0.08 |
| SPHINCS+ | 8 | 18,880 | 0.07 |

**Why (blind, not robust):**
- No byte-volume features. `sMeanPktSz` is client-side; PQ grows the server side. Setting `sMeanPktSz` to any value from 60 to 1,500 flags 0% of TLS flows.
- v1: `Seq` + `Offset` (Argus record number and file offset) carry 55% of the importance.
- v2: `sTtl` carries 38%. Setting the TTL of the 107 TLS flows to 63 (106 had 64) raises the flagged share from 0.9% to 87.9%. The model learned the 5G-NIDD topology (a shortcut feature).

---

## Experiment 2: Kitsune trained on classical TLS

**Detector.** Kitsune-py (`netStat`/AfterImage + `KitNET`), unmodified; 100 features (this version omits one host-level group). One compatibility shim: `np.Inf` is aliased to `np.inf` for NumPy 2.

**Protocol** (`run_exp02.py`):
- Folds: leave one classical capture out (3 folds).
- Training: the other two classical captures, alternated and repeated 40× (3,600 packets, 10 s gaps); FMgrace 360, ADgrace 3,239, maxAE 10; deterministic (KitNET's fixed `RandomState(1234)`).
- Threshold: 99th percentile of RMSE on an in-sample replay of the training captures.
- Testing: each test capture on its **own timeline**, continuing from a copy of the trained state.

**Results** (averages over 3 folds):

| Config | Median RMSE | × held-out | AUC vs held-out | Packet alert rate |
|---|---|---|---|---|
| Held-out classical | 0.095 | 1.0 | – | 0.31–0.53 |
| Falcon-512 | 0.135 | 1.4 | 0.63–0.71 | 0.51–0.68 |
| Dilithium2 | 0.269 | 2.8 | 0.93 | 0.94–1.00 |
| SPHINCS+ | 2.00 | 21 | 0.98 | 0.96–1.00 |

**Carry-over.** On a single shared timeline, Kitsune's damped statistics (slowest half-life ≈ 100 s) carry over: a Falcon capture scored right after SPHINCS+ has median RMSE 1.65–1.76 instead of 0.12–0.14 (`carryover_check.json`). This is why each test capture gets its own timeline.

**Limitations.** Baseline undertrained (2 distinct captures), so 31–53% of held-out classical packets are flagged; at handshake level everything is flagged, so no significance test; packets are not independent; offload on.

---

## Experiment 3: Exosphere

**Detector.** Exosphere demo code (1-D U-Net, BCE + Dice loss), `model.py` and `loss.py` unchanged; featurization from `data.py` reimplemented exactly (length/1,500 and −IAT/100 µs per packet, 500-packet segments). Alert: logit > 0 (the released threshold). PyTorch, CPU.

**Training data.** Exosphere is supervised. The authors' dataset could not be downloaded in our environment, so floods were **synthesized**: SYN (60 B), ICMP (98 B) and fixed-size UDP (64–1,400 B) floods, mean inter-arrival 2–50 µs, overlaid on replays of the classical training captures (~40% of packets attack). Setup `flood+amp` adds near-MTU amplification floods.

**Protocol.** Same cohort and folds as Exp 2; 3 seeds per fold (9 models); 15 epochs, batch 10, lr 1e-3; each test capture replayed 300× on its own timeline. `--reseg` undoes offload by splitting frames > 1,514 B into 1,514-B frames 12 µs apart.

**Results** (setup `flood`, median and range over 9 models; AUC = mean):

| Test traffic | Packets flagged | Replays with ≥ 1 alert | AUC vs held-out |
|---|---|---|---|
| Held-out classical | 0.0% (0–3.3) | 0% (0–49.8) | – |
| Falcon-512 | 4.8% (3.8–10.9) | 100% (75.5–100) | 0.58 |
| Dilithium2 | 7.8% (5.0–9.8) | 99.7% (99.7–100) | 0.62 |
| SPHINCS+ | 38.4% (32.8–40.2) | 100% | 0.67 |

- All models learned the synthetic floods (validation TPR ≥ 0.998, FPR ≤ 0.2%).
- Same ordering in the other three setups; mean SPHINCS+ packets flagged 38.1% (`flood+amp`), 40.2% (`flood --reseg`), 47.1% (`flood+amp --reseg`); held-out classical ≤ 0.4%.
- **What gets flagged** (`diagnose.py`): the server's certificate flight and the ACKs between its back-to-back segments. Classical handshakes: nothing.

**Limitations.** Synthetic attacks, not the authors' traces; replays are copies of 2–3 captures per configuration, so no significance test; one of 9 models alerted on 49.8% of its held-out classical replays; no PQ-based attacks tested.

---

## What the three results mean together

None of the detectors has a variable for the cryptographic state of a connection. A detector
that cannot see the change ignores it (Exp 1, blind); a detector that can see it treats it as
an anomaly or an attack (Exps 2–3, brittle). The report proposes crypto-state-aware detection:
infer the state from the handshake, predict the expected overhead from standardized key and
signature sizes, score only the residual, and calibrate thresholds per state.

## Licenses

Kitsune-py: MIT (see `exp02_kitsune/Kitsune-py/LICENSE`). Exosphere: GPL-3.0 (see
`exp03_exosphere/Exosphere/LICENSE`). 5G-NIDD: see its publisher's terms.
