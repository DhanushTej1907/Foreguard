"""Onset-AP differences with scenario-bootstrap 95% CIs (the small table below Table IV).

Each value is the onset AP of a predictor minus that of the GCN-LSTM ("vs GNN") or of continuous persistence
("vs pers."). Onset windows are link-windows whose last observed label is 0 (model.metrics). The CI comes from
model.metrics.bootstrap_ap_difference: 2,000 draws, seed 42, test scenarios resampled with replacement; for the
GCN-LSTM and LSTM-only rows the AP is averaged over the three training seeds in every draw.

Analysis only (no new simulation or training). Input: results/forecast_analysis_preds.npz, the test-set scores
written by forecast_analysis.py. The GCN-LSTM vs continuous-persistence and GCN-LSTM vs LSTM-only rows must equal
the bootstrap stored in research/benchmark_results_v4.json (checked below).

  python revision/scripts/rev7_onset_ci.py      -> results/rev7_onset_ci.json
"""
from paths import NF_ROOT, RESULTS  # folder locations (see paths.py)
import json, os, sys
import numpy as np
sys.path.insert(0, NF_ROOT)
from sklearn.metrics import average_precision_score
from model.metrics import bootstrap_ap_difference

DRAWS, SEED = 2000, 42
d = np.load(os.path.join(RESULTS, 'forecast_analysis_preds.npz'))
y, last, groups = d['y'], d['last'], d['groups']
P = {'gcn_lstm': [d[f'gnn_{k}'] for k in range(3)],
     'lstm_only': [d[f'lstm_only_{k}'] for k in range(3)],
     'logistic_regression': [d['lr']],
     'persistence_continuous': [d['pc']],
     'persistence_binary': [d['last']]}
onset = last == 0
onset_ap = {n: float(np.mean([average_precision_score(y[onset], s[onset]) for s in S])) for n, S in P.items()}


def ci(a, b):
    r = bootstrap_ap_difference(y, P[a], P[b], last, groups, draws=DRAWS, seed=SEED)['onset']
    return dict(point=r['point'], ci95=r['ci95'], valid_draws=r['valid_draws'])


rows = {}
for n in P:
    rows[n] = dict(onset_ap=onset_ap[n],
                   vs_gnn=None if n == 'gcn_lstm' else ci(n, 'gcn_lstm'),
                   vs_persistence=None if n == 'persistence_continuous' else ci(n, 'persistence_continuous'))

# Gate: the two contrasts stored by research_benchmark.py must be reproduced exactly.
bench = json.load(open(os.path.join(NF_ROOT, 'research', 'benchmark_results_v4.json')))['forecast']['bootstrap']
ref = bench['gnn_minus_persistence_continuous']['onset']
assert np.isclose(rows['gcn_lstm']['vs_persistence']['point'], ref['point']), 'GNN vs persistence point differs'
assert np.allclose(rows['gcn_lstm']['vs_persistence']['ci95'], ref['ci95']), 'GNN vs persistence CI differs'
ref = bench['gnn_minus_lstm_only']['onset']
assert np.isclose(-rows['lstm_only']['vs_gnn']['point'], ref['point']), 'GNN vs LSTM point differs'

out = dict(description=__doc__.strip().split('\n')[0], draws=DRAWS, seed=SEED,
           scenarios=int(len(np.unique(groups))), onset_windows=int(onset.sum()),
           onset_positives=int(y[onset].sum()), rows=rows)
path = os.path.join(RESULTS, 'rev7_onset_ci.json')
with open(path, 'w') as f:
    json.dump(out, f, indent=1)

fmt = lambda r: '—' if r is None else f"{r['point']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
print(f"{'predictor':24s} {'onset AP':>8s}  {'vs GNN':26s} vs pers.")
for n, r in rows.items():
    print(f"{n:24s} {r['onset_ap']:8.3f}  {fmt(r['vs_gnn']):26s} {fmt(r['vs_persistence'])}")
print('wrote', path)
