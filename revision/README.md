# ForeGuard (NeuralFabric) – revision experiments

Code, raw results and figures behind every number that was added to the paper in response to the
review. Everything runs on top of the unchanged NeuralFabric project (simulator, models, checkpoints
and `research/benchmark_results_v4.json`); nothing in the project folder is modified.

## Setup

1. This folder sits inside the ForeGuard repository (NeuralFabric is the project's earlier name), and
   `NF_ROOT` defaults to the repo root. Set it only if the project lives somewhere else:
   ```
   export NF_ROOT=/path/to/Foreguard      # folder with config.py, simulation/, checkpoints/
   ```
2. Install the tested requirements, which include SciPy: `pip install -r $NF_ROOT/requirements-tested.txt`
   (or `requirements.txt` plus `scipy`). Most results here were produced on the cloud VM of Section IV-A
   (2 vCPUs) with Python 3.13, PyTorch 2.14.1 (CPU), NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1,
   NetworkX 3.6.1 and Matplotlib 3.11.2.

## Run

```
bash revision/scripts/run_all.sh   # from the repo root; review rounds 1-4 in dependency order (about 1.5-2 h with 2 workers)
python3 revision/scripts/run_exps.py delay  # or one experiment group (see the docstring of run_exps.py)
```

Experiment groups append to `results/<group>.jsonl` and are resumable: tasks already in the file are
skipped, so delete a file to recompute that group. The routing runs are deterministic; before the new
experiments, 156 runs of the stored benchmark (every strategy, seeds 3000-3001) were reproduced
exactly (`verify_modelfree.py`, `results/verify_model.jsonl`). Timing results depend on the machine.

`run_all.sh` covers the review rounds 1-4 and the first Round 5 build (`rev5_cap.py`). The later experiments
are run separately, in the orders given below and in each script's docstring: Round 5 `rev5_capterms` (see
below), Concern 3 (`c3_*.py`, `results/c3/PROTOCOL.md`), Concern 4 (`c4_sweep.py`, then `c4_analyze.py gate`
and `summary`, then `c4_clustered.py`; `results/c4/PROTOCOL.md`), Round 6 (`rev6_hostbuf.py run`, `gate`,
`analyze`), the load-sweep extensions (`rev7_loadext.py run`, `gate`, `analyze`) and the onset-AP CIs
(`rev7_onset_ci.py`, after `forecast_analysis.py`; about 4 min).

## Where each part of the paper comes from

Section, table and figure numbers refer to the final ForeGuard paper. Script comments and generated reports
(`REPORT.md`, `tables.md`, summaries) keep the table numbers of the review round in which they were written; the
table below gives the final numbers. Table IV, Table V (apart from the score-without-rules and FlowBender-style
rows) and Figs. 2, 4, 5, 7 and 9 come from the main project (`research/benchmark_results_v4.json`, built by `research_benchmark.py`; figures and tables
by `tools/make_paper_assets.py`), not from this folder.

| Paper | Script | Result file(s) |
|---|---|---|
| V-A calibration: ECE, reliability diagram (Fig. 3), Platt scaling | `forecast_analysis.py`, `platt_params.py`, `fig_reliability.py` | `forecast_analysis.json`, `platt_params.json` |
| V-A/V-B test-scenario overlap check and per-scenario AP comparison (Table A1) | `leakage_check.py`, `forecast_analysis.py` | `leakage_check.json`, `forecast_analysis.json` |
| V-A onset-AP differences with scenario-bootstrap 95% CIs (table below Table IV; reproduces the two stored contrasts of `research/benchmark_results_v4.json`) | `rev7_onset_ci.py` (analysis only, reads `forecast_analysis_preds.npz`) | `rev7_onset_ci.json` |
| V-C/V-D per-family results, TOST equivalence, family-clustered bootstrap on the stored benchmark (Tables VI, VII) | `analyze_existing.py`, `equiv.py` | `existing_analysis.json`, `equiv.json` |
| V-C/V-D benchmark rerun on unseen traffic seeds 4000-4009 (unseen-seed rows of Table VI) | `run_exps.py replicate`, `equiv.py` | `replicate.jsonl`, `equiv.json` |
| V-E leave-one-rule-out ablation (Fig. 6) | `run_exps.py ablation`, `fig_new.py` | `ablation.jsonl` |
| V-E sensitivity to alpha, delta, kappa (Table VIII; the M rows come from the project's `research/guard_sweep_v4.json`) | `run_exps.py sweep` | `sweep.jsonl` |
| V-E routing with Platt-recalibrated probabilities | `run_exps.py platt` | `platt.jsonl` |
| V-F telemetry and actuation delay (Fig. 8), congestion episode lengths | `run_exps.py delay`, `episodes.py`, `fig_new.py` | `delay.jsonl`, `episodes.json` |
| V-G packet reordering and per-flow loss | `run_exps.py instrument` | `instrument.jsonl` |
| V-G closed-loop transport, FCT and slowdown (Table IX) | `run_exps.py closedloop` | `closedloop.jsonl` |
| V-H controller and inference time, coarser forecast interval | `run_exps.py timing`, `timing_original.py`, `run_exps.py interval` | `timing.jsonl`, `timing_original.json`, `interval.jsonl` |
| All of the above, aggregated with paired-bootstrap CIs | `summarize_all.py` | `summary.json` |
| Round 2: add-one-in rule ablation (V-E, Table A2) | `rev2_exps.py addone`, `rev2_analyze.py` | `rev2_addone.jsonl`, `rev2_summary.json` |
| Round 2: score without rules in Tables V and IX and the reordering study | `rev2_exps.py noguard`, `rev2_analyze.py` | `rev2_noguard.jsonl`, `rev2_summary.json` |
| Round 2: random / static / oracle risk signals (V-F, "Control signals", Table A4) | `rev2_exps.py controls`, `rev2_analyze.py` | `rev2_controls.jsonl`, `rev2_summary.json` |
| Round 2: FCT with unfinished flows censored at 600 ticks (V-G) | `rev2_analyze.py` | `rev2_summary.json` (`table9`) |
| Round 3/4: offered-load sweep, load factors 0.1–1.0 (V-F, Table A6) | `rev3_load.py`, `rev3_analyze.py` | `rev3_load.jsonl`, `rev3_load_summary.json` |
| Round 4: noisy / rate-blind / telemetry rates, signal-free guard, controls with reordering (Tables A4, A5) | `rev4_c1.py`, `rev4_c2.py`, `rev4_c1_analyze.py` | `rev4_c1.jsonl`, `rev4_c1_summary.json` |
| Round 4: closed loop with reordering penalty (Table A10) | `rev4_c4.py`, `rev4_c4_analyze.py` | `rev4_c4.jsonl`, `rev4_c4_summary.json` |
| Round 4: FlowBender-style baseline (V-I, Table V) | `rev4_fb.py`, `rev4_fb_analyze.py` | `rev4_fb.jsonl`, `rev4_fb_summary.json` |
| Round 5: terms of the capacity check (V-E, Table A3): configs A, B, C′, D, E, no check × score / random signal; counterfactual term attribution from audit-enabled A runs | `rev5_capterms.py`, `rev5_capterms_analyze.py`, `rev5_stats.py`, `rev5_external_check.py` | `rev5_capterms.jsonl` (720 outcome runs, audit off), `rev5_capterms_audit.jsonl` (120 A runs, audit on), `rev5_capterms_validation.jsonl` (60 ECMP, gate G0), `rev5_capterms_meta.json`, `rev5_capterms_summary.json` |
| Round 5: terms of the capacity check, first build (independent of the `rev5_capterms` build above; all 780 runs match it exactly) | `rev5_cap.py`, `rev5_cap_analyze.py` | `rev5_cap.jsonl` (720 Table A3 runs + 60 ECMP), `rev5_cap_summary.json`, `rev5_cap_diag.json` |
| Round 5: FlowBender-style baseline vs score without rules and the guarded schemes, paired CIs on drops, throughput and delay (V-D, V-I; existing runs, no new simulation) | `rev5_fb_compare.py` | `rev5_fb_compare.json` |
| Concern 3: mixed-load retraining of the forecaster (M0 / M0′ load 1.0 vs M1 all 8 loads), open-loop forecast AP per load, instrumented load sweep with P1.0 / Pmix protocols, passive oracle at loads 0.2 / 0.25 (V-F, Tables A8, A9; protocol fixed in `results/c3/PROTOCOL.md`) | `c3_common.py`, `c3_gate.py`, `c3_data.py`, `c3_train.py`, `c3_calibrate.py`, `c3_forecast.py`, `c3_load.py`, `c3_analyze.py` | `results/c3/`: `REPORT.md`, `gate.json`, `data.json`, `train_load1.json`, `train_mixed.json`, `calibration.json`, `forecast.json`, `load.jsonl`, `oracle.jsonl`, `summary.json`, `tables.md`, `runtime.json`; checkpoints `checkpoints/c3/` |
| Concern 4 (4th review): closed-loop FCT under reordering models between no penalty and the full penalty (window W = 0, 1, 2, 4, 8, 16 ticks, RACK-like RTT/4 window, dupACK threshold 3; every Table A10 strategy + FlowBender-style; V-G, Table A12; crossover vs guarded score; protocol fixed in `results/c4/PROTOCOL.md`) | `c4_sweep.py`, `c4_analyze.py` (rules in `nf_exp.ClosedLoopEngine`: `reorder_window`, `dupack_threshold`) | `results/c4/`: `REPORT.md`, `runs.jsonl` (2,160 runs), `gate.json`, `summary.json`, `tables.md`, `runtime.json` |
| Concern 4 follow-up: family-clustered 95% CIs (6 families, then 5 seeds within each drawn family; 2,000 draws, seed 42) next to the cell CIs for every closed-loop FCT contrast of Tables A10 and A12, per-family mean-FCT breakdown and leave-one-family-out contrasts (existing `c4/runs.jsonl`, no new simulation; the cell path reproduces `c4/summary.json`, `rev4_c4_summary.json` and `rev4_fb_summary.json` exactly) | `c4_clustered.py` | `results/c4/`: `REPORT_clustered.md`, `clustered.json`, `tables_clustered.md` |
| Round 6: the Table V benchmark rerun with 4,000- and 8,000-packet host-link buffers (V-D, Table A14) | `rev6_hostbuf.py` | `rev6_hostbuf.jsonl`, `rev6_hostbuf_summary.json`, `rev6_hostbuf_tables.md` |
| Load-sweep extensions on unseen seeds 4000-4009: host-link buffers 2,000 / 4,000 / 8,000 packets at loads 0.2 and 0.25 (V-F, Table A7), FlowBender-style across loads (V-I, Table A13), closed-loop FCT across loads without reordering penalty (V-G, Table A11). The 2,000-packet runs equal `rev3_load.jsonl` (gate), and every value in the three tables is reproduced exactly | `rev7_loadext.py` (`run`, `gate`, `analyze`) | `rev7_loadext.jsonl` (2,640 runs), `rev7_loadext_summary.json`, `rev7_loadext_tables.md`, `log_rev7_loadext.txt` |

Round 5 runs in this order: `rev5_capterms.py validation` and `rev5_capterms.py campaign --gate-only`, then
`rev5_capterms_analyze.py gate` (must pass: the ECMP runs and the 180 runs that repeat saved results must equal
them field by field), then `campaign`, `audit`, and `rev5_capterms_analyze.py summary`. The audit is opt-in
(`GuardX(audit=True)`), never changes a decision, and its runs are not used for outcomes or timing. An earlier, separately written build of the same experiment (`rev5_cap.py`) reproduces all 780 runs field for field (`rev5_capterms_external_check.json`).

Statistics: paired bootstrap with seed 42 and 2,000 resamples over (family, traffic seed) pairs;
the clustered variant resamples families first and seeds within families; TOST uses a ±1% of ECMP
total-drop margin with 90% intervals.

## Files

- `scripts/nf_exp.py` – experiment harness: guard with switchable admission rules, telemetry /
  actuation delay, forecast interval, reordering instrumentation, closed-loop transport (retransmission
  with AIMD), Platt-scaled forecaster.
- `scripts/run_exps.py` – experiment groups and the resumable process pool.
- `scripts/paths.py` – folder locations (`NF_ROOT`, optional `NF_WORK`).
- `results/log_*.txt` – console logs of the original runs.
- `figs/` – the three new figures (PNG at 300 dpi and PDF).
