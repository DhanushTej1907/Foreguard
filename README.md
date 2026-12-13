# ForeGuard (formerly NeuralFabric)

**Forecast-driven and model-free capacity-guarded rerouting on a simulated datacenter fabric**

This repository holds the code, trained checkpoints and raw results behind the paper
**"ForeGuard: A Controlled Evaluation of Forecast-Driven and Model-Free Capacity-Guarded Rerouting in Datacenter Fabrics"**
(C.M. Dhanush Teja, Divyank Seervi, Krish, Srishti Agarwal, Ganesh Khekare; Vellore Institute of Technology).

A packet-level k=4 Fat-Tree is simulated under six workload families. A GCN-LSTM forecasts per-link congestion five
ticks ahead, and one capacity-guarded controller is driven either by those forecasts or by model-free signals (the
current congestion score, persistence, random). It is compared with ECMP, reactive rerouting, unguarded forecast-driven
rerouting, a controller with no admission rules, and a FlowBender-style rehash baseline.

> **About the name.** *NeuralFabric* is the name we originally gave this project. It still appears in some code,
> comments and file names. The project is now called ForeGuard. It has no connection to the `neuralfabric` package on PyPI.

**Archive (Zenodo).** The version cited in the paper is `v1.2-revision`, archived at
https://doi.org/10.5281/zenodo.25144738. All versions: https://doi.org/10.5281/zenodo.24248336 (this concept DOI
always resolves to the latest release). Earlier releases: `v1.1-revision` https://doi.org/10.5281/zenodo.24249491
(before the repository cleanup), `v1.0-revision` https://doi.org/10.5281/zenodo.24248337
(missing the raw results for Tables A7, A11 and A13).

---

## What is implemented

The simulator is a controlled, synthetic model. It is not an implementation of RoCEv2, PFC or a production switch.

**Network and simulator**
- k=4 Fat-Tree: 20 switches, 16 hosts, 32 switch-to-switch links, 48 physical links.
- 1-ms tick. Each link carries 500 packets per tick (about 6 Gb/s at 1,500-byte packets) and has a 2,000-packet buffer.
- Full duplex: one FIFO queue per direction of every physical link. Drops are counted separately for fabric links and host links.
- ECMP uses stable SHA-256 flow hashing over equal-cost shortest paths.
- Causal forwarding: a packet moves at most one link per tick. Every benchmark run checks that packets are conserved.

**Forecasters** (each predicts congestion 5 ticks after a 10-tick input window)
- GCN-LSTM: two GCN layers plus one LSTM layer, 17,985 trainable parameters, temperature-scaled on validation data.
- Baselines: LSTM-only, per-link logistic regression, binary persistence and continuous persistence.

**Capacity-guarded rerouting controller**
- A route change is accepted only if the risk drops by at least δ=0.15 and the new path passes a capacity check with
  headroom α=0.9. Other limits: at most M=4 changes per tick, a κ=5-tick cooldown per flow, at most +2 hops,
  at most 3 candidate paths, and predictions no older than 1 tick.
- Alert thresholds were tuned on validation data: 0.851 for the congestion score, 0.75–0.85 for the GCN-LSTM
  and 0.74–0.78 for the LSTM-only model (one value per training seed), and 0.5 for binary persistence.
  The unguarded GNN baseline uses 0.7.

**Experiment harness (`revision/`)**
- Switchable admission rules, telemetry and actuation delay, forecast interval, reordering instrumentation.
- A closed-loop transport variant (loss recovery with AIMD rate control) with optional reordering penalties.
- A FlowBender-style rehash baseline, offered-load sweeps, and host-buffer sweeps.

## Repository layout

| Path | Contents |
|---|---|
| `simulation/` | Fat-Tree topology, traffic generator (six workload families), full-duplex packet engine, telemetry |
| `model/` | GCN-LSTM and baseline forecasters, datasets, grouped splits, training, calibration, metrics |
| `routing/` | ECMP, reactive, unguarded and capacity-guarded rerouting, strategy comparator |
| `dashboard/` | Local FastAPI/WebSocket demo (telemetry, predictions, traffic injection, guarded routing) |
| `research/` | Main benchmark results (`benchmark_results_v4.json`), change-budget sweep (`guard_sweep_v4.json`), forecast-only and evaluation results |
| `checkpoints/` | Trained checkpoints: GCN-LSTM and LSTM-only for three training seeds (`best_model_v3*.pt`), mixed-load models (`c3/`) |
| `tools/` | `make_dataset.py` (rebuild the dataset split), `guard_sweep.py`, `make_paper_assets.py` (figures and tables from the stored results) |
| `paper_assets/` | Generated figures (`fig_*.pdf/png`), `tables.tex`, `KEY_NUMBERS.md` |
| `revision/` | Every experiment added during peer review: scripts, raw results, analyses, figures. **`revision/README.md` maps each section, table and figure of the paper to its script and result file** |
| `tests/` | 105 unit and regression tests |
| `config.py`, `main.py`, `research_benchmark.py` | Configuration, demo and evaluation entry point, full benchmark |
| `requirements-tested.txt` | Exact package versions used for the paper |

## Setup

Python 3.13 or 3.14, CPU only (no GPU needed).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-tested.txt
```

`requirements-tested.txt` pins the versions used for the paper (PyTorch 2.14.1, PyTorch Geometric 2.8.0,
NumPy 2.5.3, NetworkX 3.7, scikit-learn 1.9.1, SciPy 1.18.1). `requirements.txt` gives looser lower bounds. If PyTorch
Geometric is missing, the code falls back to a built-in GCN layer that loads the same checkpoints.

## Quick checks

```bash
python -m unittest discover -s tests -v       # 105 tests, under a minute
python tools/make_dataset.py                  # rebuild data/datasets_v3.pkl (gitignored) and check it against the stored split
python main.py --evaluate                     # evaluate the stored checkpoint, write plots to plots/v3/, short routing demo
python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000   # dashboard at http://127.0.0.1:8000 (single worker)
```

## Reproducing the paper

All routing runs are deterministic. Before any new experiment was added, 156 runs of the stored benchmark were
reproduced exactly on a second machine. Timing results depend on the machine.

**Main benchmark** (Table IV, Table V except the score-without-rules and FlowBender-style rows, Figs. 2, 4, 5, 7 and 9). The stored results are in `research/benchmark_results_v4.json`.
Figures and tables are rebuilt from them with

```bash
python tools/make_paper_assets.py
```

A full rerun (training three seeds of each model, then every routing run) is `python research_benchmark.py`. By
default it overwrites `research/benchmark_results_v4.json` and `checkpoints/best_model_v3.pt`, so pass
`--results-out` and `--checkpoint-out` with new file names to keep the stored ones.

**Revision experiments** (all other tables and figures), from the repository root:

```bash
bash revision/scripts/run_all.sh     # review rounds 1-4: about 1.5-2 h with 2 workers; finished tasks are skipped
```

Later experiments have their own commands:

```bash
# Table A14: Table V rerun with 4,000- and 8,000-packet host-link buffers
python revision/scripts/rev6_hostbuf.py run --workers 2
python revision/scripts/rev6_hostbuf.py gate        # the 2,000-packet runs must equal Table V
python revision/scripts/rev6_hostbuf.py analyze

# Tables A7, A11, A13: load-sweep extensions on unseen seeds 4000-4009
python revision/scripts/rev7_loadext.py run --groups knee,fbload,clload --workers 2
python revision/scripts/rev7_loadext.py gate
python revision/scripts/rev7_loadext.py analyze
```

Table A3 (`rev5_capterms.py`), Tables A8 and A9 (`c3_*.py`) and Table A12 (`c4_*.py`) follow the run orders given in
`revision/README.md`, `revision/results/c3/PROTOCOL.md` and `revision/results/c4/PROTOCOL.md`. Every experiment appends
to a `.jsonl` file and can be resumed; delete a file to recompute it.

## Main results

Benchmark seeds 3000–3009, six workload families. Model-based rows are averaged over three training seeds. The
reference is ECMP unless stated otherwise. Full tables and confidence intervals are in the paper.

| Finding | Result | Paper |
|---|---|---|
| Forecast AP, GCN-LSTM / LSTM-only / logistic regression / continuous persistence | 0.947 / 0.946 / 0.938 / 0.880 | Table IV |
| Onset AP (start of congestion) | 0.18–0.19 for the learned models vs 0.163 for persistence; graph layers added nothing | Table IV |
| Guarded rerouting (GNN, LSTM, persistence, score), total drops | −4.9% to −5.7% (fabric-link drops −20% to −25%; host-link drops rise) | Table V |
| Guarded rerouting, delivered packets per tick | +2.9% to +3.4% | Table V |
| Guarded rerouting with 8,000-packet host buffers, total drops | −6.4% to −7.0% | Table A14 |
| Forecast-driven vs congestion-score signal | Forecasts did not beat the score (benchmark, unseen traffic, delays, loads, mixed-load retraining) | V-C to V-F |
| FlowBender-style rehash, total drops | −10.6% (beats the guard on drops and throughput) | Table V |
| Route changes per run | 38–59 guarded vs 1,039 FlowBender-style and 2,547 with no rules; at least 17× fewer route changes and 24× less reordering than both | Table V, V-G |
| Capacity check removed (score signal) | Route changes 34 → 172, no detected drop effect | Table A3 |
| Random signal under the rules | Same drops as the score, 3.5× more route changes | Table A4 |
| Mean flow completion time, closed loop (30 cells) | About 4% lower than ECMP, and lower than no rules and FlowBender-style, with or without a reordering penalty | Tables A10, A12 |
| Low offered loads (load factor 0.25 and below) | Guard idle or drops up to +3.0%, depending on host-buffer size | Tables A6, A7 |
| Timing | Inference median 2.0–2.9 ms and controller step 2.7–3.4 ms, longer than the 1-ms tick | V-H |

In short: on this benchmark, the admission rules produce most of the benefit, mainly far fewer route changes and less
reordering for a modest drop reduction. Forecasting the congestion did not add to that.

## Limitations

- Simulation only, with 1-ms ticks. There is no PFC, ECN, DCQCN, RoCEv2 transport, RDMA ordering, switch
  programming or real-time control loop. The closed-loop transport is a coarse, batch-level model.
- One topology size (k=4) and synthetic workloads. Several side experiments use a single training seed.
- Measured inference and controller times are longer than the 1-ms tick, so the control loop would not keep up in
  real time at this tick length.

## Citation

If you use this code, please cite the paper and the archived software.

```bibtex
@unpublished{foreguard2026,
  title  = {ForeGuard: A Controlled Evaluation of Forecast-Driven and Model-Free Capacity-Guarded Rerouting in Datacenter Fabrics},
  author = {Dhanush Teja, C. M. and Seervi, Divyank and Krish and Agarwal, Srishti and Khekare, Ganesh},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}

@software{foreguard_code,
  title     = {ForeGuard: code, checkpoints and results for the forecast-guarded rerouting study},
  author    = {Dhanush Teja, C. M. and Seervi, Divyank and Krish and Agarwal, Srishti and Khekare, Ganesh},
  publisher = {Zenodo},
  year      = {2026},
  version   = {v1.2-revision},
  doi       = {10.5281/zenodo.25144738},
  url       = {https://github.com/DhanushTej1907/Foreguard}
}
```

## License

MIT. See `LICENSE`.
