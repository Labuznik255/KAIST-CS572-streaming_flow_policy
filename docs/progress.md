# Progress Tracker — Milestones M1–M8

Branch: `main` (M1–M5 and M8 complete; M6 partial with preliminary 5k signal; M7 stretch deferred).

## Notes

- **LeRobot config & processor**: Synced `policies/streaming_flow/configuration_streaming_flow.py` (`StreamingFlowConfig` & `StreamingFlowV2Config`), added `processor_streaming_flow.py` and `modeling_streaming_flow_v2.py`, and kept standalone CPU fallbacks when `lerobot` is not installed.
- **`docs/results/rk4_baseline.png`**: Already present in the repository; left untouched. No `Initial Euler` / `Initial RK4` rows in SPEC §7.3 were altered.
- **Push-T GPU results (M5)**: Completed on `NVIDIA GeForce RTX 5090` (`20,000` steps, `batch_size=256`, `lr=1e-4`, `seed=1000`, `50` eval episodes per checkpoint across `5k/10k/15k/20k` and `euler/rk2/rk4`, plus idle GPU latency benchmark). Results and figures are in `docs/results/pusht_comparison.md`.
- **M6 / M7 scope**: Preliminary in-training step-5k RK4 signals exist for `A-5-rel` (`88.39%` coverage) and `A-3-n0` (`72.19%` coverage); full 20k M6 ablations (`A-2`–`A-6`) and stretch goal M7 (`B-2`) were deferred due to time budget.
- **CPU Environment**: Local `.venv` (Python 3.13) containing only the 6 permitted packages (`torch`, `numpy`, `scipy`, `matplotlib`, `pytest`, `pyyaml`).

---

## Milestone Checklists

### M1 — Groundwork (`done`)
- [x] `pyproject.toml` with standalone CPU dependencies (`torch`, `numpy`, `scipy`, `matplotlib`, `pyyaml`, `pytest`)
- [x] `policies/streaming_flow/__init__.py` & `policies/streaming_flow/configuration_streaming_flow.py`
- [x] `scripts/install_policy.sh <lerobot_root>` (symlink or `--files`, idempotent, errors clearly if target missing)
- [x] Baseline bit-for-bit regression fixture captured pre-refactor (`tests/fixtures/baseline_regression.pt`) & test (`tests/test_baseline_regression.py`)
- [x] `policies/streaming_flow/interpolation.py` (LeRobot-free: unchanged `linearly_interpolate_trajectory`, cached-$`M^{-1}`$ `cubic_spline_interpolate_trajectory` supporting `natural` & `not-a-knot`, pure-PyTorch `smooth_trajectory`)
- [x] `policies/streaming_flow/flow_utils.py` (LeRobot-free: generic `ode_step` with `euler`/`rk2`/`rk4`, `sample_cfm_inputs_and_targets`, `sample_pd_cfm_inputs_and_targets`, `HistoryBuffer` helpers)
- [x] Wire `sfp_integrator`, `sfp_method`, and state-only fallback (`OBS_STATE` if `OBS_IMAGES` absent) into `modeling_streaming_flow.py`
- [x] `tests/test_interpolation.py` (all SPEC §3.4 checks) passes + baseline regression passes with `torch.equal`

### M2 — Toy Baseline (`done`)
- [x] `toy/datasets.py` (T1 zero-vel S/Ƨ, T1-sin, T2 2D X-crossing, optional T3, jitter helper)
- [x] `toy/models.py` (3×256 MLP, Mish, sinusoidal time embedding dim 64, `scale=100.0`)
- [x] `toy/methods/baseline.py` (1st-order SFP)
- [x] `toy/train.py`, `toy/evaluate.py` (all 6 metrics from SPEC §6.3), `toy/plots.py` (4-panel Fig. 4 style)
- [x] YAML configs in `configs/` (`toy_baseline_t1.yaml`, `toy_baseline_t1_sin.yaml`, `toy_baseline_t2.yaml`)
- [x] Baseline reproduces Fig. 4 (T1 crossing fidelity `0.0013 ± 0.0009`, clean W1 `0.0645 ± 0.0237`; T2 crossing fidelity `0.0000 ± 0.0000`, clean W1 `0.0705 ± 0.0012` across seeds `[0, 1, 2]`)
- [x] Figures saved to `docs/results/toy_baseline_T1.png`, `docs/results/toy_baseline_T2.png`, and `docs/results/toy_baseline_T1_sin.png`

### M3 — Method B (Phase-Space PD-CFM) on Toy (`done`)
- [x] `toy/methods/phase_space.py` (`sample_pd_cfm_inputs_and_targets`, coupled RK4 via `ode_step`, `sfp_velocity_scale` + `sfp_accel_scale` RMS-floored, §5.5 toy initialization)
- [x] `tests/test_phase_space.py` (all 6 SPEC §5.6 checks) passes on CPU
- [x] 9-config sweep: $`\omega \in \{0.5, 1, 2\} \times 5.0`$ and $`\sigma_u \in \{0.5, 1, 2\} \times \sigma_a \omega`$ (1 seed each; best `omega=10.0, sigma_u=1.60` gave `fid=1.000, w1=0.0236`)
- [x] Best Method B rerun with 3 seeds (`[0, 1, 2]`) on T1, T2, T1-sin (same budget, batch size, LR as M2)
- [x] Acceptance check PASSED: T1 crossing fidelity `1.0000 ± 0.0000` (W1 `0.0297` = 0.46× baseline); T2 crossing fidelity `1.0000 ± 0.0000` (W1 `0.0335` = 0.48× baseline)
- [x] Integrator (Euler/RK2/RK4) & jitter ($`\sigma_{\text{jitter}} \in \{0.01, 0.03\}`$, raw vs Savitzky–Golay) ablations completed
- [x] Figures saved to `docs/results/toy_phase_space_T1.png`, `docs/results/toy_phase_space_T2.png`, and `docs/results/toy_phase_space_T1_sin.png`

### M4 — Method A (Dynamic Action History Conditioning) on Toy (`done`)
- [x] `toy/methods/history.py` (lags `dt = 1/(L-1)`, $\sigma_{\text{hist}} = 0.75\sigma_0$, dropout $p=0.1$ `copy_current`, clamping at $t_i < 0$, rolling buffer fixed across 4 RK4 stages, clean buffer at inference)
- [x] `tests/test_history.py` (all toy-applicable SPEC §4.6 checks) passes on CPU
- [x] Variants sweep: $`m \in \{1, 2, 3\} \times \{\text{absolute}, \text{relative}\}`$ on T1 & T2 (best: `m=3, relative`)
- [x] Best Method A rerun with 3 seeds (`[0, 1, 2]`) on T1, T2, T1-sin (same budget, batch size, LR as M2/M3)
- [x] Acceptance check PASSED: T1 crossing fidelity `0.9967 ± 0.0025` (W1 `0.0645` = 1.00× baseline); T2 crossing fidelity `1.0000 ± 0.0000` (W1 `0.0500` = 0.71× baseline)
- [x] Jitter ablation comparison (Baseline vs Method A vs Method B raw vs Method B + Savitzky–Golay) saved to `docs/results/toy_jitter_ablation.png`
- [x] Method A figures saved to `docs/results/toy_history_T1.png`, `docs/results/toy_history_T2.png`, and `docs/results/toy_history_T1_sin.png`
- [x] Comparison metrics table saved to `docs/results/toy_comparison.md`

### M5 — Method A in LeRobot & Push-T Evaluation (`done`)
- [x] `configuration_streaming_flow.py` (`StreamingFlowConfig` + `StreamingFlowV2Config`), `processor_streaming_flow.py`, and `modeling_streaming_flow_v2.py` synced to LeRobot `0.5.2` API with backward-extended `action_delta_indices`
- [x] `scripts/install_policy.sh` supports both clean directory symlink and non-destructive per-file `--files` install
- [x] `AdaptiveStreamingFlowUnet` (`dynamic` input width + `static` A-6 conditioning, `input_dim` / `history_len`), `compute_loss` (pre-chunk indexing + fallback clamping + future-only pad mask), and `StreamingFlowPolicy` `HistoryBuffer(maxlen=m+1)` carry-over across chunks
- [x] CPU unit & end-to-end tests (`tests/test_history.py`, `tests/test_lerobot_policy.py`) + bit-for-bit baseline regression (`tests/test_baseline_regression.py`) passing
- [x] Push-T GPU training & evaluation completed (`baseline` & `A-1`, `20k` steps, `5k/10k/15k/20k` × `euler/rk2/rk4`, `50` eps/eval, `RTX 5090` latency benchmark)

### M6 — LeRobot Push-T Ablations (`partial — preliminary 5k signal; full 20k runs deferred`)
- [x] Preliminary step-5k in-training RK4 evals recorded for `A-5-rel` (`88.39%` coverage) and `A-3-n0` (`72.19%` coverage, showing causal confusion drop vs `A-1` `82.23%`)
- [ ] Full 20k ablations (`A-2`–`A-6`) deferred due to time budget

### M7 — Method B in LeRobot (`deferred (stretch)`)
- [ ] Push-T `B-2` stretch goal deferred due to time budget

### M8 — Final Write-up & Results Integration (`done`)
- [x] Push-T comparison report saved to `docs/results/pusht_comparison.md` (with `avg_max_reward`, `pc_success`, latency, statistical tests, and unified Method A vs Method B comparison)
- [x] Push-T figures saved to `docs/results/pusht_accuracy_latency_tradeoff.png`, `docs/results/pusht_checkpoint_curves.png`, and `docs/results/pusht_latency.png`
- [x] `SPEC.md` §7.3, `docs/progress.md`, and `README.md` updated with measured results

---

## Final Summary

### Toy Benchmark (`docs/results/toy_comparison.md`, 3 seeds `[0, 1, 2]`)

| Task | Baseline Fidelity / W1 | Method B Fidelity / W1 | Best Method A Fidelity / W1 |
|---|---|---|---|
| T1 | 0.0013 ± 0.0009 / 0.0645 ± 0.0237 | **1.0000 ± 0.0000** / **0.0297 ± 0.0045** | 0.9967 ± 0.0025 / 0.0645 ± 0.0224 |
| T2 | 0.0000 ± 0.0000 / 0.0705 ± 0.0012 | **1.0000 ± 0.0000** / **0.0335 ± 0.0012** | **1.0000 ± 0.0000** / 0.0500 ± 0.0056 |
| T1-sin | 0.0087 ± 0.0081 / **0.0494 ± 0.0167** | 0.9360 ± 0.0113 / 0.1490 ± 0.0024 | **0.9993 ± 0.0009** / 0.0673 ± 0.0086 |

### Push-T Benchmark (`docs/results/pusht_comparison.md`, RTX 5090, 50 eps/ckpt, `5k–20k`)

| ID | Integrator (Evals/Step) | Coverage `avg_max_reward` Avg / Max [`20k`] | Success `pc_success` Avg / Max [`20k`] | Amortized ms/Act |
|---|---|---:|---:|---:|
| B-0 (`baseline`) | Euler (1) | **91.86%** / 93.67% [`93.47%`] | 40.50% / 44.00% [`44.00%`] | 2.21 |
| B-0.5 (`baseline`) | RK2 (2) | 89.23% / 92.70% [`85.20%`] | **43.50%** / 48.00% [`46.00%`] | 4.22 |
| B-1 (`baseline`) | RK4 (4) | 88.44% / 89.96% [`89.27%`] | 35.50% / 40.00% [`40.00%`] | 8.25 |
| A-1-euler | Euler (1) | 90.08% / **94.15%** [`91.75%`] | 35.00% / **50.00%** [**`50.00%`**] | 2.22 |
| A-1-rk2 | RK2 (2) | 87.62% / 93.41% [`93.41%`] | 26.00% / 38.00% [`38.00%`] | 4.23 |
| A-1-rk4 | RK4 (4) | 86.81% / 92.56% [`92.56%`] | 30.00% / 46.00% [`46.00%`] | 8.24 |

### Rerun Commands

Run all CPU unit tests (`51 passed, 1 skipped` in standalone `.venv` without `lerobot`):
```bash
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/pytest
```

Re-run the 3-seed toy experiments:
```bash
# Baseline (M2)
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_baseline_t1.yaml --seeds 0 1 2 --plot-out docs/results/toy_baseline_T1.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_baseline_t2.yaml --seeds 0 1 2 --plot-out docs/results/toy_baseline_T2.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_baseline_t1_sin.yaml --seeds 0 1 2 --plot-out docs/results/toy_baseline_T1_sin.png

# Method B — Phase-Space PD-CFM (M3)
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_phase_space_t1.yaml --seeds 0 1 2 --plot-out docs/results/toy_phase_space_T1.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_phase_space_t2.yaml --seeds 0 1 2 --plot-out docs/results/toy_phase_space_T2.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_phase_space_t1_sin.yaml --seeds 0 1 2 --plot-out docs/results/toy_phase_space_T1_sin.png

# Method A — Dynamic History Conditioning (M4)
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_history_t1.yaml --seeds 0 1 2 --plot-out docs/results/toy_history_T1.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_history_t2.yaml --seeds 0 1 2 --plot-out docs/results/toy_history_T2.png
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m toy.train --config configs/toy_history_t1_sin.yaml --seeds 0 1 2 --plot-out docs/results/toy_history_T1_sin.png
```
