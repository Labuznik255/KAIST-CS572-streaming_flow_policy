# Progress Tracker — Milestones M1–M5

Branch: `m1-m4` (M1–M4 complete; M5 LeRobot Method A implementation, CPU tests, and GPU training/eval wrappers prepared).

## Blockers & Notes

- **LeRobot config & processor**: Synced `policies/streaming_flow/configuration_streaming_flow.py` (`StreamingFlowConfig` & `StreamingFlowV2Config`), added `processor_streaming_flow.py` and `modeling_streaming_flow_v2.py`, and kept standalone CPU fallbacks when `lerobot` is not installed.
- **`docs/results/rk4_baseline.png`**: Already present in the repository; left untouched. No §7.3 RK4 Push-T numbers were generated or invented.
- **GPU execution pending**: Real Push-T / LeRobot GPU training and evaluation (`scripts/train_pusht.sh`, `scripts/eval_pusht.sh`) remain to be run on a CUDA host.
- **CPU Environment**: Created git-ignored local `.venv` (Python 3.13) containing only the 6 permitted packages (`torch`, `numpy`, `scipy`, `matplotlib`, `pytest`, `pyyaml`).

---

## Milestone Checklists

### M1 — Groundwork (`done`)
- [x] `pyproject.toml` with standalone CPU dependencies (`torch`, `numpy`, `scipy`, `matplotlib`, `pyyaml`, `pytest`)
- [x] `policies/streaming_flow/__init__.py` & `policies/streaming_flow/configuration_streaming_flow.py` (`# RECONSTRUCTED — verify against fork`)
- [x] `scripts/install_policy.sh <lerobot_root>` (symlink, idempotent, errors clearly if target missing)
- [x] Baseline bit-for-bit regression fixture captured pre-refactor (`tests/fixtures/baseline_regression.pt`) & test (`tests/test_baseline_regression.py`)
- [x] `policies/streaming_flow/interpolation.py` (LeRobot-free: unchanged `linearly_interpolate_trajectory`, cached-$`M^{-1}`$ `cubic_spline_interpolate_trajectory` supporting `natural` & `not-a-knot`, pure-PyTorch `smooth_trajectory`)
- [x] `policies/streaming_flow/flow_utils.py` (LeRobot-free: generic `ode_step` with `euler`/`rk2`/`rk4`, `sample_cfm_inputs_and_targets`, `sample_pd_cfm_inputs_and_targets`, `HistoryBuffer` helpers)
- [x] Wire `sfp_integrator`, `sfp_method` (`"history"` / `"phase_space"` raising `NotImplementedError`), and state-only fallback (`OBS_STATE` if `OBS_IMAGES` absent) into `modeling_streaming_flow.py`
- [x] `tests/test_interpolation.py` (all SPEC §3.4 checks) passes + baseline regression passes with `torch.equal`

### M2 — Toy Baseline (`done`)
- [x] `toy/datasets.py` (T1 zero-vel S/Ƨ, T1-sin, T2 2D X-crossing, optional T3, jitter helper)
- [x] `toy/models.py` (3×256 MLP, Mish, sinusoidal time embedding dim 64, `scale=100.0`)
- [x] `toy/methods/baseline.py` (1st-order SFP)
- [x] `toy/train.py`, `toy/evaluate.py` (all 6 metrics from SPEC §6.3), `toy/plots.py` (4-panel Fig. 4 style)
- [x] YAML configs in `configs/` (`toy_baseline_t1.yaml`, `toy_baseline_t1_sin.yaml`, `toy_baseline_t2.yaml`)
- [x] Baseline reproduces Fig. 4 (T1 crossing fidelity `0.0013 +/- 0.0009`, clean W1 `0.0645 +/- 0.0237`; T2 crossing fidelity `0.0000 +/- 0.0000`, clean W1 `0.0705 +/- 0.0012` across seeds `[0, 1, 2]`)
- [x] Figures saved to `docs/results/toy_baseline_T1.png`, `docs/results/toy_baseline_T2.png`, and `docs/results/toy_baseline_T1_sin.png`

### M3 — Method B (Phase-Space PD-CFM) on Toy (`done`)
- [x] `toy/methods/phase_space.py` (`sample_pd_cfm_inputs_and_targets`, coupled RK4 via `ode_step`, `sfp_velocity_scale` + `sfp_accel_scale` RMS-floored, §5.5 toy initialization)
- [x] `tests/test_phase_space.py` (all 6 SPEC §5.6 checks) passes on CPU
- [x] 9-config sweep: $`\omega \in \{0.5, 1, 2\} \times 5.0`$ and $`\sigma_u \in \{0.5, 1, 2\} \times \sigma_a \omega`$ (1 seed each; best `omega=10.0, sigma_u=1.60` gave `fid=1.000, w1=0.0236`)
- [x] Best Method B rerun with 3 seeds (`[0, 1, 2]`) on T1, T2, T1-sin (same budget, batch size, LR as M2)
- [x] Acceptance check PASSED: T1 crossing fidelity `1.0000 +/- 0.0000` (W1 `0.0297` = 0.46× baseline); T2 crossing fidelity `1.0000 +/- 0.0000` (W1 `0.0335` = 0.48× baseline)
- [x] Integrator (Euler/RK2/RK4) & jitter ($`\sigma_{\text{jitter}} \in \{0.01, 0.03\}`$, raw vs Savitzky–Golay) ablations completed
- [x] Figures saved to `docs/results/toy_phase_space_T1.png`, `docs/results/toy_phase_space_T2.png`, and `docs/results/toy_phase_space_T1_sin.png`

### M4 — Method A (Dynamic Action History Conditioning) on Toy (`done`)
- [x] `toy/methods/history.py` (lags `dt = 1/(L-1)`, $\sigma_{\text{hist}} = 0.75\sigma_0$, dropout $p=0.1$ `copy_current`, clamping at $t_i < 0$, rolling buffer fixed across 4 RK4 stages, clean buffer at inference)
- [x] `tests/test_history.py` (all toy-applicable SPEC §4.6 checks) passes on CPU
- [x] Variants sweep: $`m \in \{1, 2, 3\} \times \{\text{absolute}, \text{relative}\}`$ on T1 & T2 (best: `m=3, relative`)
- [x] Best Method A rerun with 3 seeds (`[0, 1, 2]`) on T1, T2, T1-sin (same budget, batch size, LR as M2/M3)
- [x] Acceptance check PASSED: T1 crossing fidelity `0.9967 +/- 0.0025` (W1 `0.0645` = 1.00× baseline); T2 crossing fidelity `1.0000 +/- 0.0000` (W1 `0.0500` = 0.71× baseline)
- [x] Jitter ablation comparison (Baseline vs Method A vs Method B raw vs Method B + Savitzky–Golay) saved to `docs/results/toy_jitter_ablation.png`
- [x] Method A figures saved to `docs/results/toy_history_T1.png`, `docs/results/toy_history_T2.png`, and `docs/results/toy_history_T1_sin.png`
- [x] Comparison metrics table saved to `docs/results/toy_comparison.md`

### M5 — Method A in LeRobot (`code + CPU tests done; GPU runs pending`)
- [x] `configuration_streaming_flow.py` (`StreamingFlowConfig` + `StreamingFlowV2Config`), `processor_streaming_flow.py`, and `modeling_streaming_flow_v2.py` synced to LeRobot `0.5.2` API with backward-extended `action_delta_indices`
- [x] `scripts/install_policy.sh` supports both clean directory symlink and non-destructive per-file `--files` install
- [x] `AdaptiveStreamingFlowUnet` (`dynamic` input width + `static` A-6 conditioning, `input_dim` / `history_len`), `compute_loss` (pre-chunk indexing + fallback clamping + future-only pad mask), and `StreamingFlowPolicy` `HistoryBuffer(maxlen=m+1)` carry-over across chunks
- [x] CPU unit & end-to-end tests (`tests/test_history.py`, `tests/test_lerobot_policy.py`) + bit-for-bit baseline regression (`tests/test_baseline_regression.py`) passing (`51 passed, 1 skipped`)
- [x] GPU Push-T training & evaluation wrappers (`scripts/train_pusht.sh`, `scripts/eval_pusht.sh`) syntax-verified and `--dry-run` verified
- [ ] Run Push-T GPU experiments (`baseline`, `A-1`..`A-6`, Euler/RK2/RK4) and fill SPEC §7.3

---

## Final Summary

Full metrics and ablation tables are in `docs/results/toy_comparison.md`. Key highlights (mean ± std over seeds `[0, 1, 2]`):

| Task | Baseline Fidelity / W1 | Method B Fidelity / W1 | Best Method A Fidelity / W1 |
|---|---|---|---|
| T1 | 0.0013 ± 0.0009 / 0.0645 ± 0.0237 | **1.0000 ± 0.0000** / **0.0297 ± 0.0045** | 0.9967 ± 0.0025 / 0.0645 ± 0.0224 |
| T2 | 0.0000 ± 0.0000 / 0.0705 ± 0.0012 | **1.0000 ± 0.0000** / **0.0335 ± 0.0012** | **1.0000 ± 0.0000** / 0.0500 ± 0.0056 |
| T1-sin | 0.0087 ± 0.0081 / **0.0494 ± 0.0167** | 0.9360 ± 0.0113 / 0.1490 ± 0.0024 | **0.9993 ± 0.0009** / 0.0673 ± 0.0086 |

### Rerun Commands

Run all CPU unit tests (33 tests across 4 files):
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
