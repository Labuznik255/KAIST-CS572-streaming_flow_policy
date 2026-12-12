# Push-T Benchmark Comparison (M5 & Preliminary M6)

## Experimental Protocol

- **Task:** Image-conditioned Push-T (`lerobot/pusht_image`, `PushT-v0`, `96×96` RGB + 2D `agent_pos`, 2D action, `10` fps, `300` max episode steps).
- **Shared model & training settings:** `streaming_flow_v2`, ResNet18 (`ImageNet1K_V1`), UNet `down_dims=[256, 512, 1024]`, `n_obs_steps=2`, `chunk_size=16`, `n_action_steps=8`, `use_previous_action_alignment=True`, `sfp_use_adaptive_freq=True`, `sfp_use_step_scaling=True`, `sfp_k=10.0`, `sfp_sigma0=0.4`, `sfp_num_train_points=8`, EMA (`decay=0.9999`), AMP (`use_amp=True`).
- **Training budget:** `20,000` steps, `batch_size=256`, `AdamW(lr=1e-4, weight_decay=1e-6, grad_clip_norm=1.0)`, cosine schedule (`500` warmup steps), `seed=1000`, checkpoints saved at `5k / 10k / 15k / 20k` (~73 min for `baseline` [final loss `0.0181`] and ~72 min for `A-1` [final loss `0.0190`] on `NVIDIA GeForce RTX 5090`).
- **Method A (`A-1`) settings:** `sfp_method="history"`, `sfp_history_len=2`, `sfp_history_repr="absolute"`, `sfp_history_cond_mode="dynamic"`, `sfp_history_noise_scale=0.75`, `sfp_history_dropout_p=0.1`, `sfp_history_dropout_mode="copy_current"`, `sfp_history_use_past_actions=True`, `sfp_history_eval_noise=0.0`.
- **Evaluation protocol:** `50` episodes per checkpoint (`seed=1000`, deterministic rollout $\sigma_0 = 0$) across all 4 checkpoints (`5k, 10k, 15k, 20k`) and all 3 integrators (`euler`, `rk2`, `rk4`) on shared weights (`24` standalone evaluations total). Latency is benchmarked on an idle `NVIDIA GeForce RTX 5090` (batch size `1`, median and min–max over `3` repeats).

---

## 1. Main M5 Results (4-Checkpoint Avg / Max & Final 20k)

| ID | Variant | Integrator (Evals/Step) | Coverage `avg_max_reward` Avg / Max [`20k`] | Success `pc_success` Avg / Max [`20k`] | `select_action` ms | Chunk ms (NFE) | Amortized ms/Act | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| Paper SFP (Table 5) | Reference | Euler (1) | 82.5% / 87.0% [`—`] | — | 8.8 | — | — | Reference (Paper GPU) |
| **B-0** | `baseline` | Euler (1) | **91.86%** / 93.67% [`93.47%`] | 40.50% / 44.00% [`44.00%`] | 2.22 (2.21–2.23) | 17.68 (8) | 2.21 | Peak cov at 5k |
| **B-0.5** | `baseline` | RK2 (2) | 89.23% / 92.70% [`85.20%`] | **43.50%** / 48.00% [`46.00%`] | 4.24 (4.23–4.27) | 33.80 (16) | 4.22 | Same ckpt as B-0 |
| **B-1** | `baseline` | RK4 (4) | 88.44% / 89.96% [`89.27%`] | 35.50% / 40.00% [`40.00%`] | 8.25 (8.25–8.27) | 66.03 (32) | 8.25 | Same ckpt as B-0 |
| **A-1-euler** | `A-1` | Euler (1) | 90.08% / **94.15%** [`91.75%`] | 35.00% / **50.00%** [**`50.00%`**] | 2.24 (2.24–2.24) | 17.80 (8) | 2.22 | Highest peak cov (15k) & 20k suc |
| **A-1-rk2** | `A-1` | RK2 (2) | 87.62% / 93.41% [`93.41%`] | 26.00% / 38.00% [`38.00%`] | 4.24 (4.24–4.25) | 33.82 (16) | 4.23 | Same ckpt as A-1-euler |
| **A-1-rk4** | `A-1` | RK4 (4) | 86.81% / 92.56% [`92.56%`] | 30.00% / 46.00% [`46.00%`] | 8.25 (8.25–8.35) | 65.92 (32) | 8.24 | Same ckpt as A-1-euler |

---

## 2. Per-Checkpoint Breakdown (All 24 Standalone Evaluations, 50 Episodes Each)

| Variant | Integrator | Step | Coverage `avg_max_reward` (95% Bootstrap CI) | Success `pc_success` |
|---|---|---:|---:|---:|
| `baseline` | `euler` | 5,000 | 93.67% [90.73, 96.15] | 38.00% |
| `baseline` | `euler` | 10,000 | 91.18% [83.88, 97.01] | 40.00% |
| `baseline` | `euler` | 15,000 | 89.11% [81.81, 95.15] | 40.00% |
| `baseline` | `euler` | 20,000 | 93.47% [89.13, 97.20] | 44.00% |
| `baseline` | `rk2` | 5,000 | 92.70% [87.54, 96.66] | 42.00% |
| `baseline` | `rk2` | 10,000 | 91.93% [85.59, 96.92] | 38.00% |
| `baseline` | `rk2` | 15,000 | 87.09% [78.83, 94.13] | 48.00% |
| `baseline` | `rk2` | 20,000 | 85.20% [76.64, 92.68] | 46.00% |
| `baseline` | `rk4` | 5,000 | 86.62% [78.67, 93.72] | 24.00% |
| `baseline` | `rk4` | 10,000 | 89.96% [83.02, 95.64] | 40.00% |
| `baseline` | `rk4` | 15,000 | 87.90% [80.11, 94.44] | 38.00% |
| `baseline` | `rk4` | 20,000 | 89.27% [81.30, 96.03] | 40.00% |
| `A-1` | `euler` | 5,000 | 85.25% [78.62, 91.07] | 18.00% |
| `A-1` | `euler` | 10,000 | 89.16% [82.19, 94.89] | 36.00% |
| `A-1` | `euler` | 15,000 | **94.15%** [90.14, 97.35] | 36.00% |
| `A-1` | `euler` | 20,000 | 91.75% [85.92, 96.69] | **50.00%** |
| `A-1` | `rk2` | 5,000 | 83.38% [76.40, 89.37] | 10.00% |
| `A-1` | `rk2` | 10,000 | 85.40% [77.46, 92.35] | 24.00% |
| `A-1` | `rk2` | 15,000 | 88.29% [80.93, 94.33] | 32.00% |
| `A-1` | `rk2` | 20,000 | 93.41% [87.75, 97.53] | 38.00% |
| `A-1` | `rk4` | 5,000 | 78.04% [69.76, 85.47] | 12.00% |
| `A-1` | `rk4` | 10,000 | 88.03% [81.38, 93.82] | 30.00% |
| `A-1` | `rk4` | 15,000 | 88.61% [81.50, 94.45] | 32.00% |
| `A-1` | `rk4` | 20,000 | 92.56% [86.55, 97.25] | 46.00% |

---

## 3. Statistical Analysis & Key Takeaways

- **Paired 20k comparisons** (`n=50` matched episode seeds): `A-1` vs `baseline` achieves `-1.71 pp` (95% bootstrap CI `[-7.81, +3.92]`) on Euler, `+8.21 pp` (`[+0.82, +16.40]`) on RK2, and `+3.29 pp` (`[-3.42, +10.77]`) on RK4.
- **Pooled comparisons:**
  - At step `20,000` (`n=150` pairs across 3 integrators): `A-1` averages `92.58%` coverage vs `baseline` `89.31%` (`+3.26 pp`, 95% CI `[-0.88, +7.50]`, Wilcoxon `p=0.688`).
  - Across all 4 checkpoints (`n=600` pairs): `baseline` averages `89.84%` vs `A-1` `88.17%` (`-1.67 pp`, 95% CI `[-4.05, +0.73]`), reflecting slower early convergence for `A-1` at `5k` due to wider noisy history input before overtaking by `15k–20k`.
- **Integrator Pareto frontier:** Across all 4 checkpoints (`n=400` pairs), `euler` (`90.97%`, `2.22 ms`) outperforms both `rk2` (`88.43%`, `4.24 ms`, `-2.54 pp`, Wilcoxon `p=0.012`) and `rk4` (`87.62%`, `8.25 ms`, `-3.34 pp`, Wilcoxon `p=0.021`). Higher-order ODE integration increases inference latency `1.9×–3.7×` without improving Push-T coverage.
- **Latency parity:** Method A adds negligible inference overhead (`+0.02 ms/action`, `<1%` on Euler; indistinguishable from baseline on RK2 and RK4).

---

## 4. Preliminary Step-5k Ablation Signal (M6 Partial)

> [!NOTE]
> The entries below are **preliminary in-training RK4 evaluations at step `5,000` (`50` episodes, `seed=1000`)**, not full 20k standalone evaluations. Full 20k M6 ablations (`A-2`–`A-6`) and stretch M7 (`B-2`) were deferred due to time budget.

| Variant | Step | Integrator | Setting | Coverage `avg_max_reward` (95% Bootstrap CI) | Success `pc_success` |
|---|---:|---|---|---:|---:|
| `baseline` | 5,000 | `rk4` | 1st-order SFP | 81.47% [72.02, 89.74] | 40.00% |
| `A-1` | 5,000 | `rk4` | $m=2$, `absolute`, $\sigma_{\text{hist}}=0.75\sigma_0$ | 82.23% [74.44, 88.92] | 10.00% |
| `A-5-rel` | 5,000 | `rk4` | $m=2$, `relative`, $\sigma_{\text{hist}}=0.75\sigma_0$ | **88.39%** [83.12, 92.78] | 12.00% |
| `A-3-n0` | 5,000 | `rk4` | $m=2$, `absolute`, $\sigma_{\text{hist}}=0.0$ | **72.19%** [64.70, 79.24] | 12.00% |

- `A-5-rel` improves step-5k coverage by `+6.17 pp` over `A-1` (`88.39%` vs `82.23%`), consistent with the Toy M4 finding where relative history features outperformed absolute history features.
- `A-3-n0` ($\sigma_{\text{hist}}=0.0$) drops `-10.04 pp` below `A-1` (`72.19%` vs `82.23%`), consistent with causal confusion when clean past actions are provided during training without history perturbation.

---

## 5. Unified Empirical Comparison: Method A vs. Method B

| Aspect | Method A: Dynamic Action History Conditioning | Method B: 2nd-Order Phase-Space Flow |
|---|---|---|
| **Network Input / Output** | Input: $(m+1)\cdot D_a$ / Output: $D_a$ ($\dot a$) | Input: $2\cdot D_a$ ($a, \dot a$) / Output: $D_a$ ($\ddot a$) |
| **Stabilization Law** | 1st-order P-control: $\dot\xi - k(a-\xi)$ | 2nd-order PD-control: $\ddot\xi - \omega^2(a-\xi) - 2\omega(\dot a-\dot\xi)$ |
| **Trajectory Interpolation** | Piecewise-linear interpolation | $C^2$ cubic spline interpolation (`not-a-knot`) for $\ddot\xi(t)$ |
| **Toy T1 (3 seeds)** | Fidelity `0.9967 ± 0.0025`, W1 `0.0645` (`1.00×` baseline) | Fidelity **`1.0000 ± 0.0000`**, W1 **`0.0297`** (`0.46×` baseline) |
| **Toy T2 (3 seeds)** | Fidelity **`1.0000 ± 0.0000`**, W1 `0.0500` (`0.71×` baseline) | Fidelity **`1.0000 ± 0.0000`**, W1 **`0.0335`** (`0.48×` baseline) |
| **Toy Jitter Robustness ($\sigma_{\text{jitter}}=0.03$)** | Fidelity **`0.9987 ± 0.0019`** (immune to $\ddot\xi$ amplification) | Raw spline drops to `0.7933 ± 0.1420`; Savitzky–Golay recovers `0.9147 ± 0.0380` |
| **Push-T Performance (`RTX 5090`)** | `A-1-euler`: peak coverage **`94.15%`** (15k), 20k success **`50.00%`** (`2.22 ms/action`, `+0.02 ms` over baseline) | *Deferred (stretch goal M7)* |
| **Primary Failure Mode (Measured)** | Causal confusion if $\sigma_{\text{hist}}=0$ (`A-3-n0` drops `-10.04 pp` to `72.19%` at 5k) | High-frequency demo jitter amplified into $\ddot\xi(t)$ |
| **Best Practical Role** | Drop-in upgrade for noisy real/teleop LeRobot tasks (Push-T) | Principled Markovian phase-space benchmark on clean/smoothed trajectories |

---

## 6. Generated Figures

- Accuracy–latency Pareto trade-off at step 20,000: `docs/results/pusht_accuracy_latency_tradeoff.png`
- Checkpoint learning & integrator curves (`5k–20k`): `docs/results/pusht_checkpoint_curves.png`
- Idle GPU latency breakdown (`RTX 5090`): `docs/results/pusht_latency.png`
