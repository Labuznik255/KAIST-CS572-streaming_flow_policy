# SPEC — Resolving Trajectory Crossings in Streaming Flow Policy

KAIST CS572 (Intelligent Robotics) course project. Base paper: *Streaming Flow Policy* (Jiang et al., CoRL 2025), `docs/paper/streaming_flow_policy.pdf`. Method design source: `docs/improvement_method_overview.md`. This spec turns that document into concrete, bug-free deliverables. Where the two disagree on engineering details (such as rolling-buffer off-by-one handling or toy initialization), this spec documents the fix and rationale explicitly.

---

## 0. Problem statement

Standard SFP integrates a first-order ODE in action space:

$$\dot a(t) = v_\theta(a(t), t \mid h)$$

During an open-loop chunk the history $h$ is frozen, so the field depends only on $(a, t)$. By Picard–Lindelöf, integral curves of a smooth first-order ODE cannot cross at the same $`(a^*, t^*)`$. When two demos intersect (paper §9.1, Fig. 4: "S" and "Ƨ" crossing at $t=0.5$), the learned flow still matches the per-timestep marginals, but it merges or deflects the branches. The result is invalid compositions ("Ɛ" and "3", 0% crossing fidelity). Even the paper's own latent-variable extension in Appendix C (Fig. 5) only recovers 4 modes ("S", "Ƨ", "Ɛ", "3" — 50% crossing fidelity).

**Goal:** lift the dynamics into an augmented state space where crossing demos become geometrically disjoint, using two methods:

| | Method A — Dynamic Action History Conditioning | Method B — 2nd-Order Phase-Space Flow |
|---|---|---|
| Augmented state | $(a(t), a(t-\Delta t), \dots, a(t-m\Delta t))$ | $(a(t), u(t)=\dot a(t))$ |
| Network output | $\dot a$ ($D_a$) | $\ddot a$ ($D_a$) |
| Stabilization | P-control $\dot\xi - k(a-\xi)$ | PD-control $\ddot\xi - \omega^2(a-\xi) - 2\omega(u-\dot\xi)$ |
| Interpolation | existing piecewise-linear | **$C^2$ cubic spline (mandatory)** |
| Primary benchmark | LeRobot Push-T (GPU) | 1D/2D Toy (CPU) |

Planned pairing (overview, last section): **Method B on the clean Toy benchmark**, **Method A on the noisy LeRobot benchmark**. Both methods are also run on the Toy benchmark so Baseline, Method A, and Method B can be compared directly.

---

## 1. Current state (already done)

| Item | Location | Status |
|---|---|---|
| Paper | `docs/paper/streaming_flow_policy.pdf` | ✅ |
| Method design doc | `docs/improvement_method_overview.md` | ✅ |
| LeRobot SFP policy with **RK4** integration (replaces Euler) | `policies/streaming_flow/modeling_streaming_flow.py` | ✅ |
| Initial Euler vs. RK4 results image | `docs/results/rk4_baseline.png` | ✅ (Euler: 76% / 10 ms; RK4: 80% / 38 ms on same model — see §7.3) |
| `configuration_streaming_flow.py` (`StreamingFlowConfig`) + processor/factory files | `policies/streaming_flow/` | ❌ **Missing.** Copy from the LeRobot fork (see §2.1) |

What the existing RK4 model (`policies/streaming_flow/modeling_streaming_flow.py`) already does:
- `StreamingFlowModel.integrate_actions`: classical RK4 (4 velocity evaluations per step, `n_action_steps` steps, `dt = _integration_dt()`). `normalized_cond` is computed **once**, before the loop.
- `compute_loss`: plain CFM with `linearly_interpolate_trajectory` and `sample_cfm_inputs_and_targets`, i.e. $e_0=\sigma_0 e^{-kt}\epsilon$ and $v_{\text{target}} = \dot\xi - k e_0$. Uses `sfp_num_train_points` time samples per demo.
- `AdaptiveStreamingFlowUnet`: input channels `all_dims[0] = action_dim`, output `action_dim`. FiLM conditioning on `[time_emb, freq_emb, global_cond]`, plus adaptive frequency (`GranularityPredictor`) and `StepScalingLayer`.
- `StreamingFlowPolicy`: carries a single `_prev_action_state` across chunks (the last *executed* action), serves actions through `select_action` / `predict_action_chunk`, and maintains an EMA copy (`ema_model`).

> **Note to record in M1:** Document the exact baseline config (`sfp_use_adaptive_freq`, `sfp_use_step_scaling`, `use_previous_action_alignment`, `chunk_size`, `n_action_steps`, `sfp_k`, `sfp_sigma0`), the GPU hardware used for the 10 ms / 38 ms latency benchmark, and whether the 76% / 80% numbers in `docs/results/rk4_baseline.png` are `pc_success` (binary success rate) or `avg_max_reward` (Push-T coverage score).

---

## 2. Repository layout (target)

```
.
├── README.md                         # project overview + quickstart
├── SPEC.md                           # this file
├── pyproject.toml                    # standalone CPU deps for toy/ & tests/ (torch, numpy, scipy, matplotlib, pyyaml, pytest)
├── docs/
│   ├── paper/streaming_flow_policy.pdf
│   ├── improvement_method_overview.md
│   └── results/                      # rk4_baseline.png + toy & Push-T figures/tables
├── policies/
│   └── streaming_flow/               # drop-in for lerobot/src/lerobot/policies/streaming_flow/
│       ├── __init__.py
│       ├── configuration_streaming_flow.py
│       ├── processor_streaming_flow.py  # if present in LeRobot fork (§2.1)
│       ├── interpolation.py             # LeRobot-free: linear + cubic-spline + Savitzky–Golay smoothing
│       ├── flow_utils.py                # LeRobot-free: CFM/PD-CFM samplers, Euler/RK2/RK4 steppers, history buffer helpers
│       └── modeling_streaming_flow.py   # LeRobot policy: baseline + Method A (+ optional Method B)
├── toy/                              # standalone CPU toy benchmark (pure PyTorch, no LeRobot)
│   ├── datasets.py                   # T1 (zero-vel S/Ƨ), T1-sin (Fig. 4), T2 (2D X), optional T3 + jitter
│   ├── models.py                     # shared MLP velocity/acceleration backbone
│   ├── methods/
│   │   ├── baseline.py               # 1st-order SFP (reproduces paper Fig. 4)
│   │   ├── history.py                # Method A
│   │   └── phase_space.py            # Method B
│   ├── train.py
│   ├── evaluate.py                   # metrics (§6.3)
│   └── plots.py                      # Fig.-4-style panels
├── scripts/
│   ├── install_policy.sh             # symlink/copy policies/streaming_flow into a LeRobot checkout
│   ├── train_pusht.sh                # LeRobot training wrappers per variant
│   └── eval_pusht.sh
├── configs/                          # experiment configs (toy YAML, LeRobot CLI overrides)
└── tests/
    ├── test_interpolation.py         # runs on plain CPU PyTorch (no LeRobot)
    ├── test_phase_space.py           # runs on plain CPU PyTorch (no LeRobot)
    ├── test_history.py               # core math/buffer tests on CPU; LeRobot policy tests gated via importorskip
    └── test_lerobot_policy.py        # optional end-to-end StreamingFlowPolicy checks (pytest.importorskip("lerobot"))
```

### 2.1 LeRobot integration & codebase constraints

- `modeling_streaming_flow.py` uses relative imports (`..pretrained`, `..utils`, `.configuration_streaming_flow`) and `lerobot.utils.constants`. It **must** live at `lerobot/src/lerobot/policies/streaming_flow/`.
- **Keep core math LeRobot-free:** `interpolation.py` and `flow_utils.py` must import **only** standard library + PyTorch (no `lerobot` or relative `..` imports). Both `modeling_streaming_flow.py` and `toy/` / `tests/` can import them directly without a LeRobot install.
- `scripts/install_policy.sh <lerobot_root>` symlinks `policies/streaming_flow/` into `<lerobot_root>/src/lerobot/policies/streaming_flow`. Verify the policy is registered in LeRobot's policy factory (`factory.py`) and copy `processor_streaming_flow.py` (if used by the LeRobot fork—`modeling_streaming_flow.py` lines 173 & 386 rely on LeRobot's output unnormalization processor).
- Copy `configuration_streaming_flow.py` from the fork. At minimum it must implement `PreTrainedConfig` (`observation_delta_indices`, `action_delta_indices`, optimizer/scheduler presets, `validate_features()`) and define every field the model reads: `action_feature, action_normalization_mode, chunk_size, compile_mode, compile_model, crop_is_random, crop_shape, do_mask_loss_for_padding, down_dims, effective_execution_horizon, ema_decay, ema_min_decay, ema_update_after_step, embedding_dim, freeze_vision_encoder, frequency_embedding_scale, image_dropout, image_feature_dim, image_features, kernel_size, n_action_steps, n_groups, n_obs_steps, normalization_mapping, pretrained_backbone_weights, resize_shape, robot_state_feature, rollout_initial_action, rollout_initial_action_mode, sfp_clamp_freq_during_eval, sfp_clamp_freq_during_training, sfp_freq_max, sfp_freq_min, sfp_freq_reg_weight, sfp_k, sfp_sigma0, sfp_use_adaptive_freq, sfp_use_imagenet_visual_norm, timestep_embedding_scale, updownsample_type, use_ema, use_group_norm, use_previous_action_alignment, use_separate_rgb_encoder_per_camera, vision_backbone`, plus optional `sfp_num_train_points` (default 4) and `sfp_use_step_scaling` (default True).
- **State-only fallback fix:** Currently `_initial_rollout_action` and `_initial_action` in `modeling_streaming_flow.py` hard-index `batch[OBS_IMAGES]`. Update both to infer `(batch_size, device, dtype)` from `OBS_IMAGES` if present else `OBS_STATE`, so optional state-only Push-T / RoboMimic runs work cleanly.
- **EMA constraint:** `StreamingFlowPolicy.update()` only syncs `velocity_model` (params + buffers) and `rgb_encoder` into `ema_model`. Any new learnable layers or normalization buffers added for Method A or B **must** live inside `velocity_model` (or explicitly be synced in `update()`), otherwise EMA silently skips them.

---

## 3. Shared groundwork (do first)

### 3.1 Integrator switch (`flow_utils.py`)
- Add `sfp_integrator: Literal["euler", "rk2", "rk4"] = "rk4"` so Euler (1 eval/step), RK2/Heun (2 evals/step), and RK4 (4 evals/step) come from the same codebase and map the full accuracy–latency Pareto frontier.
  - **Euler:** $`x_{n+1} = x_n + \Delta t\, k_1`$
  - **RK2 (Heun / explicit trapezoid):** $k_1 = f(x_n, t_n)$, $`k_2 = f(x_n + \Delta t\, k_1, t_n + \Delta t)`$, $x_{n+1} = x_n + \frac{\Delta t}{2}(k_1 + k_2)$
  - **RK4:** classical 4-stage Runge–Kutta.
- Implement a single generic helper `ode_step(state, t, dt, deriv, integrator) -> (next_state, k1)` supporting either a single `Tensor` (baseline, Method A with fixed buffer) or a `tuple[Tensor, Tensor]` (Method B state $`(a, u)`$). Returning `k1` preserves `info["first_velocity_mean_abs"]` on `step_idx == 0`.

### 3.2 Method selector
- Add `sfp_method: Literal["baseline", "history", "phase_space"] = "baseline"`.
- `baseline` must reproduce the current RK4 model **bit-for-bit**: identical parameter names and shapes, so existing checkpoints load unchanged.
- Validation in `validate_features()`:
  - `baseline`: ignores history/PD fields (effective `history_len = 0`).
  - `history`: `sfp_history_len >= 0` (`0` behaves identically to `baseline` for unit-test parity).
  - `phase_space`: requires `chunk_size >= 4` (needed for `not-a-knot` cubic splines).

### 3.3 Interpolation module (`interpolation.py`)
- Move `linearly_interpolate_trajectory(actions, time) -> (xi, dxi)` here unchanged. Supports `time` of shape `(B,)` or `(B, Q)`.
- Add `cubic_spline_interpolate_trajectory(actions, time, bc_type="not-a-knot") -> (xi, dxi, ddxi)` (see §5.3):
  - Uniform knots $t_j = j/(L-1)$ on $[0, 1]$.
  - Because the spline linear system matrix $M \in \mathbb{R}^{L \times L}$ depends **only on `(L, bc_type)`**, precompute and cache $M^{-1}$ per `(L, bc_type)` (on device/dtype), turning batched spline fitting into a single matrix multiply (`torch.compile`-friendly, no per-step linear solve).
- Add pure-PyTorch `smooth_trajectory(actions, method="none"|"savgol", window=5, polyorder=2)` using a precomputed 1D Savitzky–Golay convolution kernel (edge-replicated padding) so it runs natively on GPU batches without CPU/SciPy roundtrips.

### 3.4 Tests (`tests/test_interpolation.py`)
- Linear interp matches knots and piecewise slopes.
- Cubic spline (`not-a-knot` and `natural`) matches knots, matches `scipy.interpolate.CubicSpline` to float32 tolerance, is $C^2$ continuous across knots, and reproduces cubic polynomials exactly.
- Batched shapes `(B,)` and `(B, Q)` match elementwise.
- `smooth_trajectory("savgol")` preserves quadratic polynomials exactly and reduces high-frequency jitter.

---

## 4. Method A — Dynamic Action History Conditioning

### 4.1 Formulation
Condition the velocity network on a sliding window of the $m$ most recent actions (default $m=2$):

```math
H_a(t) = [a(t-\Delta t),\, a(t-2\Delta t),\, \dots,\, a(t-m\Delta t)] \in \mathcal A^m
```

$$\frac{da}{dt} = v_\theta(a(t), H_a(t), t \mid h)$$

Optional representation: relative displacements $\Delta a_i(t) = a(t) - a(t-i\Delta t)$, used instead of or alongside raw past coordinates.

### 4.2 Config fields (`StreamingFlowConfig`)

| Field | Type / default | Meaning |
|---|---|---|
| `sfp_history_len` | `int = 2` | $m$. `0` ⇒ identical to baseline |
| `sfp_history_dt` | `float \| None = None` | $\Delta t$ for lags. **`None` ⇒ use `_integration_dt()`**, so training lags match inference buffer spacing |
| `sfp_history_repr` | `"absolute" \| "relative" \| "both" = "absolute"` | raw $a(t-i\Delta t)$, $\Delta a_i$, or both |
| `sfp_history_cond_mode` | `"dynamic" \| "static" = "dynamic"` | `"dynamic"` = channel concat into UNet input (default); `"static"` = concat into `global_cond` for Ablation A-6 |
| `sfp_history_noise_scale` | `float = 0.75` | $\sigma_{\text{hist}} = \text{scale}\cdot\sigma_0$, swept over $`\{0, 0.5, 0.75, 1.0\}`$ |
| `sfp_history_noise_decay` | `bool = False` | if `True`, scale history noise by $e^{-k t_i}$ to match the tube decay (ablation if constant $\sigma_{\text{hist}}$ drowns out `relative` deltas at high $k$) |
| `sfp_history_dropout_p` | `float = 0.1` | $p_{\text{drop}} \in [0.1, 0.2]$ |
| `sfp_history_dropout_mode` | `"copy_current" \| "zeros" = "copy_current"` | replacement on dropout (see order of operations in §4.3) |
| `sfp_history_use_past_actions` | `bool = True` | extend `action_delta_indices` by $m$ steps backward so training uses real pre-chunk actions for $t - i\Delta t < 0$ |
| `sfp_history_eval_noise` | `float = 0.0` | clean buffer at inference by default (consistent with paper's deterministic $\sigma_0=0$) |

### 4.3 Training (`compute_loss`, `sfp_method == "history"`)

**Pre-chunk past actions (resolving train/inference alignment):**
- In LeRobot, when `sfp_method == "history"` and `sfp_history_use_past_actions=True` and `sfp_history_len > 0`:
  - Extend `StreamingFlowConfig.action_delta_indices` backward by `m = sfp_history_len` steps (i.e. prepend `m` earlier indices before the existing start index).
  - `start_idx` shifts by `+m` so `trajectory = batch[ACTION][:, start_idx:, :]` still has length `chunk_size` and `_integration_dt()` is **unchanged**.
  - `batch[ACTION]` now covers time $`t \in [-m\Delta t,\, 1]`$ uniformly at spacing $\Delta t$ = `_integration_dt()`.
  - At episode start, LeRobot's dataset already repeats the first action for negative delta indices (`action_is_pad=True` on those pre-chunk slots), which **naturally matches** episode-start left-padding at inference! Therefore, compute the padding loss mask `valid_mask` only on the future slice `batch["action_is_pad"][:, start_idx:]` (do **not** drop episode-start chunks because pre-chunk indices are padded).
- When pre-chunk actions are unavailable (e.g. `sfp_history_use_past_actions=False` or standalone single-chunk Toy dataset), fall back cleanly to clamping $t_i = \max(0, t - i\Delta t)$ on `trajectory`.

**Per-sample training steps** for each demo $\xi:[0,1]\to\mathcal A$ and each sampled $t \sim \mathcal U[0.001, 1.0]$ (`sfp_num_train_points` samples):

1. **Current state and target velocity:** `linearly_interpolate_trajectory(trajectory, time)` gives $\xi(t), \dot\xi(t)$. Call `sample_cfm_inputs_and_targets`:
   $$e_0 = \sigma_0 e^{-kt}\epsilon_0,\quad \epsilon_0\sim\mathcal N(0,I),\qquad a_{\text{noised}}(t) = \xi(t)+e_0,\qquad v_{\text{target}}(t) = \dot\xi(t) - k e_0$$
2. **Historical points:** For $i = 1, \dots, m$, evaluate at $t_i = t - i\Delta t$:
   - If pre-chunk actions are present in `batch[ACTION]`: map $t_i \in [-m\Delta t, 1]$ to normalized index $(t_i + m\Delta t) / (1 + m\Delta t) \in [0, 1]$ and interpolate over `batch[ACTION]`.
   - Otherwise: clamp $t_i = \max(0, t - i\Delta t)$ and interpolate over `trajectory`.
3. **History noise, representation, and dropout (prevent causal confusion):** Never feed noise-free history.
   - Noise: $\tilde a_i = \xi(t_i) + \sigma_{\text{eff}}(t_i)\epsilon_i$, $\epsilon_i\sim\mathcal N(0,I)$ independent per $i$, where $\sigma_{\text{eff}}(t_i) = \sigma_{\text{hist}} e^{-k \max(0, t_i)}$ if `sfp_history_noise_decay` else $\sigma_{\text{hist}} = \text{scale}\cdot\sigma_0$. (Sanity-check $\sigma_{\text{hist}}$ against typical step delta $\lVert\xi(t)-\xi(t-\Delta t)\rVert$ so noise does not completely drown out directional signal.)
   - **Order of operations for dropout:**
     - If `sfp_history_dropout_mode == "copy_current"`: with probability $p_{\text{drop}}$ per `(batch, query)` sample, replace every $\tilde a_i$ with $a_{\text{noised}}(t)$ **before** building the representation (so `relative` automatically yields $\Delta a_i = 0$).
     - Build representation: `absolute` $\to [\tilde a_1, \dots, \tilde a_m]$; `relative` $\to [a_{\text{noised}} - \tilde a_1, \dots, a_{\text{noised}} - \tilde a_m]$; `both` $\to [\tilde a_1, \dots, \tilde a_m, \Delta a_1, \dots, \Delta a_m]$.
     - If `sfp_history_dropout_mode == "zeros"`: zero out the **final** history feature vector with probability $p_{\text{drop}}$ (so `relative` gets $0$, not $a_{\text{noised}}$).
4. **Loss:** MSE between $v_\theta(a_{\text{noised}}(t), \tilde H_a(t), t\mid h)$ and $v_{\text{target}}(t)$. Padding masks and freq regularization stay as in baseline.
5. **Logging:** Add `history_dropout_frac` and `sigma_hist` to `output_dict`.

### 4.4 Architecture (`AdaptiveStreamingFlowUnet`)
- **`sfp_history_cond_mode == "dynamic"` (default):**
  - Set input channels `all_dims[0]` to:
    - `(m + 1) * action_dim` for `absolute` or `relative`;
    - `(2m + 1) * action_dim` for `both`.
  - `final_conv` still outputs `action_dim`.
  - `sample` has shape `(B, 1, C_in)` = `cat([a(t), hist_features], dim=-1)`.
  - `Conv1dBlock` computes GroupNorm groups from `out_channels` (`down_dims[0]`) and `ConditionalResidualBlock1d` creates a 1×1 `residual_conv` when `in_channels != out_channels`, so changing `all_dims[0]` preserves `torch.compile`, EMA, and FiLM conditioning cleanly.
  - History updates dynamically at **every** integration step.
- **`sfp_history_cond_mode == "static"` (Ablation A-6 only):**
  - Keep `all_dims[0] = action_dim`.
  - Extract the pre-chunk history $[a(-\Delta t), \dots, a(-m\Delta t)]$ (relative to $a(0)$ at chunk start), apply the same noise/dropout during training, and concatenate it to `normalized_cond` **after** `F.normalize(raw_cond, dim=-1)` (so low-dim actions are not washed out by normalizing high-dim visual features). Increase `global_cond_dim` by `hist_dim` (keep `GranularityPredictor` taking `raw_cond` of the original dim, or pass the full dim consistently).
- Expose `velocity_model.input_dim` and `velocity_model.history_len` attributes for tests.

### 4.5 Inference (Euler / RK2 / RK4)
- **Executed-action history deque (fixes off-by-one bug):**
  - Extend `StreamingFlowPolicy._prev_action_state` to a `deque(maxlen=m + 1)` storing the last **$m + 1$** actions actually committed to the environment (each of shape `(B, 1, D)`):
    - `set_executed_action_state(action)`: if `action` has shape `(B, T, D)` (from `predict_action_chunk`), append **each** timestep `action[:, t:t+1].detach()` in order; if `(B, D)` (from `select_action`), unsqueeze and append.
    - `reset()` clears the deque.
  - At the start of a chunk:
    - Episode start (empty deque): `init_action` = `_initial_rollout_action(...)` ($a_0$), and initial buffer $B_0 = [a_0, a_0, \dots, a_0]$ ($m$ copies).
    - Subsequent chunks (non-empty deque of length $L \le m+1$):
      - `init_action` ($a_0$, at $t=0$) = `deque[-1]` (most recently executed action).
      - $B_0$ (at $t = -\Delta t, \dots, -m\Delta t$) = `[deque[-2], deque[-3], ..., deque[-(m+1)]]`, left-padding any missing older slots with `deque[0]`.
      - Thus $a_0$ is **never** duplicated as $B_0[0]$ once $\ge 2$ actions have been executed!
- **Per integration step** `step_idx` ($t_n = n\Delta t$): hold $B_n$ **fixed** during all stages of the integrator (`euler` / `rk2` / `rk4`) and integrate only $a_n$:
  - For RK4:
    $$k_1 = v_\theta(a_n, B_n, t_n\mid h),\quad k_2 = v_\theta(a_n+\tfrac{\Delta t}{2}k_1, B_n, t_n+\tfrac{\Delta t}{2}\mid h)$$
    $`\displaystyle k_3 = v_\theta(a_n+\tfrac{\Delta t}{2}k_2, B_n, t_n+\tfrac{\Delta t}{2}\mid h),\quad k_4 = v_\theta(a_n+\Delta t\,k_3, B_n, t_n+\Delta t\mid h)`$
    $$a_{n+1} = a_n + \tfrac{\Delta t}{6}(k_1+2k_2+2k_3+k_4)$$
  - For `relative`/`both`, compute $\Delta a_i$ from the **stage input** $a$ (e.g. $a_n + \tfrac{\Delta t}{2}k_1$) minus the fixed buffer entries $B_n$.
  - After computing $a_{n+1}$, shift $B_{n+1} = [a_n, a_{n-1}, \dots, a_{n-m+1}]$, append $a_{n+1}$ to the chunk, and continue.
- **History noise at inference:** feed the **clean** buffer (`sfp_history_eval_noise = 0.0`).
- `integrate_actions` returns `(chunk, final_action, info)` as before. Add `info["history_len"]` and `info["integrator"]`.

### 4.6 Tests (`tests/test_history.py`)
- `sfp_history_len=0` produces bit-for-bit identical outputs to `baseline` (fixed seed, same weights).
- Feature shapes are correct for `absolute`, `relative`, `both` and for `dynamic` vs. `static` (A-6).
- Off-by-one check: after executing `[x0, x1, x2]` with $m=2$, `init_action == x2` and $B_0 == [x1, x0]$ (NOT `[x2, x1]`); works identically for `(B, T, D)` chunk calls and step-by-step `(B, D)` calls; left-pads at episode start; clears on `reset()`.
- Buffer stays constant across RK2/RK4 sub-stages of one step and shifts properly after each step.
- Pre-chunk indexing retrieves real past actions for $t - i\Delta t < 0$, and clamps at 0 when no pre-chunk actions are provided.
- History dropout fires at $\approx p_{\text{drop}}$, and both `copy_current` and `zeros` produce exact zeros on dropped entries in `relative` mode.

---

## 5. Method B — 2nd-Order Phase-Space Flow (PD-Stabilized Acceleration Flow)

### 5.1 Formulation
Phase-space state $`x(t) = [a(t);\, u(t)]`$ with $u=\dot a$. The network $f_\theta$ learns an **acceleration field**:

```math
\frac{d}{dt}\begin{bmatrix}a\\u\end{bmatrix} = \begin{bmatrix}u\\ f_\theta(a,u,t\mid h)\end{bmatrix}
```

Crossing demos with $`\xi_1(t^*)=\xi_2(t^*)`$ but $`\dot\xi_1(t^*)\neq\dot\xi_2(t^*)`$ are disjoint in $T\mathcal A$. ODE uniqueness is preserved and streaming is retained.

### 5.2 PD-stabilized conditional flow (exact closed-form marginals)
Conditional field:

$$f_\xi(a,u,t) = \ddot\xi(t) - k_p(a-\xi(t)) - k_d(u-\dot\xi(t))$$

Error dynamics: $\ddot e + k_d\dot e + k_p e = 0$.

**Critical damping** $k_p=\omega^2$, $k_d=2\omega$ gives the transition matrix:

```math
\begin{bmatrix}e(t)\\\dot e(t)\end{bmatrix} = \Phi(t)\begin{bmatrix}e_0\\\dot e_0\end{bmatrix},\qquad \Phi(t) = e^{-\omega t}\begin{bmatrix}(1+\omega t)I & tI\\ -\omega^2 t I & (1-\omega t)I\end{bmatrix}
```

$\Phi(t)$ is invertible ($\det = e^{-2\omega t} > 0$). Sampling $e_0\sim\mathcal N(0,\sigma_a^2 I)$ and $\dot e_0\sim\mathcal N(0,\sigma_u^2 I)$ gives exact samples of $p_\xi(a,u\mid t)$ without an ODE solver. Lipman et al.'s CFM theorem applies on $T\mathcal A$, guaranteeing $`f^*`$ matches $p(a,\dot a\mid t,h)$ at every $t$.

Config fields (locked defaults):

| Field | Default | Meaning |
|---|---|---|
| `sfp_pd_omega` | `float = sfp_k` (toy: `5.0`) | natural frequency $\omega$; sweep $`\{0.5, 1, 2\}\times`$ default |
| `sfp_sigma_a` | `float = sfp_sigma0` (toy: `0.08`) | initial position-error std |
| `sfp_sigma_u` | `float = sfp_sigma_a * sfp_pd_omega` (toy: `0.4`) | initial velocity-error std (matched timescale to $\sigma_a$) |
| `sfp_velocity_scale` | `float \| "auto" = "auto"` | divide input $u$ by $s_u$ before network entry (`"auto"` = std of $\dot\xi$ on training set; stored as buffer in `velocity_model`) |
| `sfp_accel_scale` | `float \| "auto" = "auto"` | divide target $f_{\text{target}}$ by $s_f$ during training and multiply network output by $s_f$ at inference (`"auto"` = std of $\ddot\xi$ on training set; prevents $O(40\text{–}1000)$ target magnitudes from dominating MSE/gradients) |
| `sfp_spline_bc` | `"not-a-knot" \| "natural" = "not-a-knot"` | cubic spline boundary condition (`not-a-knot` avoids artificial $\ddot\xi=0$ distortion near chunk boundaries on general trajectories) |
| `sfp_spline_smoothing` | `"none" \| "savgol" = "none"` | pre-smoothing for noisy teleop demos |
| `sfp_u0_mode` | `"zero" \| "finite_diff" = "zero"` | episode-start velocity initialization |
| `sfp_u_carry_mode` | `"integrated" \| "measured" = "integrated"` | cross-chunk velocity carry-over |

### 5.3 Spline interpolation (mandatory)
Piecewise-linear $\xi$ has discontinuous $\dot\xi$ and $\ddot\xi \equiv 0$ (impulses at knots), which breaks Method B targets. Therefore:
- Implement batched uniform-knot cubic spline interpolation in `interpolation.py` with cached $M^{-1}$ per `(L, bc_type)` (single matmul per batch, GPU & `torch.compile` friendly).
- Return $\xi(t), \dot\xi(t), \ddot\xi(t)$ for any $t\in[0,1]$, supporting `time` shapes `(B,)` and `(B, Q)`.
- Optional pure-PyTorch Savitzky–Golay pre-smoothing (`smooth_trajectory`) before spline fitting for noisy teleop demos (Push-T, Toy jitter ablation).

### 5.4 Training (`compute_loss`, `sfp_method == "phase_space"`)
For each demo $\xi$:
1. Fit the cubic spline (after optional smoothing). Sample $t\sim\mathcal U[0.001, 1.0]$.
2. Evaluate $\xi(t), \dot\xi(t), \ddot\xi(t)$.
3. Sample $e_0\sim\mathcal N(0,\sigma_a^2 I)$ and $\dot e_0\sim\mathcal N(0,\sigma_u^2 I)$.
4. Propagate analytically:
   $`\displaystyle e(t) = e^{-\omega t}\big((1+\omega t)e_0 + t\dot e_0\big),\qquad \dot e(t) = e^{-\omega t}\big(-\omega^2 t\, e_0 + (1-\omega t)\dot e_0\big)`$
5. Perturbed phase-space state and PD-stabilized target acceleration:
   $$a = \xi(t)+e(t),\quad u = \dot\xi(t)+\dot e(t),\quad f_{\text{target}} = \ddot\xi(t) - \omega^2 e(t) - 2\omega\dot e(t)$$
6. Feed normalized input $`[a,\, u / s_u]`$ (channel dim `2 * action_dim`) to the network $\tilde f_\theta$ and minimize scaled MSE:
   $$\mathcal L_{\text{CFM-2nd}} = \left\lVert \tilde f_\theta(a, u / s_u, t \mid h) - f_{\text{target}} / s_f \right\rVert_2^2$$
   At inference, physical acceleration is $f_\theta(a, u, t\mid h) = s_f \cdot \tilde f_\theta(a, u/s_u, t\mid h)$.

Implement steps 3–5 in `flow_utils.py` as `sample_pd_cfm_inputs_and_targets(xi, dxi, ddxi, time, omega, sigma_a, sigma_u)`.

### 5.5 Inference with coupled RK4 (or RK2/Euler)
- **Initialization (LeRobot / receding horizon):**
  - Episode start ($t=0$): $a_0$ = initial action/state; $u_0 = 0$ (`"zero"`) or finite difference of initial states (`"finite_diff"`).
  - Between chunks: $u_0 = u_{\text{prev}}$ (integrated velocity corresponding to the last *executed* action) or measured $`(a_{\text{last}} - a_{\text{second\_last}})/\Delta t`$.
  - Store `_prev_velocity_state` alongside `_prev_action_state`. Maintain a parallel velocity queue in `select_action` so `_prev_velocity_state` advances step-by-step in lockstep with `select_action` (and slice at `execution_horizon - 1` in `predict_action_chunk`).
- **Coupled RK4 step** on $`(a, u)`$ via `ode_step`:
  $`\displaystyle \begin{aligned}
  k_{1,a}&=u_n, & k_{1,u}&=f_\theta(a_n,u_n,t_n)\\
  k_{2,a}&=u_n+\tfrac{\Delta t}{2}k_{1,u}, & k_{2,u}&=f_\theta(a_n+\tfrac{\Delta t}{2}k_{1,a},\,u_n+\tfrac{\Delta t}{2}k_{1,u},\,t_n+\tfrac{\Delta t}{2})\\
  k_{3,a}&=u_n+\tfrac{\Delta t}{2}k_{2,u}, & k_{3,u}&=f_\theta(a_n+\tfrac{\Delta t}{2}k_{2,a},\,u_n+\tfrac{\Delta t}{2}k_{2,u},\,t_n+\tfrac{\Delta t}{2})\\
  k_{4,a}&=u_n+\Delta t\,k_{3,u}, & k_{4,u}&=f_\theta(a_n+\Delta t\,k_{3,a},\,u_n+\Delta t\,k_{3,u},\,t_n+\Delta t)
  \end{aligned}`$
  $$a_{n+1}=a_n+\tfrac{\Delta t}{6}(k_{1,a}+2k_{2,a}+2k_{3,a}+k_{4,a}),\qquad u_{n+1}=u_n+\tfrac{\Delta t}{6}(k_{1,u}+2k_{2,u}+2k_{3,u}+k_{4,u})$$
- Each $a_{n+1}$ is streamed as soon as its step completes.
- **Toy initialization rules (eliminating OOD $u_0$):**
  - **T1 (zero-start-velocity S/Ƨ, primary):** $\xi_\pm(0) = 0, \dot\xi_\pm(0) = 0 \implies$ unimodal start $a_0 \sim \mathcal N(0, \sigma_a^2)$, $u_0 \sim \mathcal N(0, \sigma_u^2)$.
  - **T1-sin ($\pm \sin(2\pi t)$, secondary):** $\dot\xi_\pm(0) = \pm 2\pi \implies$ sample $(a_0, u_0)$ from the true $t=0$ mixture $\frac{1}{2}\mathcal N((0, +2\pi), \mathrm{diag}(\sigma_a^2,\sigma_u^2)) + \frac{1}{2}\mathcal N((0, -2\pi), \mathrm{diag}(\sigma_a^2,\sigma_u^2))$.
  - **T2 (2D X-crossing):** distinct starts $\implies$ sample around each branch's $(\xi_i(0), \dot\xi_i(0))$ with $\mathrm{diag}(\sigma_a^2, \sigma_u^2)$.

### 5.6 Tests (`tests/test_phase_space.py`)
- $\Phi(0) = I$.
- $\Phi(t)$ matches `torch.matrix_exp` of $`\begin{bmatrix}0&1\\-\omega^2&-2\omega\end{bmatrix}t`$.
- Closed-form $(e,\dot e)$ satisfies $\ddot e + 2\omega\dot e + \omega^2 e = 0$ (finite differences).
- With $f_\theta := f_\xi$ (oracle) on a cubic-spline trajectory, coupled RK4 from $(\xi(0), \dot\xi(0))$ tracks $\xi$ to integration error.
- Empirical covariance of sampled $(e(t),\dot e(t))$ matches $`\Phi\,\mathrm{diag}(\sigma_a^2,\sigma_u^2)\,\Phi^\top`$.
- Velocity/acceleration scaling round-trips cleanly (`s_u`, `s_f` != 1.0).

---

## 6. Toy benchmark (`toy/`, CPU)

### 6.1 Datasets
- **T1 — 1D S/Ƨ crossing with zero initial velocity (primary):**
  $$\xi_\pm(t) = \pm \frac{1}{c}\sin(2\pi t)\sin(\pi t), \quad c = \max_{t\in[0,1]}|\sin(2\pi t)\sin(\pi t)| \approx 0.7698, \quad t\in[0,1]$$
  Discretized to $L=33$ knots ($\Delta t = 1/32$). Peak amplitude $= 1.0$; shared start $\xi_\pm(0)=0, \dot\xi_\pm(0)=0$; crosses at $t=0.5$ with opposite velocities $\dot\xi_\pm(0.5) = \mp 2\pi / c \approx \mp 8.16$. Baseline produces "Ɛ"/"3" (reproducing paper Fig. 4), while the unimodal start $(a_0, u_0) \sim \mathcal N((0,0), \Sigma_0)$ gives Baseline, Method A, and Method B an apples-to-apples test of *both* spontaneous multimodal splitting at $t=0$ and crossing resolution at $t=0.5$.
- **T1-sin — Exact paper Fig. 4 sine curves (secondary check):** $\xi_\pm(t) = \pm\sin(2\pi t)$, $L=33$, crossing at $t=0.5$ with velocities $\mp 2\pi$ (and start velocities $\pm 2\pi$; see §5.5 for Method B's $t=0$ velocity mixture).
- **T2 — 2D X-crossing:** $\xi_1(t) = (-1+2t, -1+2t)$ and $\xi_2(t) = (-1+2t, 1-2t)$, $L=33$, crossing at $(0,0)$ at $t=0.5$. Distinct starts make the crossing the *only* ambiguity; baseline is expected to bounce (`>`/`<`).
- **T3 (optional) — 2D curved crossing:** two smooth 2D curves crossing with non-collinear velocities.
- **Jitter ablation:** add i.i.d. Gaussian noise ($`\sigma_{\text{jitter}} \in \{0.01, 0.03\}`$) to knots on T1/T2 to test Method B with vs. without Savitzky–Golay smoothing against Method A.

### 6.2 Models, defaults, and evaluation protocol
- **Shared MLP backbone:** state features + sinusoidal time embedding (dim 64), 3×256 hidden layers, Mish activation, output dim $D_a$.
- **Variants:**
  - **baseline** (1st-order SFP; must reproduce Ɛ/3);
  - **Method A** ($`m\in\{1, 2, 3\}`$, `absolute` / `relative` / `both`);
  - **Method B** (PD phase-space, `not-a-knot` spline, auto $s_u, s_f$);
  - *(optional reference)* **App. C latent-variable SFP** (expected ~0.5 crossing fidelity, reproducing paper Fig. 5).
- **Default Toy hyperparameters:** $L=33$, $\Delta t = 1/32$, $k = 5.0$, $\sigma_0 = 0.08$; Method A: $m=2$, $\sigma_{\text{hist}} = 0.75\sigma_0$, $p_{\text{drop}}=0.1$; Method B: $\omega = 5.0$, $\sigma_a = 0.08$, $\sigma_u = 0.4$; AdamW (`lr=1e-3`, cosine decay), batch size `256`, `5000` steps, `N_eval = 500` sampled rollouts per run, `>= 3` seeds.
- **Stochasticity distinction:** Toy evaluation samples stochastic initial states ($a_0 \sim \mathcal N(\xi(0), \sigma_0^2)$, and $u_0$ per §5.5) to measure multimodality and match Paper Fig. 4d. LeRobot Push-T evaluation uses deterministic $\sigma_0 = 0$ (matching Paper §5).
- Integrate with RK4 by default (also report Euler and RK2 on Toy for comparison).

### 6.3 Metrics
1. **Crossing fidelity (primary).**
   - **T1 / T1-sin:** fraction of sampled trajectories that (i) switch sign between the first half ($`\mathrm{sign}(\mathrm{mean}_{t\in[0.15, 0.35]} a(t))`$) and second half ($`\mathrm{sign}(\mathrm{mean}_{t\in[0.65, 0.85]} a(t))`$), **and** (ii) stay within RMSE $\le 0.35$ of the matching ground-truth demo (preventing diverging/oscillating trajectories from scoring 1.0). Demos score 1.0, Ɛ/3 score 0.0.
   - **T2:** fraction starting near $(-1, \pm 1)$ that ends within radius $0.35$ of the diagonal-opposite corner $(1, \mp 1)$ while staying within RMSE $\le 0.35$ of its demo.
2. **Nearest-demo distance.** Mean L2 (and DTW) from each sample to its nearest ground-truth demo, plus fraction within tube radius $3\sigma_0$.
3. **Marginal match.** Mean per-$`t`$ Wasserstein-1 between sampled $a(t)$ and the **clean demo marginal** $\frac{1}{2}\delta_{\xi_1(t)} + \frac{1}{2}\delta_{\xi_2(t)}$ averaged over $t \in [0, 1]$ (1D W1 for T1; Sliced W1 / per-dim W1 for 2D T2). This gives an apples-to-apples comparison across methods despite Method B having a different analytical tube variance $e^{-2\omega t}[(1+\omega t)^2\sigma_a^2 + t^2\sigma_u^2]$. (Also log analytical-tube W1 per method as a diagnostic.)
4. **Mode balance.** Fraction assigned to each branch (target 0.5 / 0.5).
5. **Smoothness.** Mean $\lVert\Delta^2 a\rVert$ (jerk/acceleration-change proxy) and max $|\Delta a / \Delta t|$ jump at $t=0.5$.
6. **Cost.** Network evaluations per action and wall-clock ms/action (CPU).

### 6.4 Figures (paper-style, `docs/results/`)
- For each method (Baseline, A, B): 4-panel figure matching Paper Fig. 4 — demos | learned marginal density | learned field (baseline: $v(a,t)$ streamlines; B: phase portrait $`(a, u)`$ at $`t \in \{0.25, 0.5, 0.75\}`$) | sampled trajectories colored by initial half sign.
- Summary bar/table of all metrics across methods and $\ge 3$ seeds, plus the jitter-robustness plot (Method A vs. Method B raw vs. Method B + Savitzky–Golay).

---

## 7. LeRobot experiments (Push-T, GPU)

### 7.1 Protocol (follow paper §6 & App. D/E)
- **Task:** Push-T with **image** input, action imitation (Paper Table 5 reference: 82.5% avg / 87.0% max coverage score, 8.8 ms). Optional: Push-T state input, RoboMimic Can.
- **Metrics — report BOTH:**
  - `avg_max_reward` (**Score**, in %): Push-T target coverage score — directly comparable to Chi et al. and Paper Table 5.
  - `pc_success` (**Success rate**, in %): binary episode success rate ($\text{coverage} \ge 0.95$).
  - Report **average of the 5 best checkpoints** and **max** across checkpoints, with **50 eval episodes per checkpoint** and identical seeds across variants.
- **Horizons:** keep `chunk_size` ($T_{\text{pred}} = 16$) and `n_action_steps` / `effective_execution_horizon` ($T_{\text{chunk}} = 8$, Paper App. D optimum) identical across all variants. Keep `sfp_use_adaptive_freq`, `sfp_use_step_scaling`, `use_previous_action_alignment`, `sfp_k`, `sfp_sigma0`, training steps, LR, and batch size identical across variants.
- **Latency:** report wall-clock ms per action measured on the **same GPU** (record exact GPU model) alongside network evaluations per action (`1` Euler, `2` RK2, `4` RK4).
- **Training efficiency:** Because the training objective does not depend on the ODE integrator, `B-0`/`B-0.5`/`B-1` share **one trained baseline checkpoint**, and `A-1-euler`/`A-1-rk2`/`A-1-rk4` share **one trained Method A checkpoint**.

### 7.2 Runs

| ID | Variant | Integrator (evals/step) | Notes |
|---|---|---|---|
| B-0 | Baseline | Euler (1) | Reproduces original SFP; shares checkpoint with B-1 |
| B-0.5 | Baseline | RK2 / Heun (2) | Accuracy–latency midpoint; shares checkpoint with B-1 |
| B-1 | Baseline | RK4 (4) | Initial run done (`docs/results/rk4_baseline.png`) |
| A-1-euler | Method A ($m=2$, `absolute`, $\sigma_{\text{hist}}=0.75\sigma_0$, $p_{\text{drop}}=0.1$) | Euler (1) | Tests whether Method A beats B-1 at 1/4 the latency; shares checkpoint with A-1-rk4 |
| A-1-rk2 | Method A (same checkpoint) | RK2 (2) | Accuracy–latency Pareto point |
| A-1-rk4 | Method A (same checkpoint) | RK4 (4) | Main Method A run |
| A-2 | $`m\in\{1, 3\}`$ | best of {Euler, RK4} | History length ablation |
| A-3 | $`\sigma_{\text{hist}}\in\{0, 0.5, 1.0\}\sigma_0`$ | best of {Euler, RK4} | $\sigma_{\text{hist}}=0$ demonstrates causal confusion |
| A-4 | $`p_{\text{drop}}\in\{0, 0.2\}`$ | best of {Euler, RK4} | Dropout ablation |
| A-5 | `relative`, `both` (+ optional `noise_decay=True`) | best of {Euler, RK4} | Representation ablation |
| A-6 | `sfp_history_cond_mode="static"` (history in `global_cond`) | best of {Euler, RK4} | Shows within-chunk crossings need dynamic conditioning |
| B-2 *(stretch)* | Method B on Push-T (raw vs. Savitzky–Golay) | RK4 (4) | Tests noisy-$`\ddot\xi`$ hypothesis on real teleop data |

### 7.3 Results table

| ID | Calls / step | Score avg / max (`avg_max_reward`) | Success avg / max (`pc_success`) | Latency / action | Notes |
|---|---|---|---|---|---|
| Paper SFP (Table 5) | 1 | 82.5% / 87.0% | — | 8.8 ms | Reference (Paper GPU) |
| Initial Euler *(1 ckpt)* | 1 | *verify metric* | 76% *(from slide)* | 10 ms | `docs/results/rk4_baseline.png` |
| Initial RK4 *(1 ckpt)* | 4 | *verify metric* | 80% *(from slide)* | 38 ms | Same trained model as Initial Euler |
| B-0 (Euler) | 1 | 91.86% / 93.67% | 40.50% / 44.00% | 2.21 ms | 4 ckpts (5k–20k), 50 eps, RTX 5090; 20k: 93.47% / 44.00% |
| B-0.5 (RK2) | 2 | 89.23% / 92.70% | 43.50% / 48.00% | 4.22 ms | Same ckpt as B-0; 20k: 85.20% / 46.00% |
| B-1 (RK4) | 4 | 88.44% / 89.96% | 35.50% / 40.00% | 8.25 ms | Same ckpt as B-0; 20k: 89.27% / 40.00% |
| A-1-euler | 1 | 90.08% / 94.15% | 35.00% / 50.00% | 2.22 ms | Highest peak cov (15k) & 20k suc (50.00%); 20k: 91.75% / 50.00% |
| A-1-rk2 | 2 | 87.62% / 93.41% | 26.00% / 38.00% | 4.23 ms | Same ckpt as A-1-euler; 20k: 93.41% / 38.00% |
| A-1-rk4 | 4 | 86.81% / 92.56% | 30.00% / 46.00% | 8.24 ms | Same ckpt as A-1-euler; 20k: 92.56% / 46.00% |
| A-2 … A-6 | 4 | 88.39% (`A-5-rel` 5k) / 72.19% (`A-3-n0` 5k) | 12.00% / 12.00% *(5k)* | — | Preliminary in-training 5k RK4 evals (`A-1` 5k: 82.23% / 10.00%); full 20k M6 ablations deferred (see `docs/results/pusht_comparison.md`) |

---

## 8. Milestones and order of work

1. **M0 — Repo hygiene & spec** ✅ reorganized layout, `.gitignore`, `SPEC.md`, `README.md`, `docs/results/rk4_baseline.png`.
2. **M1 — Groundwork:**
   - add `pyproject.toml` for standalone CPU `toy/` & `tests/`;
   - copy `configuration_streaming_flow.py` (and `processor_streaming_flow.py` if present) from the LeRobot fork and record exact baseline hyperparameters & metric definition for `rk4_baseline.png`;
   - add `scripts/install_policy.sh`;
   - implement LeRobot-free `interpolation.py` (linear, cached-$`M^{-1}`$ cubic spline, pure-PyTorch Savitzky–Golay) and `flow_utils.py` (`euler`/`rk2`/`rk4` generic stepper, CFM & PD-CFM samplers, history buffer helpers);
   - wire integrator switch, method selector, and state-only fallback into `modeling_streaming_flow.py` (preserving bit-for-bit baseline parity);
   - pass `tests/test_interpolation.py`.
3. **M2 — Toy benchmark baseline:** datasets T1 (zero-vel S/Ƨ), T1-sin, T2; shared MLP; 1st-order SFP; metrics & 4-panel plots. Reproduce paper Fig. 4 (Ɛ/3, crossing fidelity ≈ 0).
4. **M3 — Method B on toy:** PD-CFM sampler, auto $(s_u, s_f)$ scaling, coupled RK4, `tests/test_phase_space.py`, sweep of $(\omega, \sigma_u)$ and jitter + Savitzky–Golay ablation. Target crossing fidelity ≥ 0.95 on T1/T2.
5. **M4 — Method A on toy:** history sampler with noise & dropout, `m+1` rolling buffer inference, `tests/test_history.py`. Compare directly against Baseline and Method B (including jitter ablation).
6. **M5 — Method A in LeRobot:** config fields, extended `action_delta_indices` (+$`m`$ past actions), UNet input width (+ A-6 static mode), `compute_loss`, fixed off-by-one `deque(maxlen=m+1)` carry-over across chunks, `test_lerobot_policy.py`. Train A-1 and evaluate `A-1-euler`, `A-1-rk2`, `A-1-rk4` alongside `B-0`/`B-0.5`/`B-1`.
7. **M6 — LeRobot ablations:** A-2…A-6 on Push-T.
8. **M7 *(stretch)* — Method B in LeRobot:** B-2 on Push-T (with and without Savitzky–Golay smoothing).
9. **M8 — Write-up:** final figures and tables in `docs/results/`, comparison table (overview's final section) filled with measured numbers.

---

## 9. Acceptance criteria

- `sfp_method="baseline"` with `sfp_integrator="rk4"` reproduces the existing RK4 model bit-for-bit and loads old checkpoints unchanged.
- All pure-PyTorch unit tests in `tests/` pass on CPU without LeRobot installed; LeRobot policy integration tests pass inside the LeRobot environment.
- **Toy (T1 & T2, $\ge 3$ seeds):** baseline exhibits Ɛ/3 (T1) and `>`/`<` (T2) with crossing fidelity $\le 0.1$; both Method A and Method B achieve crossing fidelity $\ge 0.9$ while keeping clean-marginal W1 $\le 1.5\times$ baseline.
- **Push-T:** Method A (`A-1-euler`, `A-1-rk2`, `A-1-rk4`) is evaluated against `B-0`, `B-0.5`, `B-1` under an identical protocol reporting both `avg_max_reward` and `pc_success` plus same-GPU latency/action. Ablation A-3 ($\sigma_{\text{hist}}=0$) tests causal confusion and A-6 tests dynamic vs. static conditioning.
- Every reported number traces back to a config/checkpoint in `outputs/` (git-ignored) and a figure or table in `docs/results/`.

---

## 10. Design decisions (locked)

1. **Method A pre-chunk past actions:** extend `action_delta_indices` by $m$ steps backward in LeRobot (`sfp_history_use_past_actions=True`), shifting `start_idx` by $+m$ and masking loss only on the future chunk `action_is_pad[:, start_idx:]`; fall back to clamping at $0$ when pre-chunk actions are absent (Toy).
2. **Method A rolling buffer across chunks:** use `deque(maxlen=m + 1)` so `init_action` ($a_0$) is `deque[-1]` and $B_0$ is `[deque[-2], ..., deque[-(m+1)]]` (eliminating duplicate-$`a_0`$ off-by-one); feed clean buffer at inference (`sfp_history_eval_noise=0.0`).
3. **Integrators:** support `euler` (1 eval), `rk2`/Heun (2 evals), and `rk4` (4 evals) on shared checkpoints to capture the full accuracy–latency trade-off.
4. **Toy T1 primary curve:** zero-start-velocity normalized $\pm\sin(2\pi t)\sin(\pi t)$ so Baseline, Method A, and Method B share an identical unimodal $t=0$ start; keep $\pm\sin(2\pi t)$ (`T1-sin`, bimodal $u_0$ for Method B) as a secondary Fig. 4 parity check.
5. **Method B scaling & splines:** default to `not-a-knot` cubic splines with cached $M^{-1}$ matmul, $\omega = k$, $\sigma_u = \sigma_a\omega$, and `"auto"` scaling for both input velocity ($s_u$) and target acceleration ($s_f$).
6. **Method B in LeRobot:** stretch goal (M7) after Toy and Method A Push-T ablations are complete.
