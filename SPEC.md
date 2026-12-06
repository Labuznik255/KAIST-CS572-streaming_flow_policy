# SPEC — Resolving Trajectory Crossings in Streaming Flow Policy

KAIST CS572 (Intelligent Robotics) course project. Base paper: *Streaming Flow Policy* (Jiang et al., CoRL 2025), `docs/paper/streaming_flow_policy.pdf`. Method design source: `docs/improvement_method_overview.md`. This spec turns that document into concrete deliverables. Where the two disagree, the overview wins. Points the overview leaves open are marked **[DECISION]**, each with a proposed default.

---

## 0. Problem statement

Standard SFP integrates a first-order ODE in action space:

$$\dot a(t) = v_\theta(a(t), t \mid h)$$

During an open-loop chunk the history $h$ is frozen, so the field depends only on $(a, t)$. By Picard–Lindelöf, integral curves of a smooth first-order ODE cannot cross at the same $(a^*, t^*)$. When two demos intersect (paper §9.1, Fig. 4: "S" and "Ƨ" crossing at $t=0.5$), the learned flow still matches the per-timestep marginals, but it merges or deflects the branches. The result is invalid compositions ("Ɛ" and "3").

**Goal:** lift the dynamics into an augmented state space where crossing demos become disjoint, using two methods:

| | Method A — Dynamic Action History Conditioning | Method B — 2nd-Order Phase-Space Flow |
|---|---|---|
| Augmented state | $(a(t), a(t-\Delta t), \dots, a(t-m\Delta t))$ | $(a(t), u(t)=\dot a(t))$ |
| Network output | $\dot a$ ($D_a$) | $\ddot a$ ($D_a$) |
| Stabilization | P-control $\dot\xi - k(a-\xi)$ | PD-control $\ddot\xi - \omega^2(a-\xi) - 2\omega(u-\dot\xi)$ |
| Interpolation | existing piecewise-linear | **$C^2$ cubic spline (mandatory)** |
| Primary benchmark | LeRobot Push-T (GPU) | 1D/2D Toy (CPU) |

Planned pairing (overview, last section): **Method B on the clean Toy benchmark**, **Method A on the noisy LeRobot benchmark**. Both methods are also run on the Toy benchmark so all three can be compared directly.

---

## 1. Current state (already done)

| Item | Location | Status |
|---|---|---|
| Paper | `docs/paper/streaming_flow_policy.pdf` | ✅ |
| Method design doc | `docs/improvement_method_overview.md` | ✅ |
| LeRobot SFP policy with **RK4** integration (replaces Euler) | `policies/streaming_flow/modeling_streaming_flow.py` | ✅ |
| RK4 experiment results | `docs/results/` | ⚠️ **Results image not yet in repo.** Add it as `docs/results/rk4_baseline.png` and copy the numbers into §7.3 |
| `configuration_streaming_flow.py` (`StreamingFlowConfig`) | — | ❌ **Missing.** Copy it in from the LeRobot fork (see §2.1) |

What the existing RK4 model already does:
- `StreamingFlowModel.integrate_actions`: classical RK4. Four velocity evaluations per step and `n_action_steps` steps, with `dt = _integration_dt()`. `normalized_cond` is computed **once**, before the loop.
- `compute_loss`: plain CFM with `linearly_interpolate_trajectory` and `sample_cfm_inputs_and_targets`, i.e. $e_0=\sigma_0 e^{-kt}\epsilon$ and $v_{\text{target}} = \dot\xi - k e_0$. Uses `sfp_num_train_points` time samples per demo.
- `AdaptiveStreamingFlowUnet`: input channels `all_dims[0] = action_dim`, output `action_dim`. FiLM conditioning on `[time_emb, freq_emb, global_cond]`. Also has adaptive frequency (`GranularityPredictor`) and step scaling.
- `StreamingFlowPolicy`: carries a single `_prev_action_state` across chunks (the last *executed* action) and serves actions through `select_action`.

---

## 2. Repository layout (target)

```
.
├── README.md                         # project overview + quickstart
├── SPEC.md                           # this file
├── docs/
│   ├── paper/streaming_flow_policy.pdf
│   ├── improvement_method_overview.md
│   └── results/                      # result figures/tables (RK4 baseline, A, B)
├── policies/
│   └── streaming_flow/               # drop-in for lerobot/src/lerobot/policies/streaming_flow/
│       ├── __init__.py
│       ├── configuration_streaming_flow.py
│       ├── modeling_streaming_flow.py   # baseline + Method A (+ optional Method B)
│       └── interpolation.py             # linear + cubic-spline trajectory interpolation
├── toy/                              # standalone CPU toy benchmark (pure PyTorch, no LeRobot)
│   ├── datasets.py                   # 1D S/Ƨ, 2D X-crossing (+ optional 2D curves)
│   ├── models.py                     # small MLP velocity/acceleration fields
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
    ├── test_interpolation.py
    ├── test_phase_space.py
    └── test_history.py
```

### 2.1 LeRobot integration

- `modeling_streaming_flow.py` uses relative imports (`..pretrained`, `..utils`, `.configuration_streaming_flow`). It **must** therefore live at `lerobot/src/lerobot/policies/streaming_flow/`.
- `scripts/install_policy.sh <lerobot_root>` symlinks `policies/streaming_flow/` into that location. The policy must also be registered in LeRobot's policy factory if it isn't already.
- Add `configuration_streaming_flow.py` from the fork. At minimum it must define every field the model reads: `action_feature, action_normalization_mode, chunk_size, compile_mode, compile_model, crop_is_random, crop_shape, do_mask_loss_for_padding, down_dims, effective_execution_horizon, ema_decay, ema_min_decay, ema_update_after_step, embedding_dim, freeze_vision_encoder, frequency_embedding_scale, image_dropout, image_feature_dim, image_features, kernel_size, n_action_steps, n_groups, n_obs_steps, normalization_mapping, pretrained_backbone_weights, resize_shape, robot_state_feature, rollout_initial_action, rollout_initial_action_mode, sfp_clamp_freq_during_eval, sfp_clamp_freq_during_training, sfp_freq_max, sfp_freq_min, sfp_freq_reg_weight, sfp_k, sfp_sigma0, sfp_use_adaptive_freq, sfp_use_imagenet_visual_norm, timestep_embedding_scale, updownsample_type, use_ema, use_group_norm, use_previous_action_alignment, use_separate_rgb_encoder_per_camera, validate_features()`, plus the optional `sfp_num_train_points` (default 4) and `sfp_use_step_scaling` (default True).

---

## 3. Shared groundwork (do first)

### 3.1 Integrator switch
- Add `sfp_integrator: Literal["euler", "rk4"] = "rk4"` so the original Euler baseline and the RK4 baseline come from the same file. Euler: `action = action + dt * get_velocity(action, t)`.
- Refactor the RK4 loop into one helper that takes a generic state and a `deriv(state, t)` callable. Methods A and B then reuse it (A: state = $a$ with a fixed buffer; B: state = $(a,u)$).

### 3.2 Method selector
- Add `sfp_method: Literal["baseline", "history", "phase_space"] = "baseline"`.
- `baseline` must reproduce the current RK4 model **bit-for-bit**: same parameter shapes, so existing checkpoints still load.

### 3.3 Interpolation module (`interpolation.py`)
- Move `linearly_interpolate_trajectory` here unchanged. It returns $(\xi(t), \dot\xi(t))$ and supports `time` of shape `(B,)` or `(B, Q)`.
- Add `cubic_spline_interpolate_trajectory(actions, time) -> (xi, dxi, ddxi)` (see §5.3).
- Add optional `smooth_trajectory(actions, method="savgol"|"none", window, polyorder)` for noisy teleop demos (§5.3).

### 3.4 Tests
- `test_interpolation.py`:
  - linear interp matches knots;
  - spline matches knots and is $C^2$ (check $\dot\xi$ and $\ddot\xi$ continuity at the knots numerically);
  - spline reproduces cubic polynomials exactly;
  - batched shapes `(B,)` and `(B,Q)`.

---

## 4. Method A — Dynamic Action History Conditioning

### 4.1 Formulation
Condition the velocity network on a sliding window of the $m$ most recent actions (default $m=2$):

$$H_a(t) = [a(t-\Delta t),\, a(t-2\Delta t),\, \dots,\, a(t-m\Delta t)] \in \mathcal A^m$$

$$\frac{da}{dt} = v_\theta(a(t), H_a(t), t \mid h)$$

Optional representation: relative displacements $\Delta a_i(t) = a(t) - a(t-i\Delta t)$, used instead of or alongside raw past coordinates.

### 4.2 Config fields (`StreamingFlowConfig`)

| Field | Type / default | Meaning |
|---|---|---|
| `sfp_history_len` | `int = 2` | $m$. `0` ⇒ identical to baseline |
| `sfp_history_dt` | `float \| None = None` | $\Delta t$ for lags. **`None` ⇒ use `_integration_dt()`**, so training lags line up with the inference buffer spacing |
| `sfp_history_repr` | `"absolute" \| "relative" \| "both" = "absolute"` | raw $a(t-i\Delta t)$, $\Delta a_i$, or both |
| `sfp_history_noise_scale` | `float = 0.75` | $\sigma_{\text{hist}} = $ scale $\cdot\,\sigma_0$, swept over $[0.5, 1.0]$ |
| `sfp_history_dropout_p` | `float = 0.1` | $p_{\text{drop}} \in [0.1, 0.2]$ |
| `sfp_history_dropout_mode` | `"copy_current" \| "zeros" = "copy_current"` | what replaces the history on dropout |
| `sfp_history_use_past_actions` | `bool = True` | use real pre-chunk actions from `batch[ACTION]` when $t-i\Delta t<0$ instead of clamping (§4.3 step 2) |

### 4.3 Training (`compute_loss`, `sfp_method == "history"`)
For each demo $\xi:[0,1]\to\mathcal A$ and each sampled $t \sim \mathcal U[0.001, 1.0]$ (all `sfp_num_train_points` samples):

1. **Current state and target velocity.** Exactly as in standard SFP: `linearly_interpolate_trajectory` gives $\xi(t), \dot\xi(t)$. Then
   $$e_0 = \sigma_0 e^{-kt}\epsilon_0,\quad \epsilon_0\sim\mathcal N(0,I),\qquad a_{\text{noised}}(t) = \xi(t)+e_0,\qquad v_{\text{target}}(t) = \dot\xi(t) - k e_0$$
   (reuse `sample_cfm_inputs_and_targets`).
2. **Historical points.** Evaluate `linearly_interpolate_trajectory` at $t_i = \max(0,\, t - i\Delta t)$ for $i=1..m$ to get $\xi(t_i)$.
   - If `batch[ACTION]` contains pre-chunk past actions (via `action_delta_indices`, i.e. indices before `start_idx`) and `sfp_history_use_past_actions`, index into those for $t - i\Delta t < 0$ instead of clamping to 0. Implement this by interpolating over the full `batch[ACTION]` sequence with a shifted time axis.
   - Otherwise clamp. That matches inference left-padding with `init_action` (§4.5).
3. **History noise and dropout (prevent causal confusion).** Never feed noise-free history.
   - Noise: $\tilde a(t-i\Delta t) = \xi(t_i) + \sigma_{\text{hist}}\epsilon_i$, with $\epsilon_i\sim\mathcal N(0,I)$ independent per $i$ and $\sigma_{\text{hist}} \approx 0.5\sigma_0$–$1.0\sigma_0$.
   - Dropout: with probability $p_{\text{drop}}$ (per sample), replace $\tilde H_a(t)$ with $m$ copies of $a_{\text{noised}}(t)$ (`copy_current`) or zeros (`zeros`).
   - Build the representation per `sfp_history_repr`. For `relative`/`both`: $\Delta a_i = a_{\text{noised}}(t) - \tilde a(t-i\Delta t)$.
4. **Loss.** MSE between $v_\theta(a_{\text{noised}}(t), \tilde H_a(t), t\mid h)$ and $v_{\text{target}}(t)$. Padding masks and freq regularization stay as in baseline.
5. **Logging.** Add `history_dropout_frac` and `sigma_hist` to `output_dict`.

### 4.4 Architecture (`AdaptiveStreamingFlowUnet`)
- **Dynamic channel concatenation (recommended; implement this):** set the input width `all_dims[0]` to:
  - `(m+1) * action_dim` for `absolute` or `relative`;
  - `(2m+1) * action_dim` for `both`.
- `final_conv` still outputs `action_dim`.
- `sample` has shape `(B, 1, C_in)` = `cat([a(t), a(t-Δt), …, a(t-mΔt)], dim=-1)`, i.e. concatenated along the channel axis.
- Keep `torch.compile` compatibility: static shapes, no Python branching on tensor values inside `forward`. The FiLM path stays untouched. History updates dynamically at **every** integration step.
- **Why not static `global_cond` alone:** `normalized_cond` is computed once before the integration loop and is fixed for all `n_action_steps`. Past actions placed only in `global_cond` can disambiguate crossings *between* chunks, but not crossings *inside* an open-loop chunk. Ablation A-6 (§7.2) tests this claim empirically.
- Add `velocity_model.input_dim` / `history_len` attributes for sanity checks.

### 4.5 Inference with RK4
- **Rolling buffer** $B_n = [a_{n-1}, a_{n-2}, \dots, a_{n-m}]$.
- **Episode start:** left-pad $B_0$ with `init_action`, i.e. $m$ copies.
- **Across chunks:** carry over the last $m$ actions actually committed to the environment. Extend `_prev_action_state` to a `deque(maxlen=m)` (or a `(B, m, D)` tensor):
  - `set_executed_action_state` appends;
  - `predict_action_chunk` pushes the last $m$ actions of the executed prefix `chunk[:, :execution_horizon]`;
  - `reset()` clears the buffer.
  - `init_action` = most recent entry.
  - If fewer than $m$ entries exist, left-pad with the oldest one.
- **Per integration step** `step_idx` ($t_n = n\Delta t$): hold $B_n$ **fixed** during all four RK4 stages and integrate only $a_n$:
  $$k_1 = v_\theta(a_n, B_n, t_n\mid h),\quad k_2 = v_\theta(a_n+\tfrac{\Delta t}{2}k_1, B_n, t_n+\tfrac{\Delta t}{2}\mid h)$$
  $$k_3 = v_\theta(a_n+\tfrac{\Delta t}{2}k_2, B_n, t_n+\tfrac{\Delta t}{2}\mid h),\quad k_4 = v_\theta(a_n+\Delta t\,k_3, B_n, t_n+\Delta t\mid h)$$
  $$a_{n+1} = a_n + \tfrac{\Delta t}{6}(k_1+2k_2+2k_3+k_4)$$
  Then shift $B_{n+1} = [a_n, a_{n-1}, \dots, a_{n-m+1}]$, append $a_{n+1}$ to the chunk, and continue.
- For `relative`/`both`, compute $\Delta a_i$ from the **stage input** $a$ (e.g. $a_n + \tfrac{\Delta t}{2}k_1$) minus the fixed buffer entries.
- **[DECISION] History noise at inference:** feed the **clean** buffer, consistent with the paper's deterministic test-time choice $\sigma_0=0$ (§5). Expose `sfp_history_eval_noise: float = 0.0` for an ablation.
- Euler path: same buffer logic with a single evaluation per step.
- `integrate_actions` must return `(chunk, final_action, info)` as before. Add `info["history_len"]`.

### 4.6 Tests (`test_history.py`)
- `sfp_history_len=0` gives exactly the same outputs as baseline (fixed seed, same weights).
- Shapes are correct for every `sfp_history_repr`.
- The buffer is left-padded at episode start, carried over across chunks, and cleared by `reset()`.
- The buffer stays constant across the RK4 stages of one step.
- History dropout fires at about `p_drop`.
- `t_i` is clamped at 0 when no past actions are available.

---

## 5. Method B — 2nd-Order Phase-Space Flow (PD-Stabilized Acceleration Flow)

### 5.1 Formulation
Phase-space state $x(t) = [a(t);\, u(t)]$ with $u=\dot a$. The network $f_\theta$ learns an **acceleration field**:

$$\frac{d}{dt}\begin{bmatrix}a\\u\end{bmatrix} = \begin{bmatrix}u\\ f_\theta(a,u,t\mid h)\end{bmatrix}$$

Crossing demos with $\xi_1(t^*)=\xi_2(t^*)$ but $\dot\xi_1(t^*)\neq\dot\xi_2(t^*)$ are disjoint in $T\mathcal A$. ODE uniqueness is preserved and streaming is retained.

### 5.2 PD-stabilized conditional flow (exact closed-form marginals)
Conditional field:

$$f_\xi(a,u,t) = \ddot\xi(t) - k_p(a-\xi(t)) - k_d(u-\dot\xi(t))$$

Error dynamics: $\ddot e + k_d\dot e + k_p e = 0$.

**Critical damping** $k_p=\omega^2$, $k_d=2\omega$ gives the transition matrix

$$\begin{bmatrix}e(t)\\\dot e(t)\end{bmatrix} = \Phi(t)\begin{bmatrix}e_0\\\dot e_0\end{bmatrix},\qquad \Phi(t) = e^{-\omega t}\begin{bmatrix}(1+\omega t)I & tI\\ -\omega^2 t I & (1-\omega t)I\end{bmatrix}$$

$\Phi(t)$ is invertible ($\det = e^{-2\omega t} > 0$). Sampling $e_0\sim\mathcal N(0,\sigma_a^2 I)$ and $\dot e_0\sim\mathcal N(0,\sigma_u^2 I)$ therefore gives exact samples of $p_\xi(a,u\mid t)$ without an ODE solver. Lipman et al.'s CFM theorem then applies on $T\mathcal A$, so the optimal $f^*$ matches $p(a,\dot a\mid t,h)$ at every $t$.

Config fields:

| Field | Default | Meaning |
|---|---|---|
| `sfp_pd_omega` | `float`, **[DECISION]** default `= sfp_k` | natural frequency $\omega$; sweep $\{0.5, 1, 2\}\times$ default |
| `sfp_sigma_a` | `= sfp_sigma0` | initial position-error std |
| `sfp_sigma_u` | **[DECISION]** tune on toy (start: $\sigma_a\cdot\omega$) | initial velocity-error std |
| `sfp_velocity_scale` | **[DECISION]** `float \| "auto"` | divide $u$ by a fixed scale before it enters the network (velocities in flow-time units can be ≫1); `"auto"` = std of $\dot\xi$ over the dataset |
| `sfp_spline_smoothing` | `"none" \| "savgol" = "none"` | pre-smoothing for noisy demos |

### 5.3 Spline interpolation (mandatory)
Piecewise-linear $\xi$ gives a discontinuous $\dot\xi$, and $\ddot\xi$ is 0 everywhere except impulses at the knots. That makes the targets invalid. Therefore:
- Implement a batched, differentiable-free **natural cubic spline** in torch. The knots are the chunk's discrete actions at uniform times $t_j = j/(L-1)$ on $[0,1]$. Solve the tridiagonal system for second derivatives once per batch (Thomas algorithm, or `torch.linalg.solve` on the small $L\times L$ system).
- Return $\xi(t), \dot\xi(t), \ddot\xi(t)$ for any $t\in[0,1]$, shapes `(B,)`/`(B,Q)` as in the linear version.
- **[DECISION]** boundary condition: natural ($\ddot\xi=0$ at the ends) by default; optionally "not-a-knot".
- Optional pre-smoothing (Savitzky–Golay or a smoothing spline) for noisy teleop data (Push-T, RoboMimic). Jitter gets amplified twice in $\ddot\xi$.

### 5.4 Training (`compute_loss`, `sfp_method == "phase_space"`)
For each demo $\xi$:
1. Fit the cubic spline (after optional smoothing). Sample $t\sim\mathcal U[0.001, 1.0]$.
2. Evaluate $\xi(t), \dot\xi(t), \ddot\xi(t)$.
3. Sample $e_0\sim\mathcal N(0,\sigma_a^2 I)$ and $\dot e_0\sim\mathcal N(0,\sigma_u^2 I)$.
4. Propagate analytically:
   $$e(t) = e^{-\omega t}\big((1+\omega t)e_0 + t\dot e_0\big),\qquad \dot e(t) = e^{-\omega t}\big(-\omega^2 t\, e_0 + (1-\omega t)\dot e_0\big)$$
5. Inputs and target:
   $$a = \xi(t)+e(t),\quad u = \dot\xi(t)+\dot e(t),\quad f_{\text{target}} = \ddot\xi(t) - \omega^2 e(t) - 2\omega\dot e(t)$$
6. Feed $[a, u]$ (channel dim `2 * action_dim`) to the network and minimize $\mathcal L_{\text{CFM-2nd}} = \lVert f_\theta(a,u,t\mid h) - f_{\text{target}}\rVert_2^2$.

Implement steps 3–5 as `sample_pd_cfm_inputs_and_targets(xi, dxi, ddxi, time, omega, sigma_a, sigma_u)`, mirroring `sample_cfm_inputs_and_targets`.

### 5.5 Inference with coupled RK4
- **Initialization:**
  - Episode start ($t=0$): $a_0$ = initial action/state. $u_0 = 0$, or a finite difference of the initial proprioceptive states (`sfp_u0_mode: "zero" | "finite_diff"`).
  - Between chunks: $u_0 = u_{\text{prev}}$, the final integrated velocity, or the measured $(a_{\text{last}}-a_{\text{second\_last}})/\Delta t$ (`sfp_u_carry_mode: "integrated" | "measured"`).
  - The policy stores both `_prev_action_state` and `_prev_velocity_state`. The velocity must correspond to the last **executed** action, so record the per-step $u$ alongside the chunk.
- **Coupled RK4 step** on the vector ODE $(a,u)$:
  $$\begin{aligned}
  k_{1,a}&=u_n, & k_{1,u}&=f_\theta(a_n,u_n,t_n)\\
  k_{2,a}&=u_n+\tfrac{\Delta t}{2}k_{1,u}, & k_{2,u}&=f_\theta(a_n+\tfrac{\Delta t}{2}k_{1,a},\,u_n+\tfrac{\Delta t}{2}k_{1,u},\,t_n+\tfrac{\Delta t}{2})\\
  k_{3,a}&=u_n+\tfrac{\Delta t}{2}k_{2,u}, & k_{3,u}&=f_\theta(a_n+\tfrac{\Delta t}{2}k_{2,a},\,u_n+\tfrac{\Delta t}{2}k_{2,u},\,t_n+\tfrac{\Delta t}{2})\\
  k_{4,a}&=u_n+\Delta t\,k_{3,u}, & k_{4,u}&=f_\theta(a_n+\Delta t\,k_{3,a},\,u_n+\Delta t\,k_{3,u},\,t_n+\Delta t)
  \end{aligned}$$
  $$a_{n+1}=a_n+\tfrac{\Delta t}{6}(k_{1,a}+2k_{2,a}+2k_{3,a}+k_{4,a}),\qquad u_{n+1}=u_n+\tfrac{\Delta t}{6}(k_{1,u}+2k_{2,u}+2k_{3,u}+k_{4,u})$$
- Each $a_{n+1}$ is streamed as soon as its step completes.
- **Toy-specific note:** if all demos share $\xi(0)$ and $u_0$ is set deterministically (e.g. $u_0=0$ at a symmetric start), $f^*$ is symmetric there and sampling degenerates. Multimodality evaluation on the toy therefore samples $a_0\sim\mathcal N(\xi(0),\sigma_a^2)$ and $u_0\sim\mathcal N(\cdot,\sigma_u^2)$, exactly as the paper samples $a_0\sim\mathcal N(a_{\text{prev}},\sigma_0^2)$ for Fig. 4d.

### 5.6 Tests (`test_phase_space.py`)
- $\Phi(0)=I$.
- $\Phi(t)$ matches `torch.matrix_exp` of $\begin{bmatrix}0&1\\-\omega^2&-2\omega\end{bmatrix}t$.
- Closed-form $(e,\dot e)$ satisfies $\ddot e+2\omega\dot e+\omega^2 e=0$ (finite differences).
- With $f_\theta := f_\xi$ (oracle), coupled RK4 from $(\xi(0),\dot\xi(0))$ tracks $\xi$ to integration error.
- Empirical covariance of sampled $(e(t),\dot e(t))$ matches $\Phi\,\mathrm{diag}(\sigma_a^2,\sigma_u^2)\,\Phi^\top$.

---

## 6. Toy benchmark (`toy/`, CPU)

### 6.1 Datasets
- **T1 — 1D S/Ƨ crossing (paper Fig. 4).** $\xi_\pm(t) = \pm A\sin(2\pi t)$, $t\in[0,1]$, $A=1$, discretized to $L$ knots (default $L=33$). The branches cross at $t=0.5$ with velocities $\mp 2\pi A$. No observation: $h$ is a constant.
- **T2 — 2D X-crossing.** $\xi_1$: $(-1,-1)\to(1,1)$, $\xi_2$: $(-1,1)\to(1,-1)$, crossing at the origin at $t=0.5$. Distinct starts mean the crossing is the *only* ambiguity. Baseline is expected to "bounce" (">" / "<" shapes).
- **T3 (optional) — 2D curved crossing.** Two smooth 2D curves (S-like and 2-like) crossing at least once at equal $t$, with non-collinear velocities.
- Optional jitter: add i.i.d. noise to the knots to emulate teleop. This tests the Method B smoothing claim.

### 6.2 Models and methods
- Shared MLP backbone. Inputs: state features + sinusoidal time embedding. 3×256, Mish.
- Variants:
  - **baseline** (1st-order SFP; must qualitatively reproduce paper Fig. 4: marginals match, samples form Ɛ/3);
  - **A** ($m\in\{1,2,3\}$, absolute/relative);
  - **B** (PD phase-space).
- Same training budget (steps, batch size, LR) for every variant.
- Integrate with RK4. `dt = 1/(L-1)` unless swept.

### 6.3 Metrics
1. **Crossing fidelity** (primary, T1). Fraction of sampled trajectories that switch sign across $t=0.5$, i.e. sign on $(0,0.5)$ ≠ sign on $(0.5,1)$. Demos score 1.0, Ɛ/3 score 0. For T2: fraction that ends at the diagonal-opposite corner.
2. **Nearest-demo distance.** Mean L2 (and DTW) from each sample to its nearest demo. Also the fraction within a tube of radius $3\sigma$.
3. **Marginal match.** Per-$t$ 1D Wasserstein-1 between the sampled $a(t)$ and the data marginal (mixture of $\mathcal N(\xi_i(t),\sigma_t^2)$), averaged over $t$. All methods should stay low; this checks that A and B do not break the paper's guarantee.
4. **Mode balance.** Fraction per mode (target 0.5/0.5).
5. **Smoothness.** Mean $\lVert\Delta^2 a\rVert$ (jerk proxy) and velocity-kink count.
6. **Cost.** Network evaluations per action, wall-clock per action (CPU).

### 6.4 Figures (paper-style, `docs/results/`)
- For each method: demos | learned marginal density | learned field (baseline: $v(a,t)$ streamlines; B: phase portrait at selected $t$) | samples colored by initial sign.
- Bar or table of the metrics across methods and seeds (≥3 seeds).

---

## 7. LeRobot experiments (Push-T, GPU)

### 7.1 Protocol (follow paper §6)
- **Task:** Push-T with **image** input, action imitation (paper Table 5; reference SFP: 82.5% avg / 87.0% max, 8.8 ms). Optional: Push-T state input, RoboMimic Can.
- Report the **average of the 5 best checkpoints** and the **max**, as in Chi et al. Use 50 eval episodes per checkpoint and the same seeds across variants.
- Latency per action (ms). RK4 is 4× network evals per step and history adds input width, so report both.
- Keep chunk size and execution horizon equal across variants. Paper App. D found chunk 8 best.

### 7.2 Runs

| ID | Variant | Notes |
|---|---|---|
| B-0 | Baseline, Euler | `sfp_integrator=euler`; reproduces the original SFP |
| B-1 | Baseline, RK4 | **done**; results to be added in §7.3 |
| A-1 | Method A, $m=2$, absolute, $\sigma_{\text{hist}}=0.75\sigma_0$, $p_{\text{drop}}=0.1$ | main run |
| A-2 | $m\in\{1,3\}$ | history length ablation |
| A-3 | $\sigma_{\text{hist}}\in\{0, 0.5, 1.0\}\sigma_0$ | $0$ demonstrates causal confusion |
| A-4 | $p_{\text{drop}}\in\{0, 0.2\}$ | dropout ablation |
| A-5 | `relative`, `both` | representation ablation |
| A-6 | history in `global_cond` only (static) | shows that within-chunk crossings need dynamic conditioning |
| B-2 *(stretch)* | Method B on Push-T, with and without Savitzky–Golay smoothing | expected to suffer from noisy $\ddot\xi$ |

### 7.3 Results table (to fill)

| ID | Avg (5 best) | Max | Latency / action |
|---|---|---|---|
| Paper SFP (Table 5) | 82.5% | 87.0% | 8.8 ms |
| B-0 | | | |
| B-1 (RK4) | *add from results image* | | |
| A-1 | | | |
| … | | | |

---

## 8. Milestones and order of work

1. **M0 — Repo hygiene** ✅ reorganized layout, `.gitignore`, SPEC, README.
2. **M1 — Groundwork:**
   - add `configuration_streaming_flow.py`;
   - add `install_policy.sh`;
   - add the integrator switch, method selector and `interpolation.py` (linear + cubic spline);
   - add interpolation tests;
   - add the RK4 baseline results to `docs/results/`.
3. **M2 — Toy benchmark baseline:** datasets T1/T2, MLP, 1st-order SFP, metrics and plots. Reproduce paper Fig. 4 (Ɛ/3).
4. **M3 — Method B on toy:** PD-CFM sampler, coupled RK4, tests, sweep of $\omega,\sigma_u$. Target crossing fidelity ≈ 1.0 on T1/T2.
5. **M4 — Method A on toy:** history sampler with noise and dropout, buffer inference, tests. Compare against baseline and B.
6. **M5 — Method A in LeRobot:** config fields, UNet input width, `compute_loss`, rolling-buffer RK4 inference, policy buffer carry-over, tests. Then run A-1.
7. **M6 — LeRobot ablations** A-2…A-6 (+ B-0 for reference).
8. **M7 (stretch) — Method B in LeRobot** (B-2).
9. **M8 — Write-up:** figures and tables in `docs/results/`, comparison table (overview's final section) filled with measured numbers.

---

## 9. Acceptance criteria

- `sfp_method="baseline"` reproduces the existing RK4 model exactly and loads old checkpoints.
- All unit tests in `tests/` pass on CPU.
- **Toy:** the baseline shows Ɛ/3 compositions (crossing fidelity ≈ 0). Method B **and** Method A reach high crossing fidelity (≥ 0.9). Per-$t$ marginal W1 for A and B is no worse than 1.5× baseline.
- **Push-T:** Method A (A-1) is evaluated against B-0/B-1 under an identical protocol, and the latency overhead is reported. Ablation A-3 with $\sigma_{\text{hist}}=0$ is run to check the causal-confusion claim.
- Every number in the write-up traces back to a config and checkpoint in `outputs/` (git-ignored) and a figure or table in `docs/results/`.

---

## 10. Open decisions (defaults proposed above)

1. History noise at inference: clean buffer (default) vs. noised.
2. $\omega$ default relative to $k$, and the $\sigma_u$ value.
3. Velocity input scaling for Method B.
4. Spline boundary condition (natural vs. not-a-knot).
5. Whether Method B is ported to LeRobot (stretch, M7) or stays toy-only.
