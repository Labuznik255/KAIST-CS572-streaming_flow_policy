Standard Streaming Flow Policy (SFP) models trajectories using a first-order ordinary differential equation (ODE) in action space, $\dot{a}(t) = v_\theta(a(t), t \mid h)$. Because the observation history $h$ is frozen for the duration of an open-loop action chunk, the vector field depends only on $(a, t)$. By the Picard–Lindelöf uniqueness theorem, integral curves of a smooth first-order ODE cannot cross at the same point $`(a^*, t^*)`$. Consequently, when two training demonstrations intersect (such as the "S" and "2" trajectories), the learned flow matches the per-timestep marginal distributions but merges or deflects the branches at the intersection, producing invalid trajectory compositions ("E" and "3").

Both **Method A** and **Method B** solve this by lifting the dynamics into an augmented state space where the crossing demonstrations become geometrically disjoint.

---

## Method A: Dynamic Action History Conditioning

Method A breaks the Markovian bottleneck by conditioning the velocity network on a short sliding window of the $m$ most recent actions (typically $m = 2$). Even if two trajectories occupy the same position $`a^*`$ at time $`t^*`$, their preceding actions $`a(t^* - \Delta t)`$ and $`a(t^* - 2\Delta t)`$ lie on different incoming branches, disambiguating which mode to follow.

### 1. Mathematical Formulation

Instead of predicting velocity from the current action alone, the velocity field takes the current action together with its recent history:


```math
H_a(t) = \big[a(t - \Delta t),\; a(t - 2\Delta t),\; \dots,\; a(t - m\Delta t)\big] \in \mathcal{A}^m
```

```math
\frac{da}{dt} = v_\theta\big(a(t),\; H_a(t),\; t \mid h\big)
```

Using relative displacements $\Delta a_i(t) = a(t) - a(t - i\Delta t)$ instead of (or alongside) raw past coordinates is also valid and gives the network direct finite-difference estimates of local velocity and curvature.

### 2. Training Procedure (Conditional Flow Matching + Regularization)

For each demonstration trajectory $\xi: [0, 1] \to \mathcal{A}$ and sampled continuous timestamp $t \sim \mathcal{U}[0.001, 1.0]$ in `compute_loss`:

1. **Current state and target velocity:** Interpolate the demonstration at $t$ using `linearly_interpolate_trajectory` to get $\xi(t)$ and $\dot{\xi}(t)$. Sample the stabilized tube perturbation and target velocity exactly as in standard SFP:

$$e_0 = \sigma_0 e^{-kt}\epsilon_0, \quad \epsilon_0 \sim \mathcal{N}(0, I)$$


$$a_{\text{noised}}(t) = \xi(t) + e_0, \qquad v_{\text{target}}(t) = \dot{\xi}(t) - k e_0$$


2. **Historical points:** Evaluate `linearly_interpolate_trajectory` at lagged timestamps $`t_i = \max(0,\, t - i \cdot \Delta t)`$ for $i = 1, \dots, m$ to obtain $\xi(t_i)$. (If `batch[ACTION]` includes pre-chunk past actions via `action_delta_indices`, you can index into those past actions for $t - i\Delta t < 0$ instead of clamping to $0$.)
3. **History noise & dropout (preventing causal confusion):** Never feed noise-free ground-truth history $\xi(t_i)$ directly into the network. If the history is noiseless, the network can extrapolate $\dot{\xi}(t) \approx (\xi(t) - \xi(t-\Delta t)) / \Delta t$ and ignore visual/state observations $h$, causing severe closed-loop drift at inference time. To prevent this:
* Add independent Gaussian noise to each historical action:

$$\tilde{a}(t - i\Delta t) = \xi(t_i) + \sigma_{\text{hist}}\epsilon_i, \qquad \epsilon_i \sim \mathcal{N}(0, I)$$



where $\sigma_{\text{hist}} \approx 0.5\sigma_0$ to $1.0\sigma_0$ (tuned on validation rollouts).
* Optionally apply **history dropout** (with probability $p_{\text{drop}} \in [0.1, 0.2]$, replace $`\tilde{H}_a(t)`$ with copies of $a_{\text{noised}}(t)$ or zeros) so the policy remains robust at episode start and stays grounded in visual observations.


4. **Loss:** Minimize the standard MSE loss between $`v_\theta(a_{\text{noised}}(t), \tilde{H}_a(t), t \mid h)`$ and $v_{\text{target}}(t)$.



### 3. Architectural Integration into `modeling_streaming_flow_RK4.py`

A critical design distinction exists between **static** and **dynamic** conditioning:

* **Why static `global_cond` alone is insufficient:** In `StreamingFlowModel.integrate_actions`, `normalized_cond` is computed once *before* the integration loop and stays fixed for all `n_action_steps`. Injecting past actions only into `global_cond` helps disambiguate crossings that occur *between* chunks, but fails if two trajectories cross *inside* an open-loop chunk.


* **Dynamic channel-concatenation (recommended):** Modify `AdaptiveStreamingFlowUnet.__init__` so the input channel dimension `all_dims[0]` is `(m + 1) * action_dim`, while `final_conv` still outputs `action_dim`. Concatenate `[a(t), a(t-\Delta t), ..., a(t-m\Delta t)]` along the channel axis to form `sample` of shape `(B, 1, (m+1) * action_dim)`. This keeps `torch.compile` compatibility, leaves the FiLM conditioning path untouched, and lets the history update dynamically at every integration step.



### 4. Inference with RK4

Maintain a rolling buffer of the last $m$ executed/integrated actions $B_n = [a_{n-1}, a_{n-2}, \dots, a_{n-m}]$. At episode start, left-pad $B_0$ with `init_action`; across consecutive chunks, carry over the last $m$ actions actually committed to the environment (extending `_prev_action_state` to a `deque(maxlen=m)`).

At each integration step `step_idx` ($t_n = n\Delta t$), hold the past buffer $B_n$ fixed during the four RK4 sub-stages and integrate only the current action $a_n$:


```math
k_1 = v_\theta(a_n,\, B_n,\, t_n \mid h)
```

```math
k_2 = v_\theta\!\left(a_n + \tfrac{\Delta t}{2} k_1,\, B_n,\, t_n + \tfrac{\Delta t}{2} \mid h\right)
```

```math
k_3 = v_\theta\!\left(a_n + \tfrac{\Delta t}{2} k_2,\, B_n,\, t_n + \tfrac{\Delta t}{2} \mid h\right)
```

```math
k_4 = v_\theta\!\left(a_n + \Delta t\, k_3,\, B_n,\, t_n + \Delta t \mid h\right)
```

$$a_{n+1} = a_n + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

After computing $a_{n+1}$, shift the rolling buffer to $B_{n+1} = [a_n, a_{n-1}, \dots, a_{n-m+1}]$, append $a_{n+1}$ to the chunk, and proceed to the next step.

---

## Method B: 2nd-Order Phase-Space Flow (PD-Stabilized Acceleration Flow)

From a control-theoretic perspective, Method B resolves intersections by lifting the dynamics from the configuration space $\mathcal{A}$ to the **tangent bundle (phase space)** $T\mathcal{A}$, tracking both action position $a(t)$ and action velocity $u(t) = \dot{a}(t)$.

### 1. Mathematical Formulation

Define the augmented phase-space state $`x(t) = \begin{bmatrix} a(t) \\ u(t) \end{bmatrix} \in \mathcal{A} \times T\mathcal{A}`$. Instead of learning a velocity field, the neural network $f_\theta$ learns an **acceleration field** governing a coupled second-order ODE:


```math
\frac{d}{dt} \begin{bmatrix} a(t) \\ u(t) \end{bmatrix} = \begin{bmatrix} u(t) \\ f_\theta\big(a(t), u(t), t \mid h\big) \end{bmatrix}
```

If two trajectories $\xi_1$ and $\xi_2$ intersect at $`\xi_1(t^*) = \xi_2(t^*)`$ from different directions, their velocities differ ($`\dot{\xi}_1(t^*) \neq \dot{\xi}_2(t^*)`$). Thus, their phase-space curves $`(\xi_1(t), \dot{\xi}_1(t))`$ and $`(\xi_2(t), \dot{\xi}_2(t))`$ **never intersect**, preserving ODE uniqueness while retaining continuous-time streaming.

### 2. PD-Stabilized Conditional Flow (Exact Closed-Form Marginals)

In first-order SFP, stabilization uses a proportional (P) feedback law $\dot{e} = -ke$. In second-order SFP, stabilizing both position error $e(t) = a(t) - \xi(t)$ and velocity error $\dot{e}(t) = u(t) - \dot{\xi}(t)$ requires a **PD feedback law**:


```math
f_\xi(a, u, t) = \underbrace{\ddot{\xi}(t)}_{\text{feedforward accel.}} - \underbrace{k_p\big(a - \xi(t)\big)}_{\text{proportional term}} - \underbrace{k_d\big(u - \dot{\xi}(t)\big)}_{\text{derivative damping}}
```

This induces linear, time-invariant error dynamics:


$$\ddot{e}(t) + k_d \dot{e}(t) + k_p e(t) = 0$$

Choosing **critical damping** $k_p = \omega^2$ and $k_d = 2\omega$ (with natural frequency $\omega > 0$) eliminates oscillations and yields an exact, invertible closed-form state-transition matrix $\Phi(t)$:


```math
\begin{bmatrix} e(t) \\ \dot{e}(t) \end{bmatrix} = \Phi(t) \begin{bmatrix} e_0 \\ \dot{e}_0 \end{bmatrix}, \qquad \Phi(t) = e^{-\omega t} \begin{bmatrix} (1 + \omega t) I & t I \\ -\omega^2 t I & (1 - \omega t) I \end{bmatrix}
```

Because $\Phi(t)$ is an invertible linear diffeomorphism for all $t \in [0, 1]$:

* Sampling initial errors independently as $e_0 \sim \mathcal{N}(0, \sigma_a^2 I)$ and $`\dot{e}_0 \sim \mathcal{N}(0, \sigma_u^2 I)`$ analytically generates exact samples from the time-$`t`$ conditional phase-space tube $p_\xi(a, u \mid t)$ without running an ODE solver during training.
* Lipman et al.'s Conditional Flow Matching theorem applies directly on $T\mathcal{A}$, guaranteeing that the optimal learned field $`f^*`$ matches the true joint marginal distribution $p(a, \dot{a} \mid t, h)$ at every timestep $t$.



### 3. Why Spline Interpolation is Mandatory

Your existing `linearly_interpolate_trajectory` computes piecewise-linear segments between discrete actions. For piecewise-linear trajectories, the first derivative $\dot{\xi}(t)$ is discontinuous (piecewise constant) and the second derivative $\ddot{\xi}(t)$ is identically zero everywhere except for infinite impulses at the knots.

To compute valid training targets for Method B, you must replace linear interpolation with a **$C^2$-continuous cubic spline** (e.g., a natural cubic spline or B-spline fitted to the action chunk), which provides smooth, bounded analytical evaluations of:


$$\xi(t), \quad \dot{\xi}(t), \quad \text{and} \quad \ddot{\xi}(t) \quad \forall t \in [0, 1]$$

### 4. Training Algorithm (`compute_loss`)

For each demonstration trajectory $\xi$ in the batch:

1. Fit a cubic spline to the discrete sequence and sample $t \sim \mathcal{U}[0.001, 1.0]$.
2. Evaluate $\xi(t)$, $\dot{\xi}(t)$, and $\ddot{\xi}(t)$ from the spline.
3. Sample initial errors $e_0 \sim \mathcal{N}(0, \sigma_a^2 I)$ and $`\dot{e}_0 \sim \mathcal{N}(0, \sigma_u^2 I)`$.
4. Propagate them analytically to time $t$ via $\Phi(t)$:

```math
e(t) = e^{-\omega t}\big((1 + \omega t) e_0 + t \dot{e}_0\big)
```


```math
\dot{e}(t) = e^{-\omega t}\big(-\omega^2 t e_0 + (1 - \omega t) \dot{e}_0\big)
```


5. Construct perturbed phase-space inputs and the PD-stabilized target acceleration:

$$a = \xi(t) + e(t), \qquad u = \dot{\xi}(t) + \dot{e}(t)$$


$$f_{\text{target}} = \ddot{\xi}(t) - \omega^2 e(t) - 2\omega \dot{e}(t)$$


6. Feed the concatenated phase-space vector $[a, u]$ (channel dimension `2 * action_dim`) into the network and minimize:

```math
\mathcal{L}_{\text{CFM-2nd}} = \left\Vert{} f_\theta(a, u, t \mid h) - f_{\text{target}} \right\Vert{}_2^2
```



### 5. Inference with Coupled RK4

At inference time, maintain both the current action $a_n$ and velocity $u_n$:

* **Initialization:** At episode start ($t = 0$), set $a_0$ to the initial action/state and $u_0 = 0$ (or estimate $u_0$ from the finite difference of initial proprioceptive states). Between consecutive chunks, initialize $u_0$ from the final integrated velocity $u_{\text{prev}}$ (or the measured velocity $`(a_{\text{last}} - a_{\text{second\_last}}) / \Delta t`$).
* **Coupled RK4 step:** Integrate $`(a, u)`$ simultaneously as a single vector ODE:

```math
\begin{aligned} k_{1,a} &= u_n, & k_{1,u} &= f_\theta(a_n,\, u_n,\, t_n \mid h) \\ k_{2,a} &= u_n + \tfrac{\Delta t}{2} k_{1,u}, & k_{2,u} &= f_\theta\!\left(a_n + \tfrac{\Delta t}{2} k_{1,a},\; u_n + \tfrac{\Delta t}{2} k_{1,u},\; t_n + \tfrac{\Delta t}{2} \mid h\right) \\ k_{3,a} &= u_n + \tfrac{\Delta t}{2} k_{2,u}, & k_{3,u} &= f_\theta\!\left(a_n + \tfrac{\Delta t}{2} k_{2,a},\; u_n + \tfrac{\Delta t}{2} k_{2,u},\; t_n + \tfrac{\Delta t}{2} \mid h\right) \\ k_{4,a} &= u_n + \Delta t\, k_{3,u}, & k_{4,u} &= f_\theta\!\left(a_n + \Delta t\, k_{3,a},\; u_n + \Delta t\, k_{3,u},\; t_n + \Delta t \mid h\right) \end{aligned}
```


$$a_{n+1} = a_n + \frac{\Delta t}{6}(k_{1,a} + 2k_{2,a} + 2k_{3,a} + k_{4,a})$$


$$u_{n+1} = u_n + \frac{\Delta t}{6}(k_{1,u} + 2k_{2,u} + 2k_{3,u} + k_{4,u})$$



Each $a_{n+1}$ is streamed directly to the robot controller as soon as the step completes.

---

## Direct Comparison: Method A vs. Method B

| Aspect | Method A: Dynamic Action History | Method B: 2nd-Order Phase-Space Flow |
| --- | --- | --- |
| **Network Input / Output** | Input: $(m+1) \cdot D_a$ / Output: $D_a$ ($\dot{a}$) | Input: $2 \cdot D_a$ ($a, \dot{a}$) / Output: $D_a$ ($\ddot{a}$) |
| **Stabilization Law** | 1st-order P-control: $\dot{\xi} - k(a - \xi)$ | 2nd-order PD-control: $\ddot{\xi} - \omega^2(a - \xi) - 2\omega(\dot{a} - \dot{\xi})$ |
| **Trajectory Interpolation** | Works with existing piecewise-linear interpolation | Requires $C^2$ cubic spline interpolation for $\ddot{\xi}(t)$ |
| **Flow Matching Guarantee** | Approximate (past actions held fixed inside RK4 step) | Exact (invertible diffeomorphism $\Phi(t)$ on $T\mathcal{A}$) |
| **Smoothness of Motion** | $C^0$ / $C^1$ (can still exhibit sharp velocity kinks) | Intrinsically $C^1$ continuous velocity (smoother hardware execution) |
| **Primary Failure Mode** | Causal confusion if $\sigma_{\text{hist}}$ is too small | Noisy $\ddot{\xi}(t)$ targets if human teleoperation demos are jittery |
| **Best Role in Your Project** | Primary drop-in upgrade for LeRobot / Push-T (GPU) | Principled control-theory baseline on 1D/2D Toy benchmarks (CPU) |

Note on noisy teleoperation datasets (such as Push-T or RoboMimic): human demonstrations often contain high-frequency jitter, which gets amplified twice when computing $\ddot{\xi}(t)$ for Method B unless you apply light smoothing (e.g., Savitzky–Golay filter or smoothing splines) prior to training. Method A avoids second derivatives altogether, which is why pairing **Method B on the clean Toy benchmark** with **Method A on the noisy LeRobot benchmark** gives you both theoretical depth and reliable empirical gains.
