# Streaming Flow Policy: Resolving Trajectory Crossings

KAIST CS572 (Intelligent Robotics) project. It builds on *Streaming Flow Policy* (Jiang et al., CoRL 2025).

A first-order SFP cannot reproduce demonstrations that cross: the paper's "S"/"Ƨ" → "Ɛ"/"3" failure. This project implements and evaluates two fixes:

- **Method A: Dynamic Action History Conditioning.** The velocity field conditions on the last *m* actions with training noise/dropout and a frozen rolling buffer (`toy/` + LeRobot / Push-T).
- **Method B: 2nd-Order Phase-Space Flow.** A PD-stabilized acceleration field on $(a, \dot a)$ using $C^2$ cubic splines (`toy/` benchmark).

See [`SPEC.md`](SPEC.md) for the specification, [`docs/improvement_method_overview.md`](docs/improvement_method_overview.md) for the method design, and [`docs/progress.md`](docs/progress.md) for milestone status.

## Layout

| Path | Contents |
|---|---|
| `SPEC.md` | Specification, architecture decisions, and Push-T §7.3 results |
| `docs/paper/` | Original paper |
| `docs/improvement_method_overview.md` | Method A / Method B design |
| `docs/results/` | Toy & Push-T result figures and comparison tables |
| `policies/streaming_flow/` | LeRobot policy package (Baseline + Method A; `euler`, `rk2`, `rk4`) |
| `toy/` | Standalone CPU toy benchmark (T1, T1-sin, T2, T3, jitter ablation) |
| `scripts/`, `configs/`, `tests/` | LeRobot install & Push-T scripts, YAML configs, CPU unit tests |

## Key Results

- **Toy Benchmark (3 seeds, [`docs/results/toy_comparison.md`](docs/results/toy_comparison.md)):**
  - **Baseline** reproduces the paper's "Ɛ"/"3" and `>`/`<` crossing failures (`0.0013` T1 fidelity, `0.0000` T2 fidelity).
  - **Method B (PD Phase-Space)** achieves **`1.0000`** crossing fidelity on both T1 and T2 with `0.46×`–`0.48×` clean-marginal W1 vs baseline, but degrades to `0.7933` under $\sigma_{\text{jitter}}=0.03$ demo noise unless Savitzky–Golay pre-smoothing is applied (`0.9147`).
  - **Method A (History Conditioning, `m=3, relative`)** achieves **`0.9967`** T1 fidelity and **`1.0000`** T2 fidelity, and stays at **`0.9987`** under $\sigma_{\text{jitter}}=0.03$ noise.
- **Push-T Benchmark (RTX 5090, 50 episodes/checkpoint, [`docs/results/pusht_comparison.md`](docs/results/pusht_comparison.md)):**
  - Both `baseline` and `A-1` exceed the Paper SFP Table 5 reference (`82.5%` avg / `87.0%` max coverage).
  - **`A-1-euler`** achieves the highest peak coverage (**`94.15%`** at 15k) and highest 20k binary success rate (**`50.00%`** vs baseline **`44.00%`**) at `2.22 ms/action` (`+0.02 ms` over baseline).
  - **Euler** dominates the accuracy–latency Pareto frontier over RK2 (`1.9×` slower) and RK4 (`3.7×` slower).

## Installation & Testing

Run the standalone CPU test suite (`51 passed, 1 skipped` without LeRobot installed):

```bash
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/pytest
```

Install the policy package into a LeRobot checkout using [`scripts/install_policy.sh`](scripts/install_policy.sh):

```bash
./scripts/install_policy.sh <lerobot_root>          # symlink mode (clean target)
./scripts/install_policy.sh <lerobot_root> --files  # non-destructive file mode
```
