# Streaming Flow Policy: Resolving Trajectory Crossings

KAIST CS572 (Intelligent Robotics) project. It builds on *Streaming Flow Policy* (Jiang et al., CoRL 2025).

A first-order SFP cannot reproduce demonstrations that cross: the paper's "S"/"Ƨ" → "Ɛ"/"3" failure. This project tests two fixes:

- **Method A: Dynamic Action History Conditioning.** The velocity field also sees the last *m* actions (LeRobot / Push-T).
- **Method B: 2nd-Order Phase-Space Flow.** A PD-stabilized acceleration field on (a, ȧ) (1D/2D toy benchmark).

See [`SPEC.md`](SPEC.md) for the full plan and [`docs/improvement_method_overview.md`](docs/improvement_method_overview.md) for the method design.

## Layout

| Path | Contents |
|---|---|
| `SPEC.md` | Specification of everything to implement and evaluate |
| `docs/paper/` | Original paper |
| `docs/improvement_method_overview.md` | Method A / Method B design |
| `docs/results/` | Result figures and tables |
| `policies/streaming_flow/` | LeRobot policy package (currently: SFP with RK4 integration) |
| `toy/` | Standalone CPU toy benchmark *(planned)* |
| `scripts/`, `configs/`, `tests/` | Training/eval wrappers, configs, unit tests *(planned)* |

## Using the LeRobot policy

`policies/streaming_flow/` uses relative imports and must live inside a LeRobot checkout:

```bash
ln -s "$(pwd)/policies/streaming_flow" <lerobot_root>/src/lerobot/policies/streaming_flow
```

`configuration_streaming_flow.py` must be added next to the modeling file (see SPEC §2.1).
