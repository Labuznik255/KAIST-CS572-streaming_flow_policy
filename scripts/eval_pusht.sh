#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/eval_pusht.sh <checkpoint_pretrained_dir> <integrator: euler|rk2|rk4> [n_episodes] [seed] [--dry-run]

Evaluates a saved Push-T checkpoint under the chosen ODE integrator.
Environment overrides:
  LEROBOT_ROOT  Path to local LeRobot checkout (default: ../lerobot)
  OUTPUT_DIR    Optional eval output directory (default: <checkpoint_dir>/eval_<integrator>)
  GPU_ID        CUDA device index (default: 0)
EOF
}

if [[ $# -lt 2 ]]; then
  usage >&2
  exit 1
fi

CHECKPOINT_DIR="$1"
INTEGRATOR="$2"
shift 2

if [[ "${INTEGRATOR}" != "euler" && "${INTEGRATOR}" != "rk2" && "${INTEGRATOR}" != "rk4" ]]; then
  echo "Error: integrator must be 'euler', 'rk2', or 'rk4', got '${INTEGRATOR}'." >&2
  exit 1
fi

N_EPISODES="50"
SEED="1000"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      if [[ "${N_EPISODES}" == "50" ]] && [[ "$1" =~ ^[0-9]+$ ]] && [[ $# -ge 1 ]]; then
        N_EPISODES="$1"
        shift
        if [[ $# -gt 0 ]] && [[ "$1" =~ ^[0-9]+$ ]]; then
          SEED="$1"
          shift
        fi
      else
        usage >&2
        exit 1
      fi
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LEROBOT_ROOT="${LEROBOT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)/lerobot}"
GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-${CHECKPOINT_DIR}/eval_${INTEGRATOR}_seed${SEED}}"

CMD=(
  lerobot-eval
  --policy.path="${CHECKPOINT_DIR}"
  --policy.device=cuda
  --policy.sfp_integrator="${INTEGRATOR}"
  --env.type=pusht
  --env.observation_width=96
  --env.observation_height=96
  --eval.n_episodes="${N_EPISODES}"
  --eval.batch_size=1
  --eval.use_async_envs=false
  --seed="${SEED}"
  --output_dir="${OUTPUT_DIR}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "LEROBOT_ROOT=${LEROBOT_ROOT}"
  echo "CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONPATH=${LEROBOT_ROOT}/src ${CMD[*]}"
  exit 0
fi

if [[ ! -d "${LEROBOT_ROOT}/src/lerobot" ]]; then
  echo "Error: LeRobot checkout not found at ${LEROBOT_ROOT}" >&2
  exit 1
fi

if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Error: Checkpoint directory not found at ${CHECKPOINT_DIR}" >&2
  exit 1
fi

cd "${LEROBOT_ROOT}"
export PYTHONPATH="${LEROBOT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
exec "${CMD[@]}"
