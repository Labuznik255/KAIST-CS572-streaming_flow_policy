#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/train_pusht.sh <variant> [--dry-run]

Variants (SPEC §7.2):
  baseline      1st-order SFP baseline (B-0/B-0.5/B-1 shared checkpoint)
  A-1           Method A default (m=2, absolute, sigma_hist=0.75*sigma0, p_drop=0.1)
  A-2-m1        Method A ablation: m=1
  A-2-m3        Method A ablation: m=3
  A-3-n0        Method A ablation: sigma_hist=0.0 (causal confusion test)
  A-3-n05       Method A ablation: sigma_hist=0.5*sigma0
  A-3-n10       Method A ablation: sigma_hist=1.0*sigma0
  A-4-d0        Method A ablation: dropout_p=0.0
  A-4-d2        Method A ablation: dropout_p=0.2
  A-5-rel       Method A ablation: relative representation
  A-5-both      Method A ablation: absolute + relative representation
  A-5-rel-decay Method A ablation: relative + exponential history noise decay
  A-6-static    Method A ablation: static global_cond history conditioning

Environment overrides:
  LEROBOT_ROOT     Path to local LeRobot checkout (default: ../lerobot)
  OUTPUT_ROOT      Base output directory (default: ./outputs/pusht)
  DATASET_REPO_ID  LeRobot dataset repo id (default: lerobot/pusht_image)
  POLICY_TYPE      Registered policy type (default: streaming_flow_v2)
  GPU_ID           CUDA device index (default: 0)
  STEPS            Training steps (default: 20000)
  BATCH_SIZE       Batch size (default: 256)
  EVAL_EPISODES    Eval episodes per checkpoint (default: 50)
  SEED             Random seed (default: 1000)
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

VARIANT="$1"
shift
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
if [[ $# -gt 0 ]]; then
  usage >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LEROBOT_ROOT="${LEROBOT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)/lerobot}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/pusht}"
DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot/pusht_image}"
POLICY_TYPE="${POLICY_TYPE:-streaming_flow_v2}"
GPU_ID="${GPU_ID:-0}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
SEED="${SEED:-1000}"

METHOD_ARGS=()
case "${VARIANT}" in
  baseline)
    METHOD_ARGS=(--policy.sfp_method=baseline)
    ;;
  A-1)
    METHOD_ARGS=(
      --policy.sfp_method=history
      --policy.sfp_history_len=2
      --policy.sfp_history_repr=absolute
      --policy.sfp_history_cond_mode=dynamic
      --policy.sfp_history_noise_scale=0.75
      --policy.sfp_history_noise_decay=false
      --policy.sfp_history_dropout_p=0.1
      --policy.sfp_history_dropout_mode=copy_current
      --policy.sfp_history_use_past_actions=true
    )
    ;;
  A-2-m1)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=1 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-2-m3)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=3 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-3-n0)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.0 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-3-n05)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.5 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-3-n10)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=1.0 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-4-d0)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.0)
    ;;
  A-4-d2)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.2)
    ;;
  A-5-rel)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=relative --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-5-both)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=both --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.1)
    ;;
  A-5-rel-decay)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=relative --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_noise_decay=true --policy.sfp_history_dropout_p=0.1)
    ;;
  A-6-static)
    METHOD_ARGS=(--policy.sfp_method=history --policy.sfp_history_len=2 --policy.sfp_history_repr=absolute --policy.sfp_history_cond_mode=static --policy.sfp_history_noise_scale=0.75 --policy.sfp_history_dropout_p=0.1)
    ;;
  *)
    echo "Error: Unknown variant '${VARIANT}'." >&2
    usage >&2
    exit 1
    ;;
esac

OUT_DIR="${OUTPUT_ROOT}/${VARIANT}_seed${SEED}"

CMD=(
  lerobot-train
  --policy.type="${POLICY_TYPE}"
  --policy.device=cuda
  --policy.push_to_hub=false
  --policy.chunk_size=16
  --policy.n_obs_steps=2
  --policy.n_action_steps=8
  --policy.use_previous_action_alignment=true
  --policy.freeze_vision_encoder=false
  --policy.use_separate_rgb_encoder_per_camera=true
  --policy.sfp_num_train_points=8
  --policy.sfp_sigma0=0.4
  --policy.sfp_k=10.0
  --policy.sfp_use_adaptive_freq=true
  --policy.sfp_use_step_scaling=true
  --policy.sfp_clamp_freq_during_training=false
  --policy.sfp_clamp_freq_during_eval=true
  --policy.down_dims="[256,512,1024]"
  --policy.embedding_dim=256
  --policy.kernel_size=5
  --policy.updownsample_type=linear
  --policy.vision_backbone=resnet18
  --policy.image_feature_dim=512
  --policy.image_dropout=0.1
  --policy.use_group_norm=true
  --env.observation_width=96
  --env.observation_height=96
  --env.type=pusht
  --dataset.repo_id="${DATASET_REPO_ID}"
  --dataset.image_transforms.enable=false
  --seed="${SEED}"
  --batch_size="${BATCH_SIZE}"
  --steps="${STEPS}"
  --eval_freq=5000
  --eval.batch_size=1
  --eval.n_episodes="${EVAL_EPISODES}"
  --eval.use_async_envs=false
  --save_checkpoint=true
  --save_freq=5000
  --log_freq=100
  --wandb.enable=false
  --output_dir="${OUT_DIR}"
  "${METHOD_ARGS[@]}"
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

cd "${LEROBOT_ROOT}"
export PYTHONPATH="${LEROBOT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
exec "${CMD[@]}"
