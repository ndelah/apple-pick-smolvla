#!/usr/bin/env bash
# Runs INSIDE the HF Jobs container (or the lelab-cpu container for the CPU smoke test).
# submit.py ships this file plus validate.py, prepare_base.py and offline_check.py
# into the job and sets the variables below.
#
#   1 install    ffmpeg + lerobot[smolvla,training]==0.6.0 (CUDA 12.8 torch)   SKIP_INSTALL=1 skips
#   2 validate   the dataset (stops the job on FAIL)
#   3 base       smolvla_base with its config renamed to our camera / 7 values
#   4 train      lerobot-train, pushes the final checkpoint to MODEL_REPO
#   5 check      offline_check.py on the trained checkpoint, uploaded next to it
set -euo pipefail

: "${DATASET:?set DATASET}"
: "${MODEL_REPO:?set MODEL_REPO}"
STEPS="${STEPS:-300}"
BATCH="${BATCH:-16}"
SAVE_FREQ="${SAVE_FREQ:-$STEPS}"
LOG_FREQ="${LOG_FREQ:-25}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEVICE="${DEVICE:-cuda}"
PUSH="${PUSH:-1}"                       # 0 = keep everything local (smoke test)
CKPT_TO_HUB="${CKPT_TO_HUB:-false}"     # true = push every SAVE_FREQ checkpoint, not just the last
BASE_MODEL="${BASE_MODEL:-lerobot/smolvla_base}"
EXPECT_TASK="${EXPECT_TASK:-}"
CHECK_EPISODES="${CHECK_EPISODES:-}"    # e.g. "48 49" once there are held-out episodes
CHECK_MAX_SAMPLES="${CHECK_MAX_SAMPLES:-40}"
WORK="${WORK:-/work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
JOB_NAME="${JOB_NAME:-smolvla_$(basename "$DATASET")}"

step() { printf '\n========== %s  (%s)\n' "$1" "$(date -u +%H:%M:%S)"; }
mkdir -p "$WORK"

step "1/5 install"
if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
  if ! command -v ffmpeg >/dev/null; then
    (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ffmpeg >/dev/null) \
      || echo "WARN: could not install ffmpeg"
  fi
  uv pip install --system --quiet --torch-backend "${TORCH_BACKEND:-cu128}" \
    "lerobot[smolvla,training]==0.6.0" matplotlib
fi
python - <<'EOF'
import torch, lerobot, transformers
from importlib.metadata import version
print(f"lerobot {version('lerobot')}  torch {torch.__version__}  transformers {transformers.__version__}  "
      f"cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
EOF
# torchcodec needs system ffmpeg libraries; without them use PyAV (bundles its own).
VIDEO_BACKEND="${VIDEO_BACKEND:-$(command -v ffmpeg >/dev/null && echo torchcodec || echo pyav)}"
echo "video backend: $VIDEO_BACKEND"

step "2/5 validate $DATASET"
python "$HERE/validate.py" "$DATASET" ${EXPECT_TASK:+--expect-task "$EXPECT_TASK"} --json "$WORK/validate.json"

step "3/5 base model $BASE_MODEL"
rm -rf "$WORK/base"
python "$HERE/prepare_base.py" --base "$BASE_MODEL" --dataset "$DATASET" --out "$WORK/base"

step "4/5 train $STEPS steps, batch $BATCH"
rm -rf "$WORK/out"
PUSH_ARGS=(--policy.push_to_hub=false)
if [ "$PUSH" = "1" ]; then
  PUSH_ARGS=(--policy.push_to_hub=true "--policy.repo_id=$MODEL_REPO" --policy.private=true
             "--save_checkpoint_to_hub=$CKPT_TO_HUB")
fi
lerobot-train \
  "--policy.path=$WORK/base" \
  "--policy.device=$DEVICE" \
  "${PUSH_ARGS[@]}" \
  "--dataset.repo_id=$DATASET" \
  "--dataset.video_backend=$VIDEO_BACKEND" \
  "--output_dir=$WORK/out" \
  "--job_name=$JOB_NAME" \
  "--steps=$STEPS" \
  "--batch_size=$BATCH" \
  "--num_workers=$NUM_WORKERS" \
  "--save_freq=$SAVE_FREQ" \
  "--log_freq=$LOG_FREQ" \
  --wandb.enable=false \
  --seed=1000

CKPT="$WORK/out/checkpoints/last/pretrained_model"
ls -la "$CKPT"

step "5/5 offline check"
CHECK_ARGS=(--policy "$CKPT" --dataset "$DATASET" --device "$DEVICE" --video-backend "$VIDEO_BACKEND"
            --max-samples "$CHECK_MAX_SAMPLES" --out "$WORK/offline_check")
[ -n "$CHECK_EPISODES" ] && CHECK_ARGS+=(--episodes $CHECK_EPISODES)
[ "$PUSH" = "1" ] && CHECK_ARGS+=(--push-to "$MODEL_REPO")
mkdir -p "$WORK/offline_check" && cp "$WORK/validate.json" "$WORK/offline_check/"
python "$HERE/offline_check.py" "${CHECK_ARGS[@]}"

step "done"
[ "$PUSH" = "1" ] && echo "Model: https://huggingface.co/$MODEL_REPO" || echo "Local checkpoint: $CKPT"
