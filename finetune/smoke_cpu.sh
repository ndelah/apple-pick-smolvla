#!/usr/bin/env bash
# Run run_job.sh end to end on CPU in Docker: validate -> base -> 2 training
# steps -> offline check on 2 samples. Nothing is pushed. Proves the job's logic
# before spending GPU time; only CUDA is not covered.
#
#   finetune/smoke_cpu.sh [dataset]
#
# Default: the same uv image as the GPU job, installing CPU torch (a few extra
# minutes). With an image that already has LeRobot 0.6.0:
#   IMAGE=lelab-cpu SKIP_INSTALL=1 finetune/smoke_cpu.sh
# The first run downloads ~2 GB of model weights into the "hf-cache" Docker volume.
set -euo pipefail
DATASET="${1:-jonathanb582/set_clean_20261203_131039}"
HERE="$(cd "$(dirname "$0")" && pwd -P)"
IMAGE="${IMAGE:-ghcr.io/astral-sh/uv:python3.12-bookworm}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

exec docker run --rm \
  -v "$HERE":/finetune:ro \
  -v hf-cache:/root/.cache/huggingface \
  -e DATASET="$DATASET" -e MODEL_REPO=local/smoke \
  -e SKIP_INSTALL="$SKIP_INSTALL" -e TORCH_BACKEND=cpu -e DEVICE=cpu -e PUSH=0 \
  -e STEPS=2 -e BATCH=2 -e SAVE_FREQ=2 -e LOG_FREQ=1 -e NUM_WORKERS=0 \
  -e CHECK_MAX_SAMPLES=2 -e WORK=/tmp/work -e PYTHONUNBUFFERED=1 \
  --entrypoint bash "$IMAGE" /finetune/run_job.sh
