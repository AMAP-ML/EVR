#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EVR_BASE_MODEL_PATH="${EVR_BASE_MODEL_PATH:-./ckpt/Qwen-Image-Edit}"
export EVR_LORA_PATH="${EVR_LORA_PATH:-./ckpt/checkpoint/lora}"
export EVR_HOST="${EVR_HOST:-0.0.0.0}"
export EVR_PORT="${EVR_PORT:-17604}"

exec uvicorn evr_api:app \
  --host "${EVR_HOST}" \
  --port "${EVR_PORT}" \
  --workers 1
