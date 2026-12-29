#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Runtime settings
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXPERIMENT_CONFIG="${EXPERIMENT_CONFIG:-configs/uniscale.yaml}"
export ACCELERATE_FORCE_NUM_PROCESSES=1
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_config.yaml}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29500}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT:-outputs}/logs/train_generation/${DATASET:-visa}}"

# Keep the products to process, or set PRODUCT for a single run.
products=(
  candle capsules cashew chewinggum fryum
  macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum
)
if [[ -n "${PRODUCT:-}" ]]; then
  products=("$PRODUCT")
fi
if (( ${#products[@]} == 0 )); then
  printf 'Select at least one product.\n' >&2
  exit 2
fi

# Leave unset options to configs/uniscale.yaml or the selected configuration.
options=(--config="$EXPERIMENT_CONFIG")
[[ -z "${DATASET:-}" ]] || options+=(--dataset="$DATASET")
[[ -z "${DATA_ROOT:-}" ]] || options+=(--data_root="$DATA_ROOT")
[[ -z "${OUTPUT_ROOT:-}" ]] || options+=(--output_root="$OUTPUT_ROOT")
[[ -z "${MODEL_ROOT:-}" ]] || options+=(--pretrained_model_name_or_path="$MODEL_ROOT")
[[ -z "${LPIPS_BACKBONE_PATH:-}" ]] || options+=(--lpips_backbone_path="$LPIPS_BACKBONE_PATH")
[[ -z "${LPIPS_MODEL_PATH:-}" ]] || options+=(--lpips_model_path="$LPIPS_MODEL_PATH")
[[ -z "${TRAIN_STEPS:-}" ]] || options+=(--gen_train_steps="$TRAIN_STEPS")
[[ -z "${CHECKPOINT_STEPS:-}" ]] || options+=(--checkpointing_steps="$CHECKPOINT_STEPS")
[[ -z "${ALPHA:-}" ]] || options+=(--alpha="$ALPHA")
[[ -z "${TRAIN_SEED:-}" ]] || options+=(--seed="$TRAIN_SEED")

if (( $# == 0 )); then
  mkdir -p "$LOG_DIR"
elif [[ $# -ne 1 || ( "$1" != "--dry-run" && "$1" != "--validate-inputs" ) ]]; then
  printf 'Usage: bash %s [--dry-run|--validate-inputs]\n' "${BASH_SOURCE[0]}" >&2
  exit 2
fi

for product in "${products[@]}"; do
  args=(examples/UniScale_main.py --product="$product" "${options[@]}")
  if (( $# )); then
    "$PYTHON_BIN" "${args[@]}" "$@"
    continue
  fi

  LOG_FILE="${LOG_DIR}/${product}.log"
  printf '[train_generation] %s | GPU=%s | log=%s\n' "$product" "$CUDA_VISIBLE_DEVICES" "$LOG_FILE"
  "$PYTHON_BIN" -m accelerate.commands.launch \
    --config_file "$ACCELERATE_CONFIG" \
    --num_processes 1 \
    --gpu_ids all \
    --main_process_port "$MAIN_PROCESS_PORT" \
    "${args[@]}" > "$LOG_FILE" 2>&1
  printf '[train_generation] Finished %s\n' "$product"
done
