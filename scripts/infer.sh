#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Runtime settings
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXPERIMENT_CONFIG="${EXPERIMENT_CONFIG:-configs/uniscale.yaml}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT:-outputs}/logs/infer/${DATASET:-visa}}"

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
if (( ${#products[@]} > 1 )) && [[ -n "${ANOMALY:-}" || -n "${CHECKPOINT_DIR:-}" || -n "${MASK_OUTPUT_DIR:-}" || -n "${MASK_MANIFEST:-}" ]]; then
  printf 'Select one product when using ANOMALY, CHECKPOINT_DIR, MASK_OUTPUT_DIR or MASK_MANIFEST.\n' >&2
  exit 2
fi

# Leave unset options to configs/uniscale.yaml or the selected configuration.
options=(--config="$EXPERIMENT_CONFIG")
[[ -z "${DATASET:-}" ]] || options+=(--dataset="$DATASET")
[[ -z "${DATA_ROOT:-}" ]] || options+=(--data_root="$DATA_ROOT")
[[ -z "${NORMAL_ROOT:-}" ]] || options+=(--normal_root="$NORMAL_ROOT")
[[ -z "${MASK_OUTPUT_DIR:-}" ]] || options+=(--mask_output_dir="$MASK_OUTPUT_DIR")
[[ -z "${MASK_MANIFEST:-}" ]] || options+=(--mask_manifest="$MASK_MANIFEST")
[[ -z "${OUTPUT_ROOT:-}" ]] || options+=(--output_root="$OUTPUT_ROOT")
[[ -z "${MODEL_ROOT:-}" ]] || options+=(--pretrained_model_name_or_path="$MODEL_ROOT")
[[ -z "${CHECKPOINT_DIR:-}" ]] || options+=(--checkpoint_dir="$CHECKPOINT_DIR")
[[ -z "${TRAIN_STEPS:-}" ]] || options+=(--gen_train_steps="$TRAIN_STEPS")
[[ -z "${CHECKPOINT_STEPS:-}" ]] || options+=(--checkpointing_steps="$CHECKPOINT_STEPS")
[[ -z "${NUM_IMAGES:-}" ]] || options+=(--num_images="$NUM_IMAGES")
[[ -z "${ANOMALY:-}" ]] || options+=(--anomaly="$ANOMALY")
[[ -z "${GUIDANCE_SCALE:-}" ]] || options+=(--guidance_scale="$GUIDANCE_SCALE")
[[ -z "${ALPHA:-}" ]] || options+=(--alpha="$ALPHA")

if (( $# == 0 )); then
  mkdir -p "$LOG_DIR"
elif [[ $# -ne 1 || ( "$1" != "--dry-run" && "$1" != "--validate-inputs" ) ]]; then
  printf 'Usage: bash %s [--dry-run|--validate-inputs]\n' "${BASH_SOURCE[0]}" >&2
  exit 2
fi

for product in "${products[@]}"; do
  args=(examples/UniScale_infer.py --product="$product" "${options[@]}")
  if (( $# )); then
    "$PYTHON_BIN" "${args[@]}" "$@"
    continue
  fi

  LOG_FILE="${LOG_DIR}/${product}.log"
  printf '[infer] %s | GPU=%s | log=%s\n' "$product" "$CUDA_VISIBLE_DEVICES" "$LOG_FILE"
  "$PYTHON_BIN" "${args[@]}" > "$LOG_FILE" 2>&1
  printf '[infer] Finished %s\n' "$product"
done
