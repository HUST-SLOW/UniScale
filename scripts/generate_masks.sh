#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Runtime settings
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXPERIMENT_CONFIG="${EXPERIMENT_CONFIG:-configs/uniscale.yaml}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT:-outputs}/logs/generate_masks/${DATASET:-visa}}"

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
if (( ${#products[@]} > 1 )) && [[ -n "${ANOMALY:-}" ]]; then
  printf 'Select one product when using ANOMALY.\n' >&2
  exit 2
fi

# Leave unset options to configs/uniscale.yaml or the selected configuration.
options=(--config="$EXPERIMENT_CONFIG")
[[ -z "${DATASET:-}" ]] || options+=(--dataset="$DATASET")
[[ -z "${DATA_ROOT:-}" ]] || options+=(--data_root="$DATA_ROOT")
[[ -z "${NORMAL_ROOT:-}" ]] || options+=(--normal_root="$NORMAL_ROOT")
[[ -z "${OUTPUT_ROOT:-}" ]] || options+=(--output_root="$OUTPUT_ROOT")
[[ -z "${U2NET_PATH:-}" ]] || options+=(--u2net_path="$U2NET_PATH")
[[ -z "${NUM_IMAGES:-}" ]] || options+=(--num_images="$NUM_IMAGES")
[[ -z "${ANOMALY:-}" ]] || options+=(--anomaly="$ANOMALY")
[[ -z "${SEED:-}" ]] || options+=(--seed="$SEED")

if (( $# == 0 )); then
  mkdir -p "$LOG_DIR"
elif [[ $# -ne 1 || ( "$1" != "--dry-run" && "$1" != "--validate-inputs" ) ]]; then
  printf 'Usage: bash %s [--dry-run|--validate-inputs]\n' "${BASH_SOURCE[0]}" >&2
  exit 2
fi

for product in "${products[@]}"; do
  args=(examples/UniScale_mask.py --product="$product" "${options[@]}")
  if (( $# )); then
    "$PYTHON_BIN" "${args[@]}" "$@"
    continue
  fi

  LOG_FILE="${LOG_DIR}/${product}.log"
  printf '[generate_masks] %s | GPU=%s | log=%s\n' "$product" "$CUDA_VISIBLE_DEVICES" "$LOG_FILE"
  "$PYTHON_BIN" "${args[@]}" > "$LOG_FILE" 2>&1
  printf '[generate_masks] Finished %s\n' "$product"
done
