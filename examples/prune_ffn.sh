#!/usr/bin/env bash
# FFN width pruning, end to end: calibrate -> slice -> verify.
#
#   PAIRS=./data/pairs.jsonl bash examples/prune_ffn.sh ./models/Qwen3-Reranker-4B 8192
#
# PAIRS is a jsonl with {"query", "document"[, "instruction"]}. Calibration text is built with the
# same prompt template as training and serving, so the activation statistics describe the input
# distribution the model actually sees.
set -euo pipefail

MODEL=${1:?usage: prune_ffn.sh <model_dir> [target_inter]}
TARGET_INTER=${2:-8192}
TEMPLATE=${TEMPLATE:-v1}
PAIRS=${PAIRS:?set PAIRS to a jsonl of {"query","document"[, "instruction"]}}

OUT="$(dirname "$MODEL")/$(basename "$MODEL")-i${TARGET_INTER}-wanda"
CALIB=${CALIB:-calib_4096.jsonl}

if [ ! -f "$CALIB" ]; then
  echo "[1/3] sampling calibration set -> $CALIB"
  python -m yuanbao_reranker.prune.calib \
    --pairs "$PAIRS" --output "$CALIB" --template "$TEMPLATE" --num-samples 4096
else
  echo "[1/3] reusing $CALIB"
fi

echo "[2/3] pruning FFN to intermediate_size=$TARGET_INTER -> $OUT"
python -m yuanbao_reranker.prune.importance \
  --model_dir "$MODEL" --calib_file "$CALIB" --output_dir "$OUT" \
  --target_inter "$TARGET_INTER" --method wanda \
  --num_samples 4096 --max_len 4096 --batch_size 4

echo "[3/3] verifying $OUT"
python -m yuanbao_reranker.prune.verify --model_dir "$MODEL" --pruned_dir "$OUT"

echo "[done] $OUT"
