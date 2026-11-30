#!/usr/bin/env bash
# Deployment latency benchmark: any number of models, run the same matrix in parallel across
# a GPU list, then emit a comparison table.
#
#   MODELS="base=./models/Qwen3-Reranker-0.6B,cut=./models/qwen3-0.6b-i2560-L18" \
#   GPUS="0,1" bash run_bench.sh
#
# Three models (the 4B set):
#   MODELS="base4b=/path/base,il4b=/path/il,ihl4b=/path/ihl" GPUS="0,1,2" bash run_bench.sh
#
# Common environment variables: PY (interpreter), OUT (result dir), EE_BANK_ROOT (candidate pool root)
set -uo pipefail

PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
BENCH=(-m yuanbao_reranker.latency)
OUT=${OUT:-$ROOT/results}
MODELS=${MODELS:?need MODELS="tag=path,tag=path"}
GPUS=${GPUS:-0}
LOG=$OUT/run_bench.log

mkdir -p "$OUT"; : > "$LOG"
IFS=',' read -r -a MODEL_ITEMS <<< "$MODELS"
IFS=',' read -r -a GPU_ITEMS <<< "$GPUS"

# Edit this array to change the matrix
COMMON=(
  --dtype bf16 --attn sdpa --max-len 8192
  --stages fixed,query,conc
  --seq-lens 512,2048,8192
  --batch-sizes 1,8,16,32
  --rounds 3 --warmup-s 4 --measure-s 6 --max-iters 40
  --datasets MTEB-R/FiQA2018,MTEB-R/ArguAna
  --num-queries 30 --cand-batches 1,8,16,32 --query-rounds 2
  --conc 1,2,4,8 --conc-cand-batch 16 --conc-queries 30
)

echo "=== start $(date '+%F %T')  models=${#MODEL_ITEMS[@]}  gpus=${GPUS} ===" | tee -a "$LOG"

PIDS=()
TAGS=()
RUNS=()
for i in "${!MODEL_ITEMS[@]}"; do
  item=${MODEL_ITEMS[$i]}
  tag=${item%%=*}
  model=${item#*=}
  gpu=${GPU_ITEMS[$((i % ${#GPU_ITEMS[@]}))]}
  TAGS+=("$tag"); RUNS+=("$OUT/$tag")
  echo "--- $tag  GPU$gpu  $model" | tee -a "$LOG"
  "$PY" -u "${BENCH[@]}" bench --model "$model" --tag "$tag" --out-root "$OUT" \
    --template "${TEMPLATE:-v1}" \
      --device "cuda:$gpu" "${COMMON[@]}" 2>&1 \
    | grep --line-buffered -v -E "deprecated|UserWarning|warnings.warn|Loading checkpoint" \
    > "$OUT/log_$tag.txt" &
  PIDS+=($!)
done

for p in "${PIDS[@]}"; do wait "$p"; echo "[exit=$?] $(date '+%F %T')" >> "$LOG"; done

echo "=== report $(date '+%F %T') ===" | tee -a "$LOG"
"$PY" "${BENCH[@]}" report \
  --runs "$(IFS=,; echo "${RUNS[*]}")" \
  --tags "$(IFS=,; echo "${TAGS[*]}")" \
  --out "$OUT/compare.md" 2>&1 | tee -a "$LOG"
echo "[ALL DONE] $(date '+%F %T')" | tee -a "$LOG"
