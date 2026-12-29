#!/usr/bin/env bash
# Score JSONL files with Qwen3.6-35B-A3B on one node, then merge.
#
#   bash run_score.sh <out_dir> <file1.jsonl> [file2.jsonl ...]
#
# Needs transformers >= 5 (model_type qwen3_5_moe) and, for speed, flash-linear-attention
# (see README.md in this directory). The bf16 weights take ~67 GB, so use 80 GB H-series GPUs.
# Environment overrides: MODEL (default models/Qwen3.6-35B-A3B), NGPU (default 8),
# TEXT_KEY (default content). Re-running the same command resumes from the progress files.
# For several nodes, give each node a disjoint RANK_OFFSET and the same WORLD, run the
# scoring stage on every node, copy all parts/ into one place, then run merge_parts.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:?usage: run_score.sh <out_dir> <file.jsonl> ...}"
shift
INPUTS=("$@")
[ "${#INPUTS[@]}" -gt 0 ] || { echo "no input files" >&2; exit 1; }

MODEL="${MODEL:-${HERE}/../models/Qwen3.6-35B-A3B}"
NGPU="${NGPU:-8}"
RANK_OFFSET="${RANK_OFFSET:-0}"
WORLD="${WORLD:-${NGPU}}"
TEXT_KEY="${TEXT_KEY:-content}"
STAGE="${STAGE:-all}"          # all | score | merge

mkdir -p "${OUT_DIR}/logs"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ "${STAGE}" = "all" ] || [ "${STAGE}" = "score" ]; then
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    rank=$((RANK_OFFSET + g))
    CUDA_VISIBLE_DEVICES=${g} python "${HERE}/score.py" \
      --input "${INPUTS[@]}" --out-dir "${OUT_DIR}" --model "${MODEL}" --text-key "${TEXT_KEY}" \
      --rank "${rank}" --world "${WORLD}" \
      > "${OUT_DIR}/logs/rank${rank}of${WORLD}.log" 2>&1 &
    pids+=($!)
  done
  fail=0
  for p in "${pids[@]}"; do wait "${p}" || fail=1; done
  [ "${fail}" -eq 0 ] || { echo "some workers failed, see ${OUT_DIR}/logs" >&2; exit 1; }
fi

if [ "${STAGE}" = "all" ] && [ "${WORLD}" -ne "${NGPU}" ]; then
  echo "multi-node run: collect every node's ${OUT_DIR}/parts, then run with STAGE=merge"
  exit 0
fi
if [ "${STAGE}" = "all" ] || [ "${STAGE}" = "merge" ]; then
  python "${HERE}/merge_parts.py" --input "${INPUTS[@]}" --out-dir "${OUT_DIR}"
fi
