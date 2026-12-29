#!/usr/bin/env bash
# Score JSONL files with Qwen3-8B-Base + training-free YaRN 64K on one node, then merge.
#
#   bash run_score.sh <out_dir> <file1.jsonl> [file2.jsonl ...]
#
# Environment overrides: MODEL (default models/Qwen3-8B-Base), NGPU (default 8),
# TEXT_KEY (default content). Re-running the same command resumes from the progress files.
# For several nodes, give each node a disjoint RANK_OFFSET and the same WORLD, run the
# scoring stage on every node, copy all parts/ into one place, then run merge_parts.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:?usage: run_score.sh <out_dir> <file.jsonl> ...}"
shift
INPUTS=("$@")
[ "${#INPUTS[@]}" -gt 0 ] || { echo "no input files" >&2; exit 1; }

MODEL="${MODEL:-${HERE}/../models/Qwen3-8B-Base}"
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
