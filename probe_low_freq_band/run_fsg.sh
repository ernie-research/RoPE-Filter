#!/usr/bin/env bash
# FSG probe -> aggregate -> per-head histograms for one model setting.
#
#   bash probe_low_freq_band/run_fsg.sh <setting> [out_dir]        (default out_dir: out/fsg/<setting>)
#
# Settings (model directory under models/, r*(T) at T = 64K):
#   llama31_8b      Meta-Llama-3.1-8B                                             r* = 39
#   qwen3_8b        Qwen3-8B-Base                                                 r* = 47
#   qwen3_06b       Qwen3-0.6B-Base                                               r* = 47
#   qwen3_8b_yarn   Qwen3-8B-Base   + training-free YaRN 32K -> 64K               r* = 47
#   qwen3_06b_yarn  Qwen3-0.6B-Base + training-free YaRN 32K -> 64K               r* = 47
#   qwen36_35b_a3b  Qwen3.6-35B-A3B (transformers >= 5)                           r* = 20
#
# Output in <out_dir>/figures:
#   all_heads_NN.png   every head, about 128 heads per page
#   yarn_compare.png   YaRN settings only: native (top) vs YaRN (bottom).
#                      Needs the native run; it is probed first if missing.
#
# Default probe data: probe_samples_64-128K.jsonl (or .jsonl.gz; 500 documents of
# 64K-128K tokens, first 64K tokens used), 1K-wide distance bins with Delta > 4K. One GPU takes
# about 1 h for an 8B model. Overrides: NGPU (default 1), NUM_DOCS (default 500), MODELS_DIR (default models).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETTING="${1:?usage: run_fsg.sh <setting> [out_dir]}"
OUT="${2:-out/fsg/${SETTING}}"
NGPU="${NGPU:-1}"
NUM_DOCS="${NUM_DOCS:-500}"
M="${MODELS_DIR:-${HERE}/../models}"
INPUT="${HERE}/../data/probe_samples_64-128K.jsonl"
[ -f "${INPUT}" ] || INPUT="${INPUT}.gz"

YARN=() NATIVE="" CMP_HEADS="" EXTRA=()
case "${SETTING}" in
  llama31_8b)     MODEL="${M}/Meta-Llama-3.1-8B"; TITLE="Llama-3.1-8B" ;;
  qwen3_8b)       MODEL="${M}/Qwen3-8B-Base"; TITLE="Qwen3-8B-Base" ;;
  qwen3_06b)      MODEL="${M}/Qwen3-0.6B-Base"; TITLE="Qwen3-0.6B-Base" ;;
  qwen3_8b_yarn)  MODEL="${M}/Qwen3-8B-Base"; TITLE="Qwen3-8B-Base (YaRN 64K)"
                  YARN=(--yarn-factor 2 --yarn-orig 32768); NATIVE=qwen3_8b; CMP_HEADS="7:6,23:17,34:6" ;;
  qwen3_06b_yarn) MODEL="${M}/Qwen3-0.6B-Base"; TITLE="Qwen3-0.6B-Base (YaRN 64K)"
                  YARN=(--yarn-factor 2 --yarn-orig 32768); NATIVE=qwen3_06b; CMP_HEADS="3:10,8:11,11:3" ;;
  qwen36_35b_a3b) MODEL="${M}/Qwen3.6-35B-A3B"; TITLE="Qwen3.6-35B-A3B"
                  EXTRA=(--attn-impl sdpa) ;;
  *) echo "unknown setting: ${SETTING}" >&2; sed -n '6,12p' "$0" >&2; exit 1 ;;
esac

probe() {  # out_dir model [extra fsg_probe.py args...]
  local dir=$1 model=$2; shift 2
  if [ -f "${dir}/fsg_curves.npz" ]; then echo "${dir}: already probed"; return; fi
  mkdir -p "${dir}/logs"
  local pids=() fail=0
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=${g} python "${HERE}/fsg_probe.py" --input "${INPUT}" --model "${model}" \
      --out-dir "${dir}" --rank "${g}" --world "${NGPU}" --num-docs "${NUM_DOCS}" "$@" \
      > "${dir}/logs/rank${g}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "${p}" || fail=1; done
  [ "${fail}" -eq 0 ] || { echo "probe failed, see ${dir}/logs" >&2; exit 1; }
  python "${HERE}/fsg_aggregate.py" --npz-dir "${dir}" --out "${dir}" \
    | tee "${dir}/aggregate.txt"
}

probe "${OUT}" "${MODEL}" "${YARN[@]}" "${EXTRA[@]}"

P="python ${HERE}/fsg_plot.py"
C="${OUT}/fsg_curves.npz"
FIG="${OUT}/figures"
${P} allheads --curves "${C}" --title "${TITLE}" --out "${FIG}/all_heads"
if [ -n "${NATIVE}" ]; then
  NDIR="$(dirname "${OUT}")/${NATIVE}"
  probe "${NDIR}" "${MODEL}"
  ${P} compare --curves "${NDIR}/fsg_curves.npz" --curves-b "${C}" --suffix-b " (YaRN)" \
    --heads "${CMP_HEADS}" --out "${FIG}/yarn_compare"
fi
echo "figures -> ${FIG}"
