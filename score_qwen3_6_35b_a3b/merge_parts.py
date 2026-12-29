#!/usr/bin/env python3
"""Merge score.py part files back into the original line order of each input file.

Input : <out-dir>/parts/<name>.part<r>of<world>.jsonl, lines "<idx>\\t<json line with score>"
Output: <out-dir>/<name>.jsonl, same number and order of lines as the input file, each line
        identical to the input line except for the appended score field.

Any combination of (rank, world) part files works as long as their indices cover 0..N-1
exactly once; missing, duplicate or mismatching lines abort the merge.

Usage:
    python score_qwen3_6_35b_a3b/merge_parts.py --input data/data_to_score.jsonl --out-dir out/qwen36_35b_a3b/book
"""

import argparse
import glob
import heapq
import os

SCORE_KEY = "ropefilter_score"


def _name(path):
    name = os.path.basename(path)
    return name[: -len(".jsonl")] if name.endswith(".jsonl") else name


def merge_one(in_path, out_dir, score_key=SCORE_KEY):
    name = _name(in_path)
    parts_dir = os.path.join(out_dir, "parts")
    part_paths = sorted(
        p for p in glob.glob(os.path.join(parts_dir, f"{name}.part*.jsonl")) if not p.endswith(".stats.jsonl")
    )
    if not part_paths:
        raise SystemExit(f"no part files for {name} under {parts_dir}")

    out_path = os.path.join(out_dir, f"{name}.jsonl")
    tmp_path = out_path + ".tmp"
    files = [open(p, "r", encoding="utf-8") for p in part_paths]
    heads = [f.readline() for f in files]
    heap = [(int(line[: line.index("\t")]), i) for i, line in enumerate(heads) if line]
    heapq.heapify(heap)
    marker = f'"{score_key}": '
    n_written = n_null = 0

    with open(in_path, "r", encoding="utf-8") as src, open(tmp_path, "w", encoding="utf-8") as out:
        for idx, raw in enumerate(src):
            if not heap:
                raise SystemExit(f"{name}: no score for idx={idx} and later (incomplete parts)")
            top_idx, fi = heapq.heappop(heap)
            if top_idx != idx:
                raise SystemExit(f"{name}: idx={idx} missing or duplicated "
                                 f"(next part idx={top_idx} in {os.path.basename(part_paths[fi])})")
            payload = heads[fi][heads[fi].index("\t") + 1:]
            body = raw.rstrip("\n").rstrip()[:-1].rstrip()
            if not payload.startswith(body):
                raise SystemExit(f"{name}: idx={idx} part line does not extend the input line")
            pos = payload.rfind(marker)
            if pos < len(body):
                raise SystemExit(f"{name}: idx={idx} has no {score_key} field")
            if payload[pos + len(marker):].startswith("null"):
                n_null += 1
            out.write(payload)
            n_written += 1
            heads[fi] = files[fi].readline()
            if heads[fi]:
                heapq.heappush(heap, (int(heads[fi][: heads[fi].index("\t")]), fi))

    if heap:
        top_idx, fi = heap[0]
        raise SystemExit(f"{name}: extra record idx={top_idx} in {os.path.basename(part_paths[fi])}")
    for f in files:
        f.close()
    os.replace(tmp_path, out_path)
    print(f"{out_path}: {n_written} lines ({score_key}=null: {n_null})")
    return n_written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="the JSONL files that were scored")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--score-key", default=SCORE_KEY)
    args = ap.parse_args()
    total = sum(merge_one(p, args.out_dir, args.score_key) for p in args.input)
    print(f"total {total} lines")


if __name__ == "__main__":
    main()
