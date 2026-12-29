#!/usr/bin/env python3
"""Score long documents with RoPE-Filter, Qwen3-8B-Base + YaRN 64K.

For each document X with n_i tokens:

    W_i  = min(n_i, 64K)                     only the first W_i tokens are fed to the model
    T_D  = { t : D < t <= W_i }              1-based target positions whose next-token loss counts
    PPL_b(X) = exp( -1/|T_D| * sum_{t in T_D} log P_b(x_t | x_<t) ),  b in {original, decay}
    S(X) = (PPL_decay(X) - PPL_original(X)) / PPL_original(X)

One forward pass per branch. Documents with W_i <= D have no scored token and get score null.

Input: one or more JSONL files, one document per line, text in --text-key (default "content").
Each process owns one GPU and handles lines with idx % world == rank. For every input file it
writes, under <out-dir>/parts/:

    <name>.part<rank>of<world>.jsonl           "<idx>\\t<original json line + score field>"
    <name>.part<rank>of<world>.stats.jsonl     per-document ppl_original / ppl_decay / n_i / W_i
    <name>.part<rank>of<world>.progress.json   resume state (byte offsets + run fingerprint)

The score field is appended to the raw line as a string, so all other bytes are preserved.
merge_parts.py restores the original line order.

Example (8 GPUs on one node):
    for g in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$g python score_qwen3_8b_yarn/score.py --input data/data_to_score.jsonl \\
          --out-dir out/qwen3_yarn/book --model models/Qwen3-8B-Base --rank $g --world 8 &
    done; wait
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rope_filter_attn import (  # noqa: E402
    DEFAULT_D,
    DEFAULT_M,
    MAX_WINDOW,
    YARN_FACTOR,
    decay_context,
    load_model_with_yarn,
    make_decay_context,
    parse_band,
    patch_attention,
    scoring_window,
)

SCORE_KEY = "ropefilter_score"
PAD_MULT = 2048          # pad lengths to multiples of this to bound torch.compile recompilations
LOGIT_CHUNK = 1024       # lm_head chunk size (avoids a 64K x vocab logits tensor)
MODEL_TAG = "qwen3-8b-base-yarn64k"


def code_sha() -> str:
    h = hashlib.sha1()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("rope_filter_attn.py", "score.py"):
        with open(os.path.join(here, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------------------
# Forward + PPL
# --------------------------------------------------------------------------------------
def bucket_len(n_tokens: int, window: int, mult: int = PAD_MULT) -> int:
    if n_tokens >= window:
        return window
    return min(window, ((n_tokens + mult - 1) // mult) * mult)


@torch.no_grad()
def mean_nll(model, hidden, input_ids, n_valid: int, D: int, chunk: int = LOGIT_CHUNK):
    """Mean next-token NLL over 1-based targets t in (D, n_valid], i.e. 0-based target indices
    D .. n_valid-1 predicted from hidden states D-1 .. n_valid-2. Padding never enters."""
    lo, hi = D - 1, n_valid - 1
    count = hi - lo
    if count <= 0:
        raise ValueError(f"no scored token (n_valid={n_valid}, D={D})")
    total = 0.0
    for s in range(lo, hi, chunk):
        e = min(s + chunk, hi)
        logits = model.lm_head(hidden[0, s:e]).float()
        total += F.cross_entropy(logits, input_ids[0, s + 1 : e + 1], reduction="sum").item()
    return total / count, count


@torch.no_grad()
def window_ppl(model, ids, D, m, window, weak, native, pad_id, band, require_yarn, yarn_factor):
    """ids: (1, W_i), already truncated to the scoring window. Returns (ppl, n_scored, P_i)."""
    n = ids.shape[1]
    if n > window:
        raise ValueError(f"{n} tokens exceed the scoring window {window}")
    P = bucket_len(n, window)
    ids_in = ids if P == n else torch.cat(
        [ids, torch.full((1, P - n), pad_id, dtype=ids.dtype, device=ids.device)], dim=1
    )
    ctx = None if native else make_decay_context(
        model, P, n, weak=weak, D=D, m=m, max_window=window, band=band,
        require_yarn=require_yarn, yarn_factor=yarn_factor,
    )
    with decay_context(ctx):
        hidden = model.model(input_ids=ids_in, use_cache=False).last_hidden_state
    nll, count = mean_nll(model, hidden, ids_in, n, D)
    del hidden
    return math.exp(nll), count, P


@torch.no_grad()
def score_document(model, ids, D, m, window, pad_id, band=None, strong_impl="decay0",
                   require_yarn=True, yarn_factor=YARN_FACTOR):
    """Returns (S, ppl_original, ppl_decay, n_scored, P_i)."""
    kw = dict(D=D, m=m, window=window, pad_id=pad_id, band=band,
              require_yarn=require_yarn, yarn_factor=yarn_factor)
    ppl_orig, n_scored, P = window_ppl(model, ids, weak=False, native=(strong_impl == "native"), **kw)
    ppl_dec, _, _ = window_ppl(model, ids, weak=True, native=False, **kw)
    return (ppl_dec - ppl_orig) / ppl_orig, ppl_orig, ppl_dec, n_scored, P


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def tokenize_head(tok, text, max_tokens):
    """Token ids of the first max_tokens tokens. Characters are pre-truncated so multi-MB
    documents are not tokenized in full; the budget doubles until the prefix yields more than
    max_tokens tokens, so the character cut never affects a kept token."""
    budget = max_tokens * 8
    while True:
        ids = tok(text[:budget], add_special_tokens=False)["input_ids"]
        if len(ids) > max_tokens or budget >= len(text):
            return ids[:max_tokens]
        budget *= 2


def splice_score(raw_line: str, score, score_key: str) -> str:
    """Append `"score_key": score` to a JSON object line without touching its other bytes."""
    line = raw_line.rstrip("\n").rstrip()
    if not line.endswith("}"):
        raise ValueError("input line is not a JSON object")
    body = line[:-1].rstrip()
    sep = "" if body.endswith("{") else ", "
    return body + sep + json.dumps(score_key) + ": " + json.dumps(score) + "}"


# --------------------------------------------------------------------------------------
# Resume
# --------------------------------------------------------------------------------------
def load_progress(prog_path, part_path, stats_path, fingerprint, tag):
    if not os.path.exists(prog_path):
        # Nothing was committed; drop bytes a crash may have left before the first progress save.
        for path in (part_path, stats_path):
            if os.path.exists(path) and os.path.getsize(path) > 0:
                print(f"{tag} no progress file, truncating stale {path}", flush=True)
                open(path, "wb").close()
        return -1, 0
    with open(prog_path) as f:
        prog = json.load(f)
    old = prog.get("fingerprint")
    if old != fingerprint:
        diff = {k: (old.get(k) if old else None, v) for k, v in fingerprint.items() if not old or old.get(k) != v}
        raise SystemExit(f"{tag} progress fingerprint differs from this run: {diff}\n"
                         f"  {prog_path}\n  use a new --out-dir for a different setting")
    for path, key in ((part_path, "part_bytes"), (stats_path, "stats_bytes")):
        want = prog.get(key, 0)
        if os.path.exists(path) and os.path.getsize(path) != want:
            with open(path, "rb+") as f:
                f.truncate(want)
    return prog.get("last_idx", -1), prog.get("done", 0)


def save_progress(prog_path, last_idx, done, part_bytes, stats_bytes, fingerprint):
    tmp = prog_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"last_idx": last_idx, "done": done, "part_bytes": part_bytes,
                   "stats_bytes": stats_bytes, "fingerprint": fingerprint}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, prog_path)


# --------------------------------------------------------------------------------------
def run_file(args, model, tok, pad_id, in_path, fingerprint):
    name = os.path.basename(in_path)
    name = name[: -len(".jsonl")] if name.endswith(".jsonl") else name
    tag = f"[{name} rank{args.rank}/{args.world}]"
    parts_dir = os.path.join(args.out_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    base = os.path.join(parts_dir, f"{name}.part{args.rank}of{args.world}")
    part_path, stats_path, prog_path = base + ".jsonl", base + ".stats.jsonl", base + ".progress.json"
    fp = dict(fingerprint, input=os.path.abspath(in_path))

    lock_f = open(base + ".lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{tag} another process holds {base}.lock")

    last_idx, done = load_progress(prog_path, part_path, stats_path, fp, tag)
    print(f"{tag} resume from idx>{last_idx} (done={done})", flush=True)
    part_f, stats_f = open(part_path, "ab"), open(stats_path, "ab")
    t_start, n_new, n_err, n_null, tok_total = time.time(), 0, 0, 0, 0

    with open(in_path, "r", encoding="utf-8") as f:
        for idx, raw in enumerate(f):
            if idx % args.world != args.rank or idx <= last_idx:
                continue
            if args.limit and n_new >= args.limit:
                break
            t0 = time.time()
            score, rec, status = None, None, "ok"
            ppl_orig = ppl_dec = None
            n_tok = W = n_scored = P = 0
            try:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    rec = None
                if not isinstance(rec, dict) or not raw.rstrip().endswith("}"):
                    raise SystemExit(f"{tag} {in_path} line {idx} is not a JSON object; fix the input file")
                ids_list = tokenize_head(tok, rec[args.text_key], args.window)
                n_tok = len(ids_list)
                W = scoring_window(n_tok, args.window)
                if W <= args.decay_D:
                    status = f"skipped: W_i={W} <= D={args.decay_D} (no scored token)"
                else:
                    ids = torch.tensor([ids_list[:W]], dtype=torch.long, device="cuda")
                    score, ppl_orig, ppl_dec, n_scored, P = score_document(
                        model, ids, args.decay_D, args.m, args.window, pad_id, band=args.band,
                        strong_impl=args.strong_impl, require_yarn=not args.no_require_yarn,
                        yarn_factor=args.yarn_factor,
                    )
                    if not math.isfinite(score):
                        raise ValueError(f"non-finite score {score}")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                score, status = None, "error: CUDA OOM"
                n_err += 1
            except Exception:
                score, status = None, "error: " + traceback.format_exc().strip().splitlines()[-1]
                n_err += 1
                print(f"{tag} idx={idx} failed:\n{traceback.format_exc()}", flush=True)
            if score is None:
                n_null += 1

            part_f.write((f"{idx}\t" + splice_score(raw, score, args.score_key) + "\n").encode("utf-8"))
            stats_f.write((json.dumps({
                "idx": idx,
                args.score_key: score,
                "ppl_original": ppl_orig,
                "ppl_decay": ppl_dec,
                "n_tokens_head": n_tok,     # min(n_i, window): the document was tokenized up to the window
                "W": W,
                "P": P,
                "n_scored_tokens": n_scored,
                "status": status,
                "secs": round(time.time() - t0, 3),
            }, ensure_ascii=False) + "\n").encode("utf-8"))
            part_f.flush()
            stats_f.flush()
            os.fsync(part_f.fileno())
            os.fsync(stats_f.fileno())
            done += 1
            n_new += 1
            tok_total += n_scored
            save_progress(prog_path, idx, done, part_f.tell(), stats_f.tell(), fp)
            if done % args.log_every == 0:
                dt = time.time() - t_start
                print(f"{tag} done={done} idx={idx} null={n_null} err={n_err} "
                      f"{tok_total / max(dt, 1e-9):.0f} scored-token/s {dt / max(n_new, 1):.1f} s/doc", flush=True)

    part_f.close()
    stats_f.close()
    print(f"{tag} finished: done={done} new={n_new} null={n_null} err={n_err} "
          f"elapsed={(time.time() - t_start) / 3600:.2f}h", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="JSONL file(s), processed in order")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="models/Qwen3-8B-Base")
    ap.add_argument("--text-key", default="content")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--window", type=int, default=MAX_WINDOW, help="W_i = min(n_i, window)")
    ap.add_argument("--decay-D", type=int, default=DEFAULT_D, help="local window D")
    ap.add_argument("--m", type=int, default=DEFAULT_M, help="leading tokens exempt from decay")
    ap.add_argument("--band", default="", help="decayed RoPE blocks; empty = default band [47,63] (Eq. 10), "
                                               "e.g. '45-63' or '0,3,7' for ablations")
    ap.add_argument("--yarn-factor", type=float, default=YARN_FACTOR)
    ap.add_argument("--no-require-yarn", action="store_true", help="skip the YaRN check (debug only)")
    ap.add_argument("--strong-impl", choices=["decay0", "native"], default="decay0",
                    help="original branch: decay0 = same patched path with decay off; native = HF forward")
    ap.add_argument("--score-key", default=SCORE_KEY)
    ap.add_argument("--limit", type=int, default=0, help=">0: score at most N new documents per file")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    if not 0 <= args.rank < args.world:
        raise SystemExit(f"rank={args.rank} not in [0, {args.world})")
    if args.window <= args.decay_D:
        raise SystemExit(f"--window={args.window} must exceed --decay-D={args.decay_D}")
    args.band = parse_band(args.band)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.model_max_length = int(1e9)
    model, rope_info = load_model_with_yarn(args.model, factor=args.yarn_factor, window=args.window)
    patch_attention()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"[rank{args.rank}/{args.world}] {MODEL_TAG} rope={rope_info} D={args.decay_D} m={args.m} "
          f"window={args.window} band={args.band or 'default [47,63]'}", flush=True)

    fingerprint = {
        "scorer": MODEL_TAG,
        "model": os.path.abspath(args.model),
        "rank": args.rank,
        "world": args.world,
        "window": args.window,
        "D": args.decay_D,
        "m": args.m,
        "band": list(args.band) if args.band else None,
        "score_key": args.score_key,
        "text_key": args.text_key,
        "strong_impl": args.strong_impl,
        "yarn_factor": args.yarn_factor,
        "code_sha": code_sha(),
    }
    for in_path in args.input:
        run_file(args, model, tok, pad_id, in_path, fingerprint)


if __name__ == "__main__":
    main()
