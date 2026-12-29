#!/usr/bin/env python3
"""Frequency-band Selection Gain (FSG) probe.

For an attention head, a query at position p and a key at position q (Delta = p - q), the
logit decomposes over the d/2 RoPE blocks:

    a_pq = (1/sqrt(d)) * sum_r c_r(p, q)

Let pi_pq be the attention weight of p on q, Q_p(Delta) the keys of p in the distance bin
around Delta, and sigma_p(Delta) the standard deviation of {a_pq : q in Q_p(Delta)}. Eq. 8:

    g_r(Delta) = 1/(sqrt(d) sigma_p(Delta)) * [ sum_q pi_pq c_r(p,q) / sum_q pi_pq
                                                - sum_q c_r(p,q) / |Q_p(Delta)| ]

and Eq. 9 normalizes the block gains, after aggregating them, into the FSG

    s_r(Delta) = (d/2) * g_r(Delta) / sum_r' g_r'(Delta)      (s_r = 1: equal contribution)

This script runs the native model (no intervention) and accumulates, for every
(layer, head, distance bin, RoPE block), the sum of g_r over sampled query rows and
documents, plus the number of (row, bin) pairs that contributed. Ratios are formed only in
fsg_aggregate.py, so per-rank outputs can simply be added.

Distance bins are 1K wide and only bins with Delta > D (= 4K) are kept: bin b holds
Delta in (D + b*w, D + (b+1)*w]. pi_pq is the model's softmax over all causal keys of p.

Documents: the k-th document (in file order) whose token count n satisfies
min_tokens <= n <= max_tokens is assigned to rank k % world, until num_docs documents are
taken. The default probe uses 500 documents of 64K-128K tokens (first 64K tokens used); documents
of 8K-64K tokens are used to see how the boundary moves with the distance scale.

Usage (one process per GPU):
    python probe_low_freq_band/fsg_probe.py --input data/probe_samples_64-128K.jsonl.gz \\
        --model models/Meta-Llama-3.1-8B \\
        --out-dir out/fsg/llama31 --rank 0 --world 8
    # Qwen3-8B-Base extended to 64K with training-free YaRN:
    python probe_low_freq_band/fsg_probe.py ... --model models/Qwen3-8B-Base --yarn-factor 2 --yarn-orig 32768

Partial RoPE (e.g. Qwen3.6-35B-A3B: 64 of 256 dims rotate, transformers >= 5): the FSG is
taken over the RoPE blocks of the rotated dims; the non-rotated dims are accumulated as one
extra position-independent term (sum_g_nope), so the partition check still covers the full
logit. Hybrid models are probed in their softmax-attention layers only.
"""

import argparse
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rope_boundary import default_inv_freq  # noqa: E402

DEFAULT_D = 4096
BIN_WIDTH = 1024
MAX_WINDOW = 65536

_PROBE = None
_ORIG = {}


# --------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------
class FSGProbe:
    """Read-only accumulator called with the rotated q/k of every probed attention layer."""

    def __init__(self, n_layers, n_heads, head_dim, window, D, bin_width, min_keys, device, block_chunk=8,
                 rot_dim=None):
        self.L, self.H, self.hd = n_layers, n_heads, head_dim
        self.rot = int(rot_dim or head_dim)           # partial RoPE: only the first rot dims rotate
        self.nb = self.rot // 2
        self.D, self.w = int(D), int(bin_width)
        self.NB = int(math.ceil((window - D) / bin_width))
        self.min_keys = int(min_keys)
        self.block_chunk = int(block_chunk)
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
        self.sum_g = z(self.L, self.H, self.NB, self.nb)
        self.sum_g_nope = z(self.L, self.H, self.NB) if self.rot < self.hd else None
        self.n_ok = z(self.L, self.H, self.NB)
        self.n_keys = z(self.NB)
        self.max_partition_err = 0.0
        self.rows = None
        self.seen_layers = set()   # hybrid models (Qwen3.6) only probe their full-attention layers

    def set_rows(self, rows):
        self.rows = rows

    @torch.no_grad()
    def __call__(self, attn, q_rot, k_rot):
        li = int(attn.layer_idx)
        rows = self.rows
        dev = q_rot.device
        n = k_rot.shape[2]
        R = int(rows.numel())
        hq, hkv = q_rot.shape[1], k_rot.shape[1]
        rep = hq // hkv
        half = self.nb
        scaling = float(attn.scaling)

        pos = torch.arange(n, device=dev)
        delta = rows[:, None] - pos[None, :]                         # (R, n)
        causal = delta >= 0
        far = delta > self.D
        bin_idx = torch.where(far, (delta - self.D - 1) // self.w, torch.full_like(delta, self.NB))
        bin_idx = bin_idx.clamp(max=self.NB)                         # NB = dropped (Delta <= D or acausal)
        NB1 = self.NB + 1

        cnt = torch.zeros(R, NB1, dtype=torch.float64, device=dev).scatter_add_(1, bin_idx, far.double())[:, : self.NB]
        if not self.seen_layers or li == min(self.seen_layers):   # count keys once per document
            self.n_keys += cnt.sum(0)
        self.seen_layers.add(li)

        def bsum(x):  # x: (rep, R, n[, c]) float64 -> (rep, R, NB[, c])
            idx = bin_idx.view(1, R, n, *([1] * (x.dim() - 3))).expand_as(x)
            shape = list(x.shape)
            shape[2] = NB1
            return torch.zeros(shape, dtype=torch.float64, device=dev).scatter_add_(2, idx, x)[:, :, : self.NB]

        cnt_b = cnt[None]                                            # (1, R, NB)
        for hk in range(hkv):
            h0 = hk * rep
            qg = q_rot[0, h0 : h0 + rep][:, rows].double()           # (rep, R, d)
            kk = k_rot[0, hk].double()                               # (n, d)
            a = torch.einsum("hrd,nd->hrn", qg, kk) * scaling       # full logits a_pq
            pi = torch.softmax(a.masked_fill(~causal[None], float("-inf")), dim=-1)
            s_pi = bsum(pi)
            s_a = bsum(a * far[None])
            s_a2 = bsum(a * a * far[None])
            s_pia = bsum(pi * a)
            var = (s_a2 - s_a * s_a / cnt_b.clamp_min(1.0)) / (cnt_b - 1.0).clamp_min(1.0)
            sigma = var.clamp_min(0.0).sqrt()
            ok = (cnt_b >= self.min_keys) & (s_pi > 0) & (sigma > 0)
            inv_sigma = torch.where(ok, 1.0 / sigma.clamp_min(1e-300), torch.zeros_like(sigma))
            mean_term = 1.0 / cnt_b.clamp_min(1.0)
            g_all = (s_pia / s_pi.clamp_min(1e-300) - s_a * mean_term) * inv_sigma

            g = torch.zeros(rep, R, self.NB, self.nb, dtype=torch.float64, device=dev)
            for r0 in range(0, self.nb, self.block_chunk):
                r1 = min(r0 + self.block_chunk, self.nb)
                # c_r(p, q) * (1/sqrt(d)) for blocks r0..r1-1 (rotate_half pairs dims r and r + d/2)
                c = (torch.einsum("hrb,nb->hrnb", qg[..., r0:r1], kk[:, r0:r1])
                     + torch.einsum("hrb,nb->hrnb", qg[..., half + r0 : half + r1], kk[:, half + r0 : half + r1])) * scaling
                s_pic = bsum(pi[..., None] * c)
                s_c = bsum(c * far[None, :, :, None])
                g[..., r0:r1] = (s_pic / s_pi.clamp_min(1e-300)[..., None] - s_c * mean_term[..., None]) * inv_sigma[..., None]
                del c, s_pic, s_c
            g_sum = g.sum(-1)
            if self.sum_g_nope is not None:
                # the non-rotated dims form one position-independent term (not a RoPE block)
                c = torch.einsum("hrd,nd->hrn", qg[..., self.rot:], kk[:, self.rot:]) * scaling
                g_nope = (bsum(pi * c) / s_pi.clamp_min(1e-300) - bsum(c * far[None]) * mean_term) * inv_sigma
                self.sum_g_nope[li, h0 : h0 + rep] += g_nope.sum(1)
                g_sum = g_sum + g_nope
                del c
            err = (g_sum - g_all).abs().max().item()
            self.max_partition_err = max(self.max_partition_err, err)
            self.sum_g[li, h0 : h0 + rep] += g.sum(1)
            self.n_ok[li, h0 : h0 + rep] += ok.double().sum(1)
            del a, pi, g

    def result(self):
        out = {
            "sum_g": self.sum_g.cpu().numpy(),
            "n_ok": self.n_ok.cpu().numpy(),
            "n_keys": self.n_keys.cpu().numpy(),
        }
        if self.sum_g_nope is not None:
            out["sum_g_nope"] = self.sum_g_nope.cpu().numpy()
        return out


def _make_forward(orig, apply_rotary_pos_emb, gated_q=False):
    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        probe = _PROBE
        if probe is not None:
            shape = (*hidden_states.shape[:-1], -1, self.head_dim)
            q = self.q_proj(hidden_states)
            if gated_q:                          # Qwen3.5/3.6: q_proj packs [query | output gate] per head
                q = q.view(*hidden_states.shape[:-1], -1, 2 * self.head_dim)[..., : self.head_dim]
            q = q.reshape(shape)
            k = self.k_proj(hidden_states).view(shape)
            if hasattr(self, "q_norm"):          # Qwen3 QK-norm
                q, k = self.q_norm(q), self.k_norm(k)
            cos, sin = position_embeddings
            q_rot, k_rot = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            probe(self, q_rot, k_rot)
            del q, k, q_rot, k_rot
        return orig(self, hidden_states, position_embeddings, attention_mask, **kwargs)

    return forward


def patch_attention():
    from transformers.models.llama import modeling_llama
    from transformers.models.mistral import modeling_mistral
    from transformers.models.qwen3 import modeling_qwen3

    targets = [(modeling_llama, modeling_llama.LlamaAttention, False),
               (modeling_mistral, modeling_mistral.MistralAttention, False),
               (modeling_qwen3, modeling_qwen3.Qwen3Attention, False)]
    try:  # transformers >= 5: Qwen3.5/3.6 MoE (full-attention layers only; linear layers have no RoPE)
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

        targets.append((modeling_qwen3_5_moe, modeling_qwen3_5_moe.Qwen3_5MoeAttention, True))
    except ImportError:
        pass
    for mod, cls, gated_q in targets:
        if cls not in _ORIG:
            _ORIG[cls] = cls.forward
            cls.forward = _make_forward(cls.forward, mod.apply_rotary_pos_emb, gated_q)


# --------------------------------------------------------------------------------------
# Model / data
# --------------------------------------------------------------------------------------
def pick_attn_impl(name):
    if name != "auto":
        return name
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def load_model(path, yarn_factor, yarn_orig, window, attn_impl, device="cuda"):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path)
    if hasattr(cfg, "text_config"):              # multimodal checkpoint: load the text-only causal LM
        cfg = cfg.get_text_config()
    if yarn_factor > 0:
        want = {"rope_type": "yarn", "factor": float(yarn_factor), "original_max_position_embeddings": int(yarn_orig)}
        raw = getattr(cfg, "rope_scaling", None)
        if raw and dict(raw) != want:
            raise SystemExit(f"checkpoint rope_scaling={raw} differs from requested {want}")
        cfg.rope_scaling = want
        cfg.max_position_embeddings = max(int(cfg.max_position_embeddings), int(window))
    model = AutoModelForCausalLM.from_pretrained(path, config=cfg, dtype=torch.bfloat16,
                                                 attn_implementation=pick_attn_impl(attn_impl))
    model = model.to(device).eval()
    model.config.use_cache = False
    return model


def tokenize_head(tok, text, max_tokens):
    budget = max_tokens * 8
    while True:
        ids = tok(text[:budget], add_special_tokens=False)["input_ids"]
        if len(ids) > max_tokens or budget >= len(text):
            return ids[:max_tokens]
        budget *= 2


def open_text(path):
    """Open a plain UTF-8 text file, or a gzip-compressed one when the name ends with .gz."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def iter_assigned_docs(paths, tok, text_key, min_tokens, max_tokens, num_docs, rank, world):
    """Yield (global_k, file, line_idx, n_tokens, ids) for the documents assigned to `rank`."""
    k = 0
    for path in paths:
        with open_text(path) as f:
            for idx, raw in enumerate(f):
                if num_docs and k >= num_docs:
                    return
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                text = obj.get(text_key) if isinstance(obj, dict) else None
                if not text:
                    continue
                ids = tokenize_head(tok, text, max_tokens + 1)
                n = len(ids)
                if n < min_tokens or n > max_tokens:
                    continue
                if k % world == rank:
                    yield k, path, idx, n, ids
                k += 1


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="JSONL file(s), one document per line")
    ap.add_argument("--text-key", default="content")
    ap.add_argument("--model", required=True)
    ap.add_argument("--yarn-factor", type=float, default=0.0, help=">0: apply training-free YaRN with this factor")
    ap.add_argument("--yarn-orig", type=int, default=32768, help="YaRN original_max_position_embeddings")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--num-docs", type=int, default=500, help="total documents over all ranks (0 = all)")
    ap.add_argument("--min-tokens", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=131072)
    ap.add_argument("--window", type=int, default=MAX_WINDOW, help="only the first min(n, window) tokens are used")
    ap.add_argument("--decay-D", type=int, default=DEFAULT_D, help="bins with Delta <= D are discarded")
    ap.add_argument("--bin-width", type=int, default=BIN_WIDTH)
    ap.add_argument("--rows", type=int, default=8, help="query rows per document")
    ap.add_argument("--row-span", type=int, default=1024,
                    help="query rows are spread evenly over the last row-span positions of the window")
    ap.add_argument("--min-keys", type=int, default=8, help="a (row, bin) needs at least this many keys")
    ap.add_argument("--attn-impl", default="auto", help="auto | flash_attention_2 | sdpa")
    args = ap.parse_args()

    if not 0 <= args.rank < args.world:
        raise SystemExit(f"rank={args.rank} not in [0, {args.world})")
    if min(args.min_tokens, args.window) <= args.decay_D + args.row_span:
        raise SystemExit("--min-tokens and --window must exceed --decay-D + --row-span")
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"fsg_r{args.rank}of{args.world}.npz")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; remove it or use another --out-dir")
    tag = f"[fsg r{args.rank}/{args.world}]"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.model_max_length = int(1e9)
    model = load_model(args.model, args.yarn_factor, args.yarn_orig, args.window, args.attn_impl)
    patch_attention()
    cfg = model.config
    n_layers, n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
    head_dim = int(getattr(cfg, "head_dim", 0) or cfg.hidden_size // n_heads)
    rot_dim = 2 * int(model.model.rotary_emb.inv_freq.numel())     # < head_dim for partial RoPE
    rope_params = dict(getattr(cfg, "rope_parameters", None) or {})  # transformers >= 5
    rope_theta = float(getattr(cfg, "rope_theta", None) or rope_params["rope_theta"])
    rope_scaling = getattr(cfg, "rope_scaling", None)
    if not rope_scaling and rope_params.get("rope_type", "default") != "default":
        rope_scaling = rope_params
    window = min(args.window, args.max_tokens)
    probe = FSGProbe(n_layers, n_heads, head_dim, window, args.decay_D, args.bin_width, args.min_keys, "cuda",
                     rot_dim=rot_dim)

    global _PROBE
    docs = []
    t0 = time.time()
    for k, path, idx, n, ids in iter_assigned_docs(args.input, tok, args.text_key, args.min_tokens,
                                                   args.max_tokens, args.num_docs, args.rank, args.world):
        W = min(n, window)
        ids_t = torch.tensor([ids[:W]], dtype=torch.long, device="cuda")
        probe.set_rows(torch.linspace(W - args.row_span, W - 1, args.rows).round().long().cuda())
        _PROBE = probe
        try:
            with torch.no_grad():
                model.model(input_ids=ids_t, use_cache=False)
        finally:
            _PROBE = None
        docs.append({"k": k, "file": os.path.abspath(path), "line": idx, "n_tokens": n, "W": W})
        print(f"{tag} doc {len(docs)} (k={k}) n={n} W={W} {(time.time() - t0) / len(docs):.1f}s/doc "
              f"partition_err={probe.max_partition_err:.2e}", flush=True)
        torch.cuda.empty_cache()

    if not docs:
        raise SystemExit(f"{tag} no document assigned to this rank")
    rotary = model.model.rotary_emb
    meta = {
        "model": os.path.abspath(args.model),
        "model_type": cfg.model_type,
        "rope_theta": rope_theta,
        "rope_scaling": dict(rope_scaling) if rope_scaling else None,
        "head_dim": head_dim,
        "rot_dim": rot_dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "probed_layers": sorted(probe.seen_layers),
        "inv_freq_effective": rotary.inv_freq.detach().double().cpu().tolist(),
        "inv_freq_original": default_inv_freq(rope_theta, rot_dim),
        "decay_D": args.decay_D,
        "bin_width": args.bin_width,
        "n_bins": probe.NB,
        "window": window,
        "rows": args.rows,
        "row_span": args.row_span,
        "min_keys": args.min_keys,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "num_docs_requested": args.num_docs,
        "n_docs": len(docs),
        "docs": docs,
        "partition_err": probe.max_partition_err,
    }
    np.savez_compressed(out_path, meta=json.dumps(meta), **probe.result())
    print(f"{tag} wrote {out_path} ({len(docs)} docs, max |sum_r g_r - g_all| = {probe.max_partition_err:.2e})",
          flush=True)


if __name__ == "__main__":
    main()
