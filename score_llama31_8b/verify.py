#!/usr/bin/env python3
"""Numerical self-checks for the Llama-3.1-8B RoPE-Filter implementation.

Every check compares the implementation against a property that holds by construction:

  1. decay factor (Eq. 12): endpoints, monotonicity, per-document W_i
  2. low band (Eq. 10-11): the effective llama3 frequencies of Llama-3.1-8B give F = [39, 63];
     rotate_half dim pairing r <-> {r, r + d/2}
  3. rank-3 coefficients reproduce g exactly on every D < Delta < W pair
  4. two-branch FlexAttention + LSE merge == float64 dense reference of Eq. 13
     (full window, shorter W_i, m-token exemption, decay off == plain causal attention)
  5. tiny Llama model: decay-off patched model == native transformers; rows p <= D + m are
     unchanged by the decay; later rows change
  6. right padding does not change PPL or score
  7. tiny llama3-RoPE model passes check_rope; a default-RoPE model is rejected
  8. optional: real Llama-3.1-8B (--real-model, --real-input)

Runs on CPU or GPU. On CPU set ROPEFILTER_NO_COMPILE=1.

    ROPEFILTER_NO_COMPILE=1 python score_llama31_8b/verify.py --device cpu
    python score_llama31_8b/verify.py --real-model models/Meta-Llama-3.1-8B --real-input data/data_to_score.jsonl
"""

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rope_filter_attn as rf  # noqa: E402
import score as sc  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def rope_rotate(x, pos, inv):
    """rotate_half RoPE in float64."""
    ang = pos * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1)
    sin = torch.cat([ang.sin(), ang.sin()], -1)
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


def test_decay_factor(D=rf.DEFAULT_D):
    W = 65536
    check("g/Delta<=D is 1", rf.decay_factor(0, D, W) == 1.0 and rf.decay_factor(D, D, W) == 1.0)
    check("g/Delta=D+1 is just below 1", 0.999 < rf.decay_factor(D + 1, D, W) < 1.0)
    g_last = rf.decay_factor(W - 1, D, W)
    check("g/Delta=W-1 is small and positive", 0.0 < g_last < 1e-4, f"g={g_last:.3e}")
    d = torch.arange(D, W)
    g = rf.decay_factor(d, D, W)
    check("g/monotone non-increasing on [D, W)", bool((g[1:] <= g[:-1]).all()))
    for n, want in ((16384, 16384), (65535, 65535), (65536, 65536), (200000, 65536)):
        check(f"W_i/min({n}, 64K) = {want}", rf.scoring_window(n) == want)
    check("g/short document uses its own W_i",
          rf.decay_factor(16384, D, 32768) < rf.decay_factor(16384, D, 65536) - 0.1)
    gm = rf.g_matrix(64, 8, 64, 8)
    check("g/first m key columns are never decayed", bool((gm[:, :8][torch.tril(torch.ones(64, 8, dtype=torch.bool))] == 1).all()))


def llama31_config(**over):
    from transformers import LlamaConfig

    kw = dict(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8, rope_theta=500000.0,
              max_position_embeddings=131072,
              rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
    kw.update(over)
    return LlamaConfig(**kw)


def test_band():
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    inv, _ = ROPE_INIT_FUNCTIONS["llama3"](llama31_config(), device="cpu")
    inv = inv.double().tolist()
    lo, hi = rf.half_rotation_band(inv, rf.BOUNDARY_T)
    check("band/Llama-3.1-8B effective llama3 frequencies at T=64K give F=[39,63]",
          (lo, hi) == rf.DEFAULT_LOW_BAND, f"F=[{lo},{hi}]")
    check("band/theta_38*T > pi >= theta_39*T", inv[38] * 65536 > math.pi >= inv[39] * 65536,
          f"{inv[38] * 65536:.4f} / {inv[39] * 65536:.4f}")
    dims = rf.band_dims(128, range(39, 64))
    check("band/rotate_half dims", dims == list(range(39, 64)) + list(range(103, 128)), f"{len(dims)} dims")
    check("band/parse", rf.parse_band("39-63") == tuple(range(39, 64)) and rf.parse_band("") is None
          and rf.parse_band("3,0,7") == (0, 3, 7))


def test_coeffs(seq=300, D=40, W=300):
    qc, kc = rf.position_coeffs(seq, D, W, "cpu")
    poly = (qc[0, 0].double() @ kc[0, 0].double().T)
    idx = torch.arange(seq)
    delta = idx[:, None] - idx[None, :]
    mask = (delta > D) & (delta < W)
    want = rf.decay_factor(delta, D, W)
    err = (poly - want)[mask].abs().max().item()
    check("coeffs/rank-3 form == g on all D<Delta<W pairs", err < 1e-5, f"max|diff|={err:.2e}")


def test_branch_attention(device, seq=256, D=48, m=8, heads=4, kv_heads=2, head_dim=64, theta=1e4):
    torch.manual_seed(0)
    scaling = head_dim ** -0.5
    band = tuple(range(20, 32))
    low_dims = torch.tensor(rf.band_dims(head_dim, band), device=device)
    aug_dim = 1 << (head_dim + 2 * len(low_dims) - 1).bit_length()
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim))
    q_raw = torch.randn(1, heads, seq, head_dim, dtype=torch.float64, device=device)
    k_raw = torch.randn(1, kv_heads, seq, head_dim, dtype=torch.float64, device=device)
    v_raw = torch.randn(1, kv_heads, seq, head_dim, dtype=torch.float64, device=device)

    def run(n, W, P, m_):
        pos = torch.arange(n, dtype=torch.float64, device=device)[:, None]
        q_rot, k_rot = rope_rotate(q_raw[:, :, :n], pos, inv), rope_rotate(k_raw[:, :, :n], pos, inv)
        v = v_raw[:, :, :n]
        gt = rf.dense_reference(q_rot, k_rot, v, D, W, m_, low_dims, scaling)
        pad = lambda x: torch.cat([x, torch.zeros(*x.shape[:2], P - n, x.shape[-1], dtype=x.dtype, device=device)], 2)  # noqa: E731
        qo, ko, vo = pad(q_rot).float(), pad(k_rot).float(), pad(v).float()
        qc, kc = rf.position_coeffs(P, D, W, device)
        qa = rf.augment_low_freq(qo, qc, low_dims, aug_dim)
        ka = rf.augment_low_freq(ko, kc, low_dims, aug_dim)
        masks = rf.get_block_masks(P, D, m_, torch.device(device))
        out = rf.branch_attention(qo, ko, qa, ka, vo, masks, scaling)[:, :, :n]
        ident = rf.branch_attention(qo, ko, qo, ko, vo, masks, scaling)[:, :, :n]
        causal = rf.dense_reference(q_rot, k_rot, v, 10 ** 9, 2 * 10 ** 9, m_, low_dims, scaling)
        return out, gt, ident, causal

    out, gt, ident, causal = run(seq, seq, seq, m)
    e = (out.double() - gt).abs().max().item()
    check(f"attn/FlexAttention two branches + LSE == dense Eq.13 (W={seq}, m={m})", e < 2e-4, f"max|diff|={e:.2e}")
    e = (ident.double() - causal).abs().max().item()
    check("attn/decay off == plain causal attention", e < 2e-4, f"max|diff|={e:.2e}")
    e = (out[:, :, : D + m + 1] - ident[:, :, : D + m + 1]).abs().max().item()
    check(f"attn/rows p<=D+m={D + m} are unchanged", e == 0.0, f"max|diff|={e:.2e}")
    e = (out[:, :, D + m + 1:] - ident[:, :, D + m + 1:]).abs().max().item()
    check("attn/later rows are changed", e > 1e-4, f"max|diff|={e:.2e}")

    n = 180
    out_s, gt_s, _, _ = run(n, n, seq, m)
    e = (out_s.double() - gt_s).abs().max().item()
    check(f"attn/shorter document W_i={n} padded to {seq} == dense reference", e < 2e-4, f"max|diff|={e:.2e}")
    _, gt_fixed, _, _ = run(n, seq, seq, m)
    check("attn/per-document W_i changes the result", (gt_s - gt_fixed).abs().max().item() > 1e-4)
    _, gt_m0, _, _ = run(seq, seq, seq, 0)
    check("attn/m-token exemption changes the result", (gt - gt_m0).abs().max().item() > 1e-4)


def tiny_model(device, llama3=False, seq_max=1024):
    from transformers import LlamaConfig, LlamaForCausalLM

    kw = {}
    if llama3:
        kw["rope_scaling"] = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                              "high_freq_factor": 4.0, "original_max_position_embeddings": seq_max // 8}
    cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                      max_position_embeddings=seq_max, rope_theta=10000.0, tie_word_embeddings=False, **kw)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
    model.config._attn_implementation = "eager"
    with torch.no_grad():  # Llama has no QK-norm; enlarge q/k so attention is not near-uniform
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(8.0)
            layer.self_attn.k_proj.weight.mul_(8.0)
    return model


def test_model(device, seq=256, D=48, m=8):
    model = tiny_model(device)
    band = tuple(range(20, 32))
    ids = torch.randint(0, 512, (1, seq), device=device)
    rf.unpatch_attention()
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=False).logits
    rf.patch_attention()
    kw = dict(D=D, m=m, max_window=seq, band=band, require_llama3=False)
    with torch.no_grad(), rf.decay_context(rf.make_decay_context(model, seq, seq, weak=False, **kw)):
        strong = model(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), rf.decay_context(rf.make_decay_context(model, seq, seq, weak=True, **kw)):
        weak = model(input_ids=ids, use_cache=False).logits
    e = (strong - native).abs().max().item()
    check("model/decay-off patched model == native transformers", e < 2e-3 * max(native.abs().max().item(), 1.0),
          f"max|diff|={e:.2e}")
    e = (weak[:, : D + m + 1] - strong[:, : D + m + 1]).abs().max().item()
    check(f"model/positions p<=D+m={D + m} unchanged by decay", e < 1e-5, f"max|diff|={e:.2e}")
    check("model/decay changes later positions", (weak - strong).abs().max().item() > 1e-3)

    # padding invariance of PPL and score
    n = 200
    s1 = sc.score_document(model, ids[:, :n], D, m, window=n, pad_id=0, band=band, require_llama3=False)
    s2 = sc.score_document(model, ids[:, :n], D, m, window=seq, pad_id=0, band=band, require_llama3=False)
    check("pad/score with padding to a longer bucket == unpadded",
          abs(s1[0] - s2[0]) < 1e-5 and abs(s1[1] - s2[1]) < 1e-4 * s1[1] and s2[4] >= n,
          f"S={s1[0]:.6f}/{s2[0]:.6f} P={s1[4]}/{s2[4]}")
    check("score/n_scored = W_i - D", s1[3] == n - D, f"n_scored={s1[3]}")

    # mean_nll counts exactly targets t in (D, W]
    with torch.no_grad():
        hidden = model.model(input_ids=ids[:, :n], use_cache=False).last_hidden_state
        logits = model.lm_head(hidden).float()
    ref = torch.nn.functional.cross_entropy(logits[0, D - 1 : n - 1], ids[0, D:n]).item()
    got, cnt = sc.mean_nll(model, hidden, ids[:, :n], n, D)
    check("score/NLL over 1-based targets D < t <= W_i", abs(got - ref) < 1e-5 and cnt == n - D, f"{got:.6f} vs {ref:.6f}")
    rf.unpatch_attention()


def test_rope_guard(device):
    scaled = tiny_model(device, llama3=True)
    ok = True
    try:
        rf.check_rope(scaled, require_llama3=True)
    except ValueError:
        ok = False
    check("rope/tiny llama3-RoPE model passes check_rope", ok)
    plain = tiny_model(device)
    rejected = False
    try:
        rf.make_decay_context(plain, 256, 256, weak=True, D=48, max_window=256, band=(20,), require_llama3=True)
    except ValueError:
        rejected = True
    check("rope/default-RoPE model is rejected when require_llama3=True", rejected)
    rejected = False
    try:
        rf.make_decay_context(plain, 256, 40, weak=True, D=48, max_window=256, band=(20,), require_llama3=False)
    except ValueError:
        rejected = True
    check("guard/W_i <= D is rejected", rejected)


def test_real(model_path, input_path, n_docs, window):
    import json

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.model_max_length = int(1e9)
    model, info = rf.load_model(model_path)
    check("real/llama3 RoPE config", info["rope_type"] == "llama3", str(info))
    band = rf.default_band(model)
    check("real/Eq.10 band from the loaded model is [39,63]", (band[0], band[-1]) == rf.DEFAULT_LOW_BAND)
    rf.patch_attention()
    with open(input_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_docs:
                break
            ids_l = sc.tokenize_head(tok, json.loads(line)["content"], window)
            if len(ids_l) <= rf.DEFAULT_D:
                continue
            ids = torch.tensor([ids_l], device="cuda")
            s_dec0 = sc.score_document(model, ids, rf.DEFAULT_D, rf.DEFAULT_M, window, 0)
            ppl_native, _, _ = sc.window_ppl(model, ids, rf.DEFAULT_D, rf.DEFAULT_M, window, weak=False, native=True,
                                             pad_id=0, band=None, require_llama3=True)
            rel = abs(ppl_native - s_dec0[1]) / ppl_native
            check(f"real/doc{i} decay-off PPL == native PPL", rel < 5e-3, f"{s_dec0[1]:.4f} vs {ppl_native:.4f}")
            check(f"real/doc{i} score is finite", math.isfinite(s_dec0[0]),
                  f"S={s_dec0[0]:.5f} PPL {s_dec0[1]:.4f} -> {s_dec0[2]:.4f} W={len(ids_l)}")
    rf.unpatch_attention()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--real-model", default=None)
    ap.add_argument("--real-input", default=None)
    ap.add_argument("--real-docs", type=int, default=1)
    ap.add_argument("--real-window", type=int, default=16384)
    args = ap.parse_args()

    test_decay_factor()
    test_band()
    test_coeffs()
    test_branch_attention(args.device)
    test_model(args.device)
    test_rope_guard(args.device)
    if args.real_model:
        if not args.real_input:
            raise SystemExit("--real-model needs --real-input")
        test_real(args.real_model, args.real_input, args.real_docs, args.real_window)
    print(f"\n{len(FAILED)} check(s) failed" if FAILED else "\nall checks passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
