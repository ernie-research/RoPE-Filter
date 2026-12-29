#!/usr/bin/env python3
"""Half-rotation boundary of the active low-frequency RoPE region.

For a distance scale T (in tokens, default 64K), block r is in the low-frequency
band iff its phase over T stays within half a rotation:

    B(T) = { r : theta_r * T <= pi } = { r >= r*(T) },
    r*(T) = ceil( d * ln(T / pi) / (2 * ln b) )      (closed form for theta_r = b^(-2r/d))

and the decayed band is F = {r*(T), ..., d/2 - 1} (Eq. 11).

RoPE frequencies theta_r are fixed per supported model:

  Qwen3-0.6B-Base, Qwen3-8B-Base (including YaRN 64K), Qwen3.6-35B-A3B
             theta_r = b^(-2r/d) from the model's original/native RoPE configuration.
  Meta-Llama-3.1-8B
             effective frequencies after llama3 RoPE scaling.

This module is pure Python (no torch / transformers) so the boundary can be checked
from a config.json alone. The scaled-RoPE formula mirrors transformers'
`modeling_rope_utils` (llama3).

Usage:
    python rope_boundary.py --preset qwen3-8b-base
    python rope_boundary.py --preset llama-3.1-8b --T 131072
    python rope_boundary.py --config models/Meta-Llama-3.1-8B
"""

import argparse
import json
import math
import os

BOUNDARY_T = 65536

# Only the RoPE-related fields of the public configs are needed.
PRESETS = {
    "qwen3-0.6b-base": {
        "rope_theta": 1000000.0,
        "head_dim": 128,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "max_position_embeddings": 32768,
        "rope_scaling": None,
    },
    "qwen3-8b-base": {
        "rope_theta": 1000000.0,
        "head_dim": 128,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "max_position_embeddings": 32768,
        "rope_scaling": None,
    },
    "llama-3.1-8b": {
        "rope_theta": 500000.0,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    },
    "qwen3.6-35b-a3b": {
        "rope_theta": 10000000.0,
        "head_dim": 256,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "partial_rotary_factor": 0.25,
        "max_position_embeddings": 262144,
        "rope_scaling": None,
    },
}


def normalize_config(cfg):
    """Flatten the RoPE fields of newer configs: multimodal checkpoints keep them under
    text_config, and transformers 5 moves rope_theta / rope_scaling / partial_rotary_factor
    into rope_parameters (e.g. Qwen3.6-35B-A3B)."""
    cfg = dict(cfg.get("text_config") or cfg)
    rp = cfg.get("rope_parameters")
    if rp:
        rp = dict(rp)
        if cfg.get("rope_theta") is None:
            cfg["rope_theta"] = rp.get("rope_theta")
        if cfg.get("partial_rotary_factor") is None and rp.get("partial_rotary_factor") is not None:
            cfg["partial_rotary_factor"] = rp["partial_rotary_factor"]
        if not cfg.get("rope_scaling") and rp.get("rope_type", "default") != "default":
            cfg["rope_scaling"] = rp
    return cfg


def head_dim_of(cfg):
    """Number of rotated dims d (= head_dim * partial_rotary_factor); d/2 RoPE blocks."""
    hd = cfg.get("head_dim")
    hd = int(hd) if hd else int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])
    return int(hd * float(cfg.get("partial_rotary_factor") or 1.0))


def default_inv_freq(base, dim):
    """theta_r = b^(-2r/d), r = 0..d/2-1."""
    return [1.0 / (base ** ((2 * r) / dim)) for r in range(dim // 2)]


def llama3_inv_freq(base, dim, rs):
    """transformers `_compute_llama3_parameters`."""
    inv = default_inv_freq(base, dim)
    factor = float(rs["factor"])
    low_ff = float(rs["low_freq_factor"])
    high_ff = float(rs["high_freq_factor"])
    old_ctx = float(rs["original_max_position_embeddings"])
    low_wl = old_ctx / low_ff
    high_wl = old_ctx / high_ff
    out = []
    for f in inv:
        wl = 2.0 * math.pi / f
        if wl < high_wl:
            out.append(f)
        elif wl > low_wl:
            out.append(f / factor)
        else:
            smooth = (old_ctx / wl - low_ff) / (high_ff - low_ff)
            out.append((1.0 - smooth) * f / factor + smooth * f)
    return out


def uses_llama3_scaling(rope_scaling):
    """Whether the model uses llama3-scaled effective RoPE frequencies."""
    rs = rope_scaling or {}
    return (rs.get("rope_type") or rs.get("type")) == "llama3"


def inv_freq_from_config(cfg):
    """Per-block angular frequencies theta_r for the model's fixed RoPE configuration."""
    base = float(cfg["rope_theta"])
    dim = head_dim_of(cfg)
    rs = cfg.get("rope_scaling") or None
    if uses_llama3_scaling(rs):
        return llama3_inv_freq(base, dim, rs)
    return default_inv_freq(base, dim)


def half_rotation_start(inv_freq, T=BOUNDARY_T):
    """r*(T) = min{ r : theta_r * T <= pi }. Requires theta_r to be decreasing in r so
    that B(T) is a suffix {r*, ..., d/2-1}. Returns None if no block qualifies."""
    inv = [float(x) for x in inv_freq]
    if any(inv[i + 1] >= inv[i] for i in range(len(inv) - 1)):
        raise ValueError("inv_freq is not strictly decreasing; B(T) is not a suffix")
    for r, f in enumerate(inv):
        if f * T <= math.pi:
            return r
    return None


def closed_form_start(base, dim, T=BOUNDARY_T):
    """Eq. 10 closed form for theta_r = b^(-2r/d)."""
    return max(0, math.ceil(dim * math.log(T / math.pi) / (2.0 * math.log(base))))


def low_band(inv_freq, T=BOUNDARY_T):
    """F = B(T) = [r*(T), d/2 - 1] (Eq. 11)."""
    r = half_rotation_start(inv_freq, T)
    if r is None:
        raise ValueError(f"no RoPE block satisfies theta_r * T <= pi at T={T}")
    return r, len(inv_freq) - 1


def boundary_curve(inv_freq, deltas):
    """r*(Delta) for each distance (len(inv_freq) when no block qualifies)."""
    nb = len(inv_freq)
    out = []
    for d in deltas:
        r = half_rotation_start(inv_freq, d) if d > 0 else 0
        out.append(nb if r is None else r)
    return out


def parse_token_count(value):
    """Parse T as an integer or with a K/M suffix, e.g. 65536, 64K, 1M."""
    s = str(value).strip().upper()
    mult = 1
    if s.endswith("K"):
        mult, s = 1024, s[:-1]
    elif s.endswith("M"):
        mult, s = 1024 ** 2, s[:-1]
    tokens = int(float(s) * mult)
    if tokens <= 0:
        raise ValueError("T must be positive")
    return tokens


def load_config(path):
    if os.path.isdir(path):
        path = os.path.join(path, "config.json")
    with open(path, encoding="utf-8") as f:
        return normalize_config(json.load(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", choices=sorted(PRESETS))
    src.add_argument("--config", help="config.json or a model directory")
    ap.add_argument("--T", type=parse_token_count, default=BOUNDARY_T,
                    help="distance scale in tokens (default 64K; accepts e.g. 65536, 64K, 1M)")
    args = ap.parse_args()

    cfg = PRESETS[args.preset] if args.preset else load_config(args.config)
    inv = inv_freq_from_config(cfg)
    lo, hi = low_band(inv, args.T)
    dim = head_dim_of(cfg)
    print(f"T={args.T} rotary_dim={dim} rope_theta={cfg['rope_theta']} "
          f"rope_scaling={cfg.get('rope_scaling')}")
    print(f"r*(T) = {lo}   F = [{lo}, {hi}]  ({hi - lo + 1} blocks)")
    if not uses_llama3_scaling(cfg.get("rope_scaling")):
        print(f"closed form ceil(d ln(T/pi) / (2 ln b)) = {closed_form_start(float(cfg['rope_theta']), dim, args.T)}")
    for r in (lo - 1, lo):
        if 0 <= r < len(inv):
            print(f"  block {r}: theta_r * T = {inv[r] * args.T:.4f}  (pi = {math.pi:.4f})")


if __name__ == "__main__":
    main()
