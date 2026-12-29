#!/usr/bin/env python3
"""Aggregate fsg_probe.py outputs into FSG spectra and detect the low-frequency boundary.

Pooled FSG (Eq. 9), aggregated over all layers, heads, query rows and documents before
normalizing:

    G_r(Delta) = sum_{layer, head, row, doc} g_r(Delta)
    s_r(Delta) = (d/2) * G_r(Delta) / sum_r' G_r'(Delta)

Per-head FSG uses the same formula restricted to one head.

Boundaries reported for every distance bin (Delta = bin center) and at the reference
distance T (default 64K, the bin whose center is closest to T among bins with data):

  theoretical  r*(Delta) = min{ r : theta_r * Delta <= pi }       (Eq. 10)
               theta_r follows the fixed per-model RoPE configuration of rope_boundary.py
  empirical    the start of the longest suffix of blocks {r, ..., d/2-1} whose pooled FSG
               is >= 1 (at least equal contribution)

A head counts as concentrated in the low-frequency region when its mean FSG over
F = [r*(T), d/2-1] at the reference bin exceeds 1.

Outputs in --out:
    fsg_summary.json   boundaries, head statistics, pooled FSG at T
    fsg_curves.npz     arrays used by fsg_plot.py

Usage:
    python fsg_aggregate.py --npz-dir out/fsg/llama31 --out out/fsg/llama31
    python fsg_aggregate.py --npz-dir out/fsg/qwen3_yarn --out out/fsg/qwen3_yarn
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rope_boundary import boundary_curve, half_rotation_start, uses_llama3_scaling  # noqa: E402

CONSISTENT_KEYS = ("model", "rope_theta", "rope_scaling", "head_dim", "n_layers", "n_heads",
                   "decay_D", "bin_width", "n_bins", "window", "inv_freq_effective")


def load(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "fsg_r*of*.npz")))
    if not files:
        raise SystemExit(f"no fsg_r*of*.npz under {dirs}")
    acc, meta, docs, perr = {}, None, [], 0.0
    for p in files:
        z = np.load(p, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        if meta is None:
            meta = m
        else:
            diff = [k for k in CONSISTENT_KEYS if m.get(k) != meta.get(k)]
            if diff:
                raise SystemExit(f"{p} differs from the other files in {diff}")
        docs += m["docs"]
        perr = max(perr, float(m.get("partition_err") or 0.0))
        for k in ("sum_g", "n_ok", "n_keys", "sum_g_nope"):
            if k in z.files:
                acc[k] = acc.get(k, 0) + z[k]
    keyset = {(d["file"], d["line"]) for d in docs}
    if len(keyset) != len(docs):
        raise SystemExit("the same document appears in more than one file")
    meta = dict(meta)
    meta["n_docs_total"] = len(docs)
    meta["n_files"] = len(files)
    meta["partition_err"] = perr
    return acc, meta


def normalize(G):
    """(..., nb) block gains -> FSG (d/2) * G / sum G; NaN where the total is not positive."""
    nb = G.shape[-1]
    tot = G.sum(-1, keepdims=True)
    return np.divide(nb * G, tot, out=np.full(G.shape, np.nan), where=tot > 0)


def empirical_start(shat):
    """Start of the longest suffix with FSG >= 1; d/2 (= no block) if the last block is < 1."""
    nb = len(shat)
    r = nb
    while r > 0 and np.isfinite(shat[r - 1]) and shat[r - 1] >= 1.0:
        r -= 1
    return r


def aggregate(acc, meta, T, ref_delta=None):
    sum_g, n_ok = acc["sum_g"], acc["n_ok"]            # (L, H, NB, nb), (L, H, NB)
    L, H, NB, nb = sum_g.shape
    D, w = int(meta["decay_D"]), int(meta["bin_width"])
    lo = D + w * np.arange(NB)
    edges = np.concatenate([lo, [lo[-1] + w]])         # bin b: (edges[b], edges[b+1]]
    centers = lo + 0.5 * w + 0.5
    valid = n_ok.sum((0, 1)) > 0

    shat_pooled = normalize(sum_g.sum((0, 1)))         # (NB, nb)
    inv = (meta["inv_freq_effective"] if uses_llama3_scaling(meta.get("rope_scaling"))
           else meta["inv_freq_original"])
    inv = [float(x) for x in inv]
    r_theory = np.array(boundary_curve(inv, centers), dtype=np.int64)
    r_emp = np.array([empirical_start(shat_pooled[b]) if valid[b] else -1 for b in range(NB)])

    T_target = float(T if ref_delta is None else ref_delta)
    vidx = np.where(valid)[0]
    if vidx.size == 0:
        raise SystemExit("no bin has data")
    ref = int(vidx[np.argmin(np.abs(centers[vidx] - T_target))])
    r_star_T = half_rotation_start(inv, T)
    if r_star_T is None:
        raise SystemExit(f"no RoPE block satisfies theta_r * T <= pi at T={T}")

    shat_head = normalize(sum_g[:, :, ref, :])         # (L, H, nb)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # layers without RoPE attention are all-NaN
        low_mean = np.nanmean(shat_head[:, :, r_star_T:], axis=-1)
    ok_head = np.isfinite(low_mean)
    concentrated = ok_head & (low_mean > 1.0)

    # Partial RoPE: FSG is normalized over the RoPE blocks only; the non-rotated dims are one
    # extra position-independent term, reported as its share of the total gain.
    nope_share = None
    if "sum_g_nope" in acc:
        g_rope, g_nope = sum_g[:, :, ref, :].sum(), acc["sum_g_nope"][:, :, ref].sum()
        nope_share = float(g_nope / (g_rope + g_nope))

    summary = {
        "model": meta["model"],
        "rope_theta": meta["rope_theta"],
        "rope_scaling": meta["rope_scaling"],
        "head_dim": meta["head_dim"],
        "T": T,
        "n_docs": meta["n_docs_total"],
        "n_files": meta["n_files"],
        "max_partition_err": meta["partition_err"],
        "bin_width": w,
        "decay_D": D,
        "reference_bin": {"index": ref, "delta_range": [int(edges[ref]) + 1, int(edges[ref + 1])],
                          "center": float(centers[ref])},
        "r_star_theory_T": int(r_star_T),
        "low_band_theory_T": [int(r_star_T), nb - 1],
        "r_star_empirical_ref_bin": int(r_emp[ref]),
        "r_star_theory_ref_bin": int(r_theory[ref]),
        "fsg_pooled_ref_bin": [None if not np.isfinite(x) else float(x) for x in shat_pooled[ref]],
        "heads_total": int(L * H),
        "heads_with_data": int(ok_head.sum()),
        "heads_concentrated_in_low_band": int(concentrated.sum()),
        "frac_heads_concentrated": float(concentrated.sum() / max(ok_head.sum(), 1)),
        "rot_dim": int(meta.get("rot_dim") or meta["head_dim"]),
        "nope_gain_share_ref_bin": nope_share,
        "per_bin": [
            {"delta_range": [int(edges[b]) + 1, int(edges[b + 1])], "r_star_theory": int(r_theory[b]),
             "r_star_empirical": int(r_emp[b])}
            for b in range(NB) if valid[b]
        ],
    }
    curves = {
        "edges": edges, "centers": centers, "valid": valid, "shat_pooled": shat_pooled,
        "shat_head_ref": shat_head, "low_mean_head_ref": low_mean, "r_theory": r_theory,
        "r_empirical": r_emp, "ref_bin": np.array(ref), "r_star_T": np.array(r_star_T),
        "inv_freq": np.array(inv), "T": np.array(T),
    }
    return summary, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz-dir", nargs="+", required=True)
    ap.add_argument("--T", type=int, default=65536, help="distance scale for r*(T) and the reference bin")
    ap.add_argument("--ref-delta", type=int, default=None, help="reference distance if different from T")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    acc, meta = load(args.npz_dir)
    summary, curves = aggregate(acc, meta, args.T, args.ref_delta)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fsg_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "fsg_curves.npz"), meta=json.dumps(summary), **curves)

    ref = summary["reference_bin"]
    print(f"model={summary['model']} docs={summary['n_docs']}")
    print(f"reference bin Delta in {ref['delta_range']}")
    print(f"theoretical r*(T={args.T}) = {summary['r_star_theory_T']}  F = {summary['low_band_theory_T']}")
    print(f"empirical boundary at reference bin = {summary['r_star_empirical_ref_bin']}")
    print(f"heads concentrated in F: {summary['heads_concentrated_in_low_band']}/{summary['heads_with_data']} "
          f"({100 * summary['frac_heads_concentrated']:.1f}%)")
    if summary["nope_gain_share_ref_bin"] is not None:
        print(f"partial RoPE (rot_dim={summary['rot_dim']}/{summary['head_dim']}): "
              f"non-rotated dims carry {100 * summary['nope_gain_share_ref_bin']:.1f}% of the pooled gain")
    print("Delta_hi   r*_theory  r*_empirical")
    for row in summary["per_bin"][:: max(1, len(summary["per_bin"]) // 12)]:
        print(f"{row['delta_range'][1]:8d}   {row['r_star_theory']:9d}  {row['r_star_empirical']:12d}")
    print(f"-> {args.out}/fsg_summary.json, fsg_curves.npz")


if __name__ == "__main__":
    main()
