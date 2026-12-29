#!/usr/bin/env python3
"""Per-head FSG histograms from fsg_aggregate.py output (fsg_curves.npz).

All figures show s_r per RoPE block at the reference distance (Delta ~ 64K):
bars = s_r, dashed line = equal contribution (s_r = 1), dotted line = r*(T).

    allheads  every head of the model, about --per-page heads per PNG (whole layers per page).
              Layers without RoPE attention (linear-attention layers of hybrid models) are skipped.
    compare   the same heads in two runs, one row per run (before / after YaRN).
              Default: three heads concentrated in the low band of the first run.

Usage:
    python probe_low_freq_band/fsg_plot.py allheads --curves out/fsg/llama31_8b/fsg_curves.npz --out out/fsg/llama31_8b/figures/all_heads
    python probe_low_freq_band/fsg_plot.py compare  --curves out/fsg/qwen3_8b/fsg_curves.npz \\
        --curves-b out/fsg/qwen3_8b_yarn/fsg_curves.npz --suffix-b " (YaRN)" --out out/fsg/qwen3_8b_yarn/figures/yarn_compare
"""

import argparse
import json
import os

import numpy as np


def load_curves(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["summary"] = json.loads(str(z["meta"]))
    return out


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7, "axes.linewidth": 0.8,
    })
    import matplotlib.pyplot as plt

    return plt


def save(fig, out, dpi=300):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out + ".png", dpi=dpi, bbox_inches="tight")
    print(f"-> {out}.png")


def ref_range(c):
    ref = int(c["ref_bin"])
    return int(c["edges"][ref]) + 1, int(c["edges"][ref + 1])


def pick_heads(c, n_conc=5):
    low = c["low_mean_head_ref"]                       # (L, H)
    L, H = low.shape
    flat = [(l, h) for l in range(L) for h in range(H) if np.isfinite(low[l, h])]
    conc = [(l, h) for l, h in flat if low[l, h] > 1.0]
    if conc:  # representative: the more concentrated half, spread over the layers
        cut = np.median([low[lh] for lh in conc])
        conc = [lh for lh in conc if low[lh] >= cut]
        sel = [conc[int(i)] for i in np.linspace(0, len(conc) - 1, min(n_conc, len(conc))).round()]
    else:
        sel = []
    weakest = min(flat, key=lambda lh: low[lh])
    if weakest not in sel:
        sel.append(weakest)
    return sel


def parse_heads(spec):
    return [tuple(int(x) for x in t.split(":")) for t in spec.split(",")]


def head_bar(ax, c, l, h, title, ylabel, small=False):
    from matplotlib.ticker import MaxNLocator

    shat = c["shat_head_ref"]
    nb = shat.shape[-1]
    ax.bar(np.arange(nb), np.nan_to_num(shat[l, h]), width=0.85, color="#1f4e9c", linewidth=0)
    ax.axhline(1.0, color="k", ls="--", lw=0.5 if small else 0.7)
    ax.axvline(int(c["r_star_T"]) - 0.5, color="crimson", ls=":", lw=0.8 if small else 1.1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3 if small else "auto", integer=True))
    if small:
        ax.set_title(title, fontsize=6, pad=1.5)
        ax.set_xticks([0, int(c["r_star_T"]), nb - 1])
        ax.tick_params(labelsize=5, length=1.5, pad=1)
        return
    ax.set_title(title)
    ax.set_xlabel("RoPE Block")
    if ylabel:
        ax.set_ylabel(r"$\hat{s}_r$")


def plot_allheads(args):
    plt = setup_matplotlib()
    c = load_curves(args.curves)
    low = c["low_mean_head_ref"]
    L, H = low.shape
    layers = [l for l in range(L) if np.isfinite(low[l]).any()]   # skip layers without RoPE attention
    ncols = min(H, args.cols)
    rows_per_layer = (H + ncols - 1) // ncols
    per_page = max(1, args.per_page // H)
    lo, hi = ref_range(c)
    title = args.title or os.path.basename(c["summary"]["model"].rstrip("/"))
    pages = [layers[i: i + per_page] for i in range(0, len(layers), per_page)]
    for p, page in enumerate(pages):
        nrows = rows_per_layer * len(page)
        fig, axes = plt.subplots(nrows, ncols, figsize=(1.15 * ncols, 0.95 * nrows), squeeze=False)
        for k, l in enumerate(page):
            for h in range(H):
                ax = axes[k * rows_per_layer + h // ncols][h % ncols]
                head_bar(ax, c, l, h, f"L{l} H{h}", False, small=True)
        for k in range(len(page)):
            for j in range(H, rows_per_layer * ncols):
                axes[k * rows_per_layer + j // ncols][j % ncols].axis("off")
        fig.suptitle(f"{title}: per-head FSG at $\\Delta\\in$[{lo}, {hi}], $r^*$={int(c['r_star_T'])}, "
                     f"layers {page[0]}-{page[-1]} ({p + 1}/{len(pages)})", y=1.0)
        fig.tight_layout(h_pad=0.4, w_pad=0.2)
        save(fig, f"{args.out}_{p + 1:02d}", dpi=args.dpi)
        plt.close(fig)


def plot_compare(args):
    plt = setup_matplotlib()
    ca, cb = load_curves(args.curves), load_curves(args.curves_b)
    if ca["shat_head_ref"].shape != cb["shat_head_ref"].shape:
        raise SystemExit("the two runs have different (layers, heads, blocks)")
    heads = parse_heads(args.heads) if args.heads else pick_heads(ca, n_conc=3)[:3]
    n = len(heads)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 4.4), squeeze=False)
    for row, (c, suffix) in enumerate(((ca, args.suffix_a), (cb, args.suffix_b))):
        for i, (l, h) in enumerate(heads):
            head_bar(axes[row][i], c, l, h, f"Layer {l} Head {h}{suffix}", i == 0)
    fig.tight_layout()
    save(fig, args.out)
    print("heads:", heads)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("allheads")
    p.add_argument("--curves", required=True)
    p.add_argument("--per-page", type=int, default=128, help="about this many heads per PNG (whole layers)")
    p.add_argument("--cols", type=int, default=16, help="panels per row")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True, help="output prefix; pages are written as <out>_01.png, ...")
    p = sub.add_parser("compare")
    p.add_argument("--curves", required=True, help="first run (top row), heads are chosen from it")
    p.add_argument("--curves-b", required=True, help="second run (bottom row)")
    p.add_argument("--heads", default="", help="'layer:head,...'; empty = automatic choice from --curves")
    p.add_argument("--suffix-a", default="", help="appended to the top-row titles")
    p.add_argument("--suffix-b", default="", help="appended to the bottom-row titles, e.g. ' (YaRN)'")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"allheads": plot_allheads, "compare": plot_compare}[args.kind](args)


if __name__ == "__main__":
    main()
