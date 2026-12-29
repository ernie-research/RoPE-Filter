"""RoPE-Filter long-range low-frequency decay for Qwen3-8B-Base extended to 64K with YaRN.

For a document with n_i tokens:

    W_i = min(n_i, 64K)        scoring window (only the first W_i tokens are used)
    D   = 4096                 local window, never decayed
    m   = 8                    the first m tokens (0-based key positions 0..m-1) are never decayed
    F   = [47, 63]             low-frequency RoPE blocks, from Eq. 10 at T = 64K with the
                               original Qwen3-8B-Base RoPE configuration

For a query at position p and a key at position q (Delta = p - q >= 0):

    g(p, q) = 1                                 if q < m or 0 <= Delta <= D
            = 1 - ((Delta - D) / (W_i - D))^2   if q >= m and D < Delta < W_i

    a_decay(p, q) = (1/sqrt(d)) * [ sum_{r not in F} c_r(p, q) + g(p, q) * sum_{r in F} c_r(p, q) ]

where c_r is the contribution of 2D RoPE block r to the q.k inner product. The softmax scale
stays the model's native 1/sqrt(d) (with YaRN, the attention scaling is already folded into
cos/sin by transformers).

Implementation
--------------
For D < Delta < W_i the quadratic factor is a rank-3 bilinear form in positions. With
x = pos / (W_i - D) and c = D / (W_i - D):

    g = 1 - (x_p - c - x_q)^2 = [1 - (x_p - c)^2] * 1 + [2 (x_p - c)] * x_q + [-1] * x_q^2

so the decayed logits can be produced by one inner product of augmented q/k vectors, without
materializing the S x S logit matrix. The low-rank form cannot express the m-token exemption,
so keys are split into two disjoint mask regions that together cover all causal keys:

    branch 0  (Delta >= 0) & ((Delta <= D) | (q < m))   original rotated q/k
    branch 1  (Delta > D) & (q >= m)                    augmented q/k (low band scaled by g)

Each branch runs FlexAttention and returns its log-sum-exp; the outputs are merged exactly by
LSE weights, which is identical to a single softmax over the concatenated logits. The original
(undecayed) branch runs the same code path with the augmentation turned off, so the two
forward passes differ only in the intervention.

Padding: sequences may be right-padded to a bucketed length P_i >= W_i to limit torch.compile
recompilations. Valid query rows p <= W_i - 1 only see keys with Delta <= W_i - 1 < W_i, so the
polynomial form is exact on every valid pair; pad rows never enter the PPL.
"""

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

try:  # torch >= 2.10 exposes LSE through return_aux; older versions use return_lse
    from torch.nn.attention.flex_attention import AuxRequest

    _AUX_LSE = AuxRequest(lse=True)
except ImportError:  # pragma: no cover
    _AUX_LSE = None

from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    apply_rotary_pos_emb,
)

_NEG = -1.0e30
DEFAULT_D = 4096          # local window D
DEFAULT_M = 8             # number of leading key positions exempt from decay
MAX_WINDOW = 65536        # W_i = min(n_i, MAX_WINDOW)
BOUNDARY_T = 65536        # distance scale T used by Eq. 10 to choose F
YARN_FACTOR = 2.0         # 32K -> 64K
YARN_ORIG_MAX_POS = 32768
DEFAULT_LOW_BAND = (47, 63)

_COMPILE = os.environ.get("ROPEFILTER_NO_COMPILE", "0") != "1"
if _COMPILE:
    # Every padded length bucket triggers one compilation. If dynamo's cache limit is hit it
    # silently falls back to the eager flex_attention path, which materializes S x S scores
    # and runs out of memory at 64K.
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = 1024
_flex_attention = torch.compile(flex_attention, dynamic=False) if _COMPILE else flex_attention

_ORIG_FORWARD = Qwen3Attention.forward
_PATCHED = False
_CTX: Optional["DecayContext"] = None
_BLOCK_MASK_CACHE = {}
_ROPE_CHECKED = set()


# --------------------------------------------------------------------------------------
# Definitions (also used by verify.py)
# --------------------------------------------------------------------------------------
def scoring_window(n_tokens: int, max_window: int = MAX_WINDOW) -> int:
    """W_i = min(n_i, 64K)."""
    return min(int(n_tokens), int(max_window))


def decay_factor(delta, D: int = DEFAULT_D, W: int = MAX_WINDOW):
    """Distance part of Eq. 12 for keys q >= m: 1 for Delta <= D, 1 - ((Delta-D)/(W-D))^2 for
    D < Delta < W. Delta >= W never occurs inside the scoring window; it is mapped to 0 so the
    function is total. Accepts python numbers or tensors."""
    if isinstance(delta, torch.Tensor):
        d = delta.double()
        t = (d - D) / (W - D)
        val = torch.where(d <= D, torch.ones_like(d), 1.0 - t * t)
        return torch.where(d >= W, torch.zeros_like(val), val)
    if delta <= D:
        return 1.0
    if delta >= W:
        return 0.0
    t = (delta - D) / (W - D)
    return 1.0 - t * t


def g_matrix(seq_len: int, D: int, W: int, m: int, device="cpu") -> torch.Tensor:
    """(seq, seq) float64 matrix of g(p, q) from Eq. 12; non-causal entries are 0."""
    idx = torch.arange(seq_len, device=device)
    d = idx[:, None] - idx[None, :]
    g = decay_factor(d, D, W)
    g = torch.where(idx[None, :] < m, torch.ones_like(g), g)
    return torch.where(d >= 0, g, torch.zeros_like(g))


def original_inv_freq(theta: float, head_dim: int):
    """theta_r = b^(-2r/d) of the original (unscaled) RoPE configuration."""
    return [1.0 / (theta ** ((2 * r) / head_dim)) for r in range(head_dim // 2)]


def half_rotation_band(inv_freq, T: int = BOUNDARY_T) -> Tuple[int, int]:
    """Eq. 10-11: F = { r : theta_r * T <= pi } = [r*(T), d/2 - 1]."""
    inv = [float(x) for x in inv_freq]
    for r, f in enumerate(inv):
        if f * T <= math.pi:
            return r, len(inv) - 1
    raise ValueError(f"no RoPE block satisfies theta_r * T <= pi at T={T}")


def parse_band(spec) -> Optional[Tuple[int, ...]]:
    """'47-63' -> (47..63); '0,3,7' -> (0,3,7); '' / None -> None (use the default band)."""
    if spec is None or str(spec).strip() == "":
        return None
    s = str(spec).strip()
    if "-" in s and "," not in s:
        lo, hi = (int(x) for x in s.split("-"))
        if lo > hi:
            raise ValueError(f"invalid band {s!r}")
        return tuple(range(lo, hi + 1))
    return tuple(sorted({int(x) for x in s.split(",") if x.strip()}))


def band_dims(head_dim: int, blocks: Sequence[int]):
    """transformers' rotate_half layout pairs dims r and r + d/2 into RoPE block r."""
    half = head_dim // 2
    blk = sorted(set(int(r) for r in blocks))
    if not blk or blk[0] < 0 or blk[-1] >= half:
        raise ValueError(f"band blocks must be a non-empty subset of [0, {half - 1}], got {blk}")
    return blk + [r + half for r in blk]


# --------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------
def branch_mask_mods(D: int, m: int):
    """(unmodified, decayed): disjoint, union = all causal keys."""

    def unmodified_mod(b, h, q_idx, kv_idx):
        d = q_idx - kv_idx
        return (d >= 0) & ((d <= D) | (kv_idx < m))

    def decayed_mod(b, h, q_idx, kv_idx):
        return ((q_idx - kv_idx) > D) & (kv_idx >= m)

    return unmodified_mod, decayed_mod


def get_block_masks(seq_len: int, D: int, m: int, device):
    """BlockMasks depend only on (padded length, D, m), not on W_i, so they are cached."""
    key = (seq_len, D, m, str(device))
    cached = _BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    mods = branch_mask_mods(D, m)
    try:  # _compile avoids materializing a dense S x S mask at 64K
        if not _COMPILE:
            raise RuntimeError("compile disabled")
        masks = tuple(
            create_block_mask(mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device, _compile=True)
            for mod in mods
        )
    except Exception:  # older torch without _compile, or a backend that cannot compile it
        masks = tuple(
            create_block_mask(mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device) for mod in mods
        )
    _BLOCK_MASK_CACHE[key] = masks
    return masks


# --------------------------------------------------------------------------------------
# YaRN loading and checks
# --------------------------------------------------------------------------------------
def yarn_rope_scaling(factor: float = YARN_FACTOR, orig: int = YARN_ORIG_MAX_POS) -> dict:
    return {"rope_type": "yarn", "factor": float(factor), "original_max_position_embeddings": int(orig)}


def check_yarn(model, factor: float = YARN_FACTOR, orig: int = YARN_ORIG_MAX_POS) -> float:
    """Fail loudly unless the model really runs training-free YaRN with the requested factor."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rotary = getattr(model, "model", model).rotary_emb
    rope_type = getattr(rotary, "rope_type", "default")
    if rope_type != "yarn":
        raise ValueError(f"rope_type={rope_type}, expected yarn (Qwen3-8B-Base extended to 64K)")
    sc = dict(getattr(model.config, "rope_scaling", None) or {})
    if float(sc.get("factor", -1)) != float(factor) or int(sc.get("original_max_position_embeddings", -1)) != int(orig):
        raise ValueError(f"rope_scaling={sc} does not match factor={factor}, original_max_position_embeddings={orig}")
    want_inv, want_scaling = ROPE_INIT_FUNCTIONS["yarn"](model.config, device="cpu")
    err = (rotary.inv_freq.double().cpu() - want_inv.double()).abs().max().item()
    if err > 1e-9:
        raise ValueError(f"inv_freq differs from an independent YaRN computation: max|diff|={err:.3e}")
    got_scaling = float(getattr(rotary, "attention_scaling", 1.0))
    if abs(got_scaling - float(want_scaling)) > 1e-9:
        raise ValueError(f"attention_scaling={got_scaling}, expected {float(want_scaling)}")
    return got_scaling


def load_model_with_yarn(
    model_path: str,
    factor: float = YARN_FACTOR,
    orig: int = YARN_ORIG_MAX_POS,
    window: int = MAX_WINDOW,
    dtype=torch.bfloat16,
    device: str = "cuda",
):
    """Load Qwen3-8B-Base and extend it to 64K with training-free YaRN (in-memory config only).

    A checkpoint that already carries rope_scaling must match the requested YaRN setting."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_path)
    want = yarn_rope_scaling(factor, orig)
    raw = getattr(cfg, "rope_scaling", None)
    if raw:
        got = dict(raw)
        if got.get("rope_type", got.get("type")) != "yarn" or float(got.get("factor", -1)) != float(factor) or int(
            got.get("original_max_position_embeddings", orig)
        ) != int(orig):
            raise SystemExit(f"checkpoint rope_scaling={got} differs from {want}")
    else:
        cfg.rope_scaling = want
    if int(getattr(cfg, "max_position_embeddings", 0)) < window:
        cfg.max_position_embeddings = int(window)
    model = AutoModelForCausalLM.from_pretrained(model_path, config=cfg, dtype=dtype, attn_implementation="sdpa")
    model = model.to(device).eval()
    model.config.use_cache = False
    scaling = check_yarn(model, factor, orig)
    rotary = model.model.rotary_emb
    info = {
        "rope_type": rotary.rope_type,
        "rope_theta": float(model.config.rope_theta),
        "rope_scaling": dict(model.config.rope_scaling),
        "max_position_embeddings": int(model.config.max_position_embeddings),
        "attention_scaling": scaling,
        "head_dim": int(rotary.inv_freq.shape[0]) * 2,
    }
    return model, info


# --------------------------------------------------------------------------------------
# Per-document context
# --------------------------------------------------------------------------------------
def position_coeffs(seq_len: int, D: int, W: int, device):
    """(q_coefs, k_coefs), each (1, 1, seq, 3) float32, with
    sum_t q_coefs[p, t] * k_coefs[q, t] = 1 - ((p - q - D) / (W - D))^2.
    The denominator is this document's W_i - D."""
    scale = float(W - D)
    x = torch.arange(seq_len, device=device, dtype=torch.float64) / scale
    a = x - D / scale
    q_coefs = torch.stack([1.0 - a * a, 2.0 * a, torch.full_like(a, -1.0)], dim=-1)
    k_coefs = torch.stack([torch.ones_like(x), x, x * x], dim=-1)
    return q_coefs.float()[None, None], k_coefs.float()[None, None]


def _pow2_at_least(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass
class DecayContext:
    D: int
    m: int
    W: int                      # scoring window W_i (= number of valid tokens)
    seq_len: int                # executed (possibly padded) length P_i >= W_i
    band: Tuple[int, ...]       # decayed RoPE blocks F
    identity: bool              # True: original model (no decay)
    block_masks: Tuple
    low_dims: Optional[torch.Tensor] = None
    q_coefs: Optional[torch.Tensor] = None
    k_coefs: Optional[torch.Tensor] = None
    aug_dim: int = 0


def default_band(model, T: int = BOUNDARY_T) -> Tuple[int, ...]:
    """F from Eq. 10-11 with the original RoPE configuration (rope_theta, head_dim)."""
    rotary = getattr(model, "model", model).rotary_emb
    head_dim = int(rotary.inv_freq.shape[0]) * 2
    lo, hi = half_rotation_band(original_inv_freq(float(model.config.rope_theta), head_dim), T)
    return tuple(range(lo, hi + 1))


def make_decay_context(
    model,
    seq_len: int,
    n_valid: int,
    weak: bool = True,
    D: int = DEFAULT_D,
    m: int = DEFAULT_M,
    max_window: int = MAX_WINDOW,
    band: Optional[Sequence[int]] = None,
    require_yarn: bool = True,
    yarn_factor: float = YARN_FACTOR,
    device=None,
) -> DecayContext:
    """Context for one forward pass. `n_valid` is the number of real tokens fed to the model
    (the caller truncates to the scoring window). weak=False gives the original model.

    band=None uses the default band (Eq. 10-11 at T=64K with the original RoPE config, i.e.
    [47, 63] for Qwen3-8B-Base); an explicit band is used for the band ablations."""
    n_valid = int(n_valid)
    if n_valid > max_window:
        raise ValueError(f"n_valid={n_valid} exceeds the scoring window {max_window}; truncate first")
    W = scoring_window(n_valid, max_window)
    if W <= D:
        raise ValueError(f"W_i={W} must exceed D={D}")
    if seq_len < n_valid:
        raise ValueError(f"seq_len={seq_len} < n_valid={n_valid}")
    if m < 0:
        raise ValueError(f"m={m} must be >= 0")

    base = getattr(model, "model", model)
    rotary = base.rotary_emb
    if device is None:
        device = next(base.parameters()).device
    head_dim = int(rotary.inv_freq.shape[0]) * 2
    if require_yarn and id(model) not in _ROPE_CHECKED:
        check_yarn(model, yarn_factor, YARN_ORIG_MAX_POS)
        _ROPE_CHECKED.add(id(model))

    if band is None:
        blocks = default_band(model)
        if require_yarn and (blocks[0], blocks[-1]) != DEFAULT_LOW_BAND:
            raise ValueError(f"Eq. 10 gives F=[{blocks[0]}, {blocks[-1]}], expected {DEFAULT_LOW_BAND}")
    else:
        blocks = tuple(sorted(set(int(r) for r in band)))

    ctx = DecayContext(
        D=D,
        m=m,
        W=W,
        seq_len=seq_len,
        band=blocks,
        identity=not weak,
        block_masks=get_block_masks(seq_len, D, m, device),
    )
    if weak:
        ctx.low_dims = torch.tensor(band_dims(head_dim, blocks), device=device)
        ctx.q_coefs, ctx.k_coefs = position_coeffs(seq_len, D, W, device)
        ctx.aug_dim = _pow2_at_least(head_dim + 2 * int(ctx.low_dims.numel()))
    return ctx


class decay_context:
    """`with decay_context(ctx):` routes Qwen3Attention through RoPE-Filter; ctx=None keeps
    the native transformers forward."""

    def __init__(self, ctx: Optional[DecayContext]):
        self.ctx = ctx
        self.prev = None

    def __enter__(self):
        global _CTX
        self.prev, _CTX = _CTX, self.ctx
        return self.ctx

    def __exit__(self, *exc):
        global _CTX
        _CTX = self.prev
        return False


# --------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------
def augment_low_freq(x: torch.Tensor, coefs: torch.Tensor, low_dims: torch.Tensor, aug_dim: int) -> torch.Tensor:
    """x: (B, H, S, d) rotated. Returns (B, H, S, aug_dim):
        [:d]                 x, with the low-band dims multiplied by coefs[..., 0]
        [d : d+n]            coefs[..., 1] * x[low_dims]
        [d+n : d+2n]         coefs[..., 2] * x[low_dims]
        rest                 zero padding (execution only)
    so that q_aug . k_aug = sum_{r not in F} c_r + g * sum_{r in F} c_r."""
    b, h, s, dh = x.shape
    n = int(low_dims.numel())
    xf = x.float()
    xl = xf[..., low_dims]
    out = torch.zeros(b, h, s, aug_dim, dtype=torch.float32, device=x.device)
    out[..., :dh] = xf
    out[..., low_dims] = xl * coefs[..., 0:1]
    out[..., dh : dh + n] = xl * coefs[..., 1:2]
    out[..., dh + n : dh + 2 * n] = xl * coefs[..., 2:3]
    return out.to(x.dtype)


def _merge_branches(outs, lses, out_dtype):
    """Exact LSE merge (= one softmax over all keys). A branch with no keys in a row has
    lse = -inf/nan and gets weight 0."""
    lse = torch.stack([l.float() for l in lses], dim=0)
    lse = torch.nan_to_num(lse, nan=_NEG, neginf=_NEG, posinf=_NEG)
    w = torch.exp(lse - lse.amax(dim=0, keepdim=True))
    w = w / w.sum(dim=0, keepdim=True).clamp_min(1e-20)
    acc = None
    for i, o in enumerate(outs):
        term = torch.nan_to_num(o.float(), nan=0.0, posinf=0.0, neginf=0.0) * w[i].unsqueeze(-1)
        acc = term if acc is None else acc + term
    return acc.to(out_dtype)


def _flex_with_lse(q, k, v, block_mask, scaling, enable_gqa):
    if _AUX_LSE is not None:
        out, aux = _flex_attention(
            q, k, v, block_mask=block_mask, scale=scaling, enable_gqa=enable_gqa, return_aux=_AUX_LSE
        )
        return out, aux.lse
    return _flex_attention(q, k, v, block_mask=block_mask, scale=scaling, enable_gqa=enable_gqa, return_lse=True)


def branch_attention(q_orig, k_orig, q_dec, k_dec, v, block_masks, scaling: float):
    """Branch 0 uses the original rotated q/k, branch 1 the (possibly augmented) q/k."""
    enable_gqa = q_orig.shape[1] != k_orig.shape[1]
    outs, lses = [], []
    for q_b, k_b, bm in ((q_orig, k_orig, block_masks[0]), (q_dec, k_dec, block_masks[1])):
        o, lse = _flex_with_lse(q_b, k_b, v, bm, scaling, enable_gqa)
        outs.append(o)
        lses.append(lse)
    return _merge_branches(outs, lses, q_orig.dtype)


def dense_reference(q_rot, k_rot, v, D, W, m, low_dims, scaling):
    """float64 ground truth of Eq. 13: build all logits with the low band scaled by g(p, q),
    apply the causal mask, then one softmax. Used only by verify.py."""
    s = q_rot.shape[-2]
    rep = q_rot.shape[1] // k_rot.shape[1]
    k_rep = k_rot.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    dim_mask = torch.zeros(q_rot.shape[-1], dtype=torch.bool, device=q_rot.device)
    dim_mask[low_dims] = True
    dot_hi = torch.matmul(q_rot * (~dim_mask), (k_rep * (~dim_mask)).transpose(-1, -2))
    dot_lo = torch.matmul(q_rot * dim_mask, (k_rep * dim_mask).transpose(-1, -2))
    idx = torch.arange(s, device=q_rot.device)
    delta = idx[:, None] - idx[None, :]
    logits = (dot_hi + g_matrix(s, D, W, m, device=q_rot.device) * dot_lo) * scaling
    logits = torch.where(delta >= 0, logits, torch.full_like(logits, float("-inf")))
    return torch.matmul(torch.softmax(logits, dim=-1), v_rep)


def decay_attention_forward(attn, hidden_states, position_embeddings, ctx: DecayContext):
    input_shape = hidden_states.shape[:-1]
    if input_shape[-1] != ctx.seq_len:
        raise ValueError(f"seq_len mismatch: hidden={input_shape[-1]} ctx={ctx.seq_len}")
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    if ctx.identity:
        q_dec, k_dec = q_rot, k_rot
    else:
        q_dec = augment_low_freq(q_rot, ctx.q_coefs, ctx.low_dims, ctx.aug_dim)
        k_dec = augment_low_freq(k_rot, ctx.k_coefs, ctx.low_dims, ctx.aug_dim)
    out = branch_attention(q_rot, k_rot, q_dec, k_dec, v, ctx.block_masks, attn.scaling)
    out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return attn.o_proj(out), None


def _patched_forward(self, hidden_states, position_embeddings, attention_mask=None,
                     past_key_values=None, cache_position=None, **kwargs):
    ctx = _CTX
    if ctx is None:
        return _ORIG_FORWARD(self, hidden_states, position_embeddings, attention_mask,
                             past_key_values=past_key_values, cache_position=cache_position, **kwargs)
    return decay_attention_forward(self, hidden_states, position_embeddings, ctx)


def patch_attention():
    """Replace Qwen3Attention.forward (idempotent). Without a context it is the native forward."""
    global _PATCHED
    if not _PATCHED:
        Qwen3Attention.forward = _patched_forward
        _PATCHED = True


def unpatch_attention():
    global _PATCHED
    if _PATCHED:
        Qwen3Attention.forward = _ORIG_FORWARD
        _PATCHED = False
