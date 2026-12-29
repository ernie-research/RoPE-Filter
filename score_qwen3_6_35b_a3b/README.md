# Qwen3.6-35B-A3B

RoPE-Filter adapted to Qwen3.6-35B-A3B. The method is unchanged (D = 4096, m = 8,
W_i = min(n_i, 64K)). What changes is how the model computes attention:

- 40 layers: 30 Gated DeltaNet (linear attention, no positional encoding) and 10 softmax-attention
  layers (every 4th). The decay is applied in every head of the 10 softmax-attention layers.
- Partial RoPE: `head_dim = 256`, `partial_rotary_factor = 0.25`, so 64 dims rotate (32 blocks).
  Block r pairs dims r and r + 32. Dims 64-255 carry no position and are never decayed.
- Interleaved mRoPE. For text, the three position axes are equal and the cos/sin equal plain 1-D
  RoPE. `check_rope` verifies this on the loaded model.
- `q_proj` also outputs a per-head sigmoid gate. QK-norm is applied before RoPE.
- The native context is 256K (`rope_theta = 1e7`, no scaling), so 64K needs no YaRN.

Band (T = 64K, native RoPE):

```
python probe_low_freq_band/rope_boundary.py --config models/Qwen3.6-35B-A3B
# r*(T) = 20   F = [20, 31]  (12 blocks)
```

## Requirements

Needs transformers >= 5.6 (model_type `qwen3_5_moe`) and flash-linear-attention for the Gated
DeltaNet layers (without it transformers falls back to a slow torch implementation). The main
scoring environments are pinned to transformers 4.x, so use a separate environment:

```
pip install -r score_qwen3_6_35b_a3b/requirements.txt
```

The bf16 weights take about 67 GB, so use 80 GB H-series GPUs.

## Usage

```
ROPEFILTER_NO_COMPILE=1 python score_qwen3_6_35b_a3b/verify.py --device cpu
python score_qwen3_6_35b_a3b/verify.py --real-model models/Qwen3.6-35B-A3B \
    --real-input data/data_to_score.jsonl --real-docs 2 --real-window 65536
NGPU=1 bash score_qwen3_6_35b_a3b/run_score.sh out/score/qwen36 data/data_to_score.jsonl
```

FSG histograms of all RoPE heads (softmax-attention layers only):

```
NGPU=1 bash probe_low_freq_band/run_fsg.sh qwen36_35b_a3b
```
