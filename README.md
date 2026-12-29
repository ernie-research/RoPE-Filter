# RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection

English | [简体中文](README.zh.md)

<div align="center">
  <img src="https://img.shields.io/badge/Long--Context-Data%20Selection-blue" alt="Long-Context Data Selection">
  <img src="https://img.shields.io/badge/Continued%20Pre--Training-green" alt="Continued Pre-Training">
  <a href="https://arxiv.org/abs/2612.45342"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
</div>

## Quick Start

### 1. Environment

All commands below are run from the repository root. First create and activate a conda environment named `ropefilter`, then install dependencies:

```bash
# Create and activate the conda environment
conda create -n ropefilter python=3.10 -y
conda activate ropefilter

# Install dependencies
pip install -r requirements.txt
```

FlexAttention requires PyTorch >= 2.6. The code is written against transformers 4.57.

### 2. Models

Place the `Qwen3-8B-Base` checkpoint at `models/Qwen3-8B-Base/` and `Meta-Llama-3.1-8B` at `models/Meta-Llama-3.1-8B/`.

### 3. Find the Low-Frequency Band

#### 3.1 Theoretical boundary

```bash
python probe_low_freq_band/rope_boundary.py --config models/Qwen3-8B-Base --T 64K        # r* = 47, F = [47, 63]
python probe_low_freq_band/rope_boundary.py --config models/Meta-Llama-3.1-8B --T 64K   # r* = 39, F = [39, 63]
```

`T` is the distance scale in tokens used to compute the half-rotation boundary `r*(T)`. It defaults to `64K` (`65536`) and can be set with `--T` (e.g. `64K`, `128K`).

#### 3.2 Probe with sample documents (recommended)

Probe samples: `data/probe_samples_64-128K.jsonl.gz` (500 documents of 64K-128K tokens) and `data/probe_samples_128K+_part*.jsonl.gz` (500 documents of 128K+ tokens). Decompress them first:

```bash
gunzip data/probe_samples_64-128K.jsonl.gz
gunzip data/probe_samples_128K+_part*.jsonl.gz
```

```bash
NGPU=1 bash probe_low_freq_band/run_fsg.sh qwen3_8b_yarn
```

This runs the FSG probe on the 500 documents in `probe_samples_64-128K.jsonl` and prints the theoretical and empirical boundaries (also saved to `aggregate.txt`). For example, with `qwen3_8b_yarn` (Qwen3-8B-Base + YaRN 64K), the outputs are under `out/fsg/qwen3_8b_yarn/`:

- `figures/all_heads_*.png`: FSG histograms of all attention heads
- `figures/yarn_compare.png`: the same heads before and after YaRN
- `fsg_summary.json`: theoretical/empirical boundaries and head summary statistics
- `fsg_curves.npz`: FSG data used to draw the figures

Other settings (e.g. `llama31_8b`) produce a similar set of files under `out/fsg/<setting>/`.

| Setting | Model | r*(64K) |
|---|---|---|
| `qwen3_8b_yarn` | Qwen3-8B-Base + YaRN 64K | 47 |
| `llama31_8b` | Llama-3.1-8B | 39 |

### 4. Score Documents

```bash
NGPU=1 bash score_qwen3_8b_yarn/run_score.sh out/score/qwen3_8b_yarn data/data_to_score.jsonl
NGPU=1 bash score_llama31_8b/run_score.sh    out/score/llama31_8b    data/data_to_score.jsonl
```

`data/data_to_score.jsonl` contains 15 example documents (28K-136K tokens). The output `out/score/<model>/data_to_score.jsonl` is the input with a `ropefilter_score` field appended to each line. Replace `data/data_to_score.jsonl` with the path to your JSONL dataset.

## The Data Format

JSONL, one document per line. The text is read from `content` by default.

Input:

```json
{"data_id": "book-0001", "content": "This is a long pre-training document."}
```

Output:

```json
{"data_id": "book-0001", "content": "This is a long pre-training document.", "ropefilter_score": 0.3549}
```

`score.py` leaves all other content untouched and appends `ropefilter_score`.

## Citation

```bibtex
@misc{zhang2026ropefilteridentifyinglongrangedependencies,
      title={RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection},
      author={Suyu Zhang and Pengtao Ma and Jinlin Yu and Junhao Feng and Yakun Hu and Wanru Zhang and Runlong Li and Yi Liu and Weichong Yin and Dianhai Yu},
      year={2026},
      eprint={2612.45342},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.45342},
}
```
