# RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection

[English](README.md) | 简体中文

<div align="center">
  <img src="https://img.shields.io/badge/Long--Context-Data%20Selection-blue" alt="Long-Context Data Selection">
  <img src="https://img.shields.io/badge/Continued%20Pre--Training-green" alt="Continued Pre-Training">
  <a href="https://arxiv.org/abs/2612.45342"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
</div>

## 快速开始

### 1. 环境

后续所有命令均在仓库根目录执行。首先创建并激活名为 `ropefilter` 的 conda 环境，然后安装依赖：

```bash
# 创建并激活 conda 环境
conda create -n ropefilter python=3.10 -y
conda activate ropefilter

# 安装依赖
pip install -r requirements.txt
```

FlexAttention 需要 PyTorch >= 2.6，代码基于 transformers 4.57。

### 2. 模型

将 `Qwen3-8B-Base` 权重放到 `models/Qwen3-8B-Base/`，将 `Meta-Llama-3.1-8B` 权重放到 `models/Meta-Llama-3.1-8B/`。

### 3. 寻找低频段

#### 3.1 理论边界计算

```bash
python probe_low_freq_band/rope_boundary.py --config models/Qwen3-8B-Base --T 64K        # r* = 47, F = [47, 63]
python probe_low_freq_band/rope_boundary.py --config models/Meta-Llama-3.1-8B --T 64K   # r* = 39, F = [39, 63]
```

`T` 是计算半旋转边界 `r*(T)` 所用的距离尺度（token 数），默认 `64K`（`65536`），可通过 `--T` 指定其他长度（如 `64K`、`128K`）。

#### 3.2 探针样本探测（推荐）

探针样本：`data/probe_samples_64-128K.jsonl.gz`（500 条 64K-128K token 文档）和 `data/probe_samples_128K+_part*.jsonl.gz`（500 条 128K+ token 文档）。运行前先解压：

```bash
gunzip data/probe_samples_64-128K.jsonl.gz
gunzip data/probe_samples_128K+_part*.jsonl.gz
```

```bash
NGPU=1 bash probe_low_freq_band/run_fsg.sh qwen3_8b_yarn
```

该命令在 `probe_samples_64-128K.jsonl` 的 500 条文档上运行 FSG 探针，输出理论边界与实测边界（同时保存到 `aggregate.txt`）。以 `qwen3_8b_yarn`（Qwen3-8B-Base + YaRN 64K）为例，结果生成在 `out/fsg/qwen3_8b_yarn/` 下：

- `figures/all_heads_*.png`：所有注意力头的 FSG 直方图
- `figures/yarn_compare.png`：YaRN 前后相同注意力头的 FSG 对比
- `fsg_summary.json`：理论/实测边界和注意力头汇总统计
- `fsg_curves.npz`：绘制上述图所用的 FSG 数据

其他设置（如 `llama31_8b`）在 `out/fsg/<setting>/` 下生成类似结构的文件。

| 设置 | 模型 | r*(64K) |
|---|---|---|
| `qwen3_8b_yarn` | Qwen3-8B-Base + YaRN 64K | 47 |
| `llama31_8b` | Llama-3.1-8B | 39 |

### 4. 文档打分

```bash
NGPU=1 bash score_qwen3_8b_yarn/run_score.sh out/score/qwen3_8b_yarn data/data_to_score.jsonl
NGPU=1 bash score_llama31_8b/run_score.sh    out/score/llama31_8b    data/data_to_score.jsonl
```

`data/data_to_score.jsonl` 包含 15 篇示例文档（28K-136K token）。输出为 `out/score/<model>/data_to_score.jsonl`，在输入每行上追加 `ropefilter_score` 字段。将 `data/data_to_score.jsonl` 替换成实际待打分的 JSONL 数据集路径即可。

## 数据格式

JSONL，每行一篇文档。文本默认放在 `content` 字段。

输入：

```json
{"data_id": "book-0001", "content": "This is a long pre-training document."}
```

输出：

```json
{"data_id": "book-0001", "content": "This is a long pre-training document.", "ropefilter_score": 0.3549}
```

`score.py` 保留其余内容不变，在每行追加 `ropefilter_score`。

## 引用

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
