# FedSpec-LoRA: Spectral Consensus-Conflict Decomposition for Heterogeneous Federated LLM Fine-Tuning

Official implementation and paper source for **FedSpec-LoRA**, a parameter-free, zero-extra-inference-cost spectral consensus-conflict decomposition framework for heterogeneous federated fine-tuning of Large Language Models (LLMs).

---

## Key Highlights

- **Exact $O(Kr)$ Low-Rank Spectral Basis**: Avoids materializing $d_{\text{out}} \times d_{\text{in}}$ matrices via weighted stacking + reduced QR-SVD (**6.0x faster**, **34x lower server GPU VRAM**, and **0 MB vs. 24.3 GB extra residual RAM** compared to FedEx-LoRA on Qwen2.5-7B).
- **Zero-Magic-Number Spectral Consensus-Conflict Decomposition**:
  - Layer-level $L_2$ coherence $\rho = \|\bar{\Delta W}\|_F / \sqrt{\sum_k p_k \|\Delta W_k\|_F^2}$
  - Direction-level $L_2$ coherence $c_j = |\sum_k p_k s_{k,j}| / \sqrt{\sum_k p_k s_{k,j}^2}$, effective consensus $c_j^{\text{eff}} = \rho \cdot c_j$
  - Client-adaptive orthogonal residual weight $w_{k,\text{orth}} = 1 - \rho \sqrt{\eta_k}$
- **Native Heterogeneous LoRA Rank Support**: Seamlessly aggregates clients with mixed ranks (e.g., $r_k \in \{4, 8, 16\}$) without zero-padding distortion.
- **Cross-Family Empirical Insight**: Across Qwen2.5-1.5B, Qwen2.5-7B, and Llama-3.2-3B, Self-Attention layers consistently exhibit higher cross-client spectral consensus than FFN layers.

---

## Repository Structure

```text
FedSpec-LoRA/
├── src/
│   ├── fed_methods.py            # FedSpec-LoRA (fedspec_l2) + baselines (FedIT, FFA-LoRA, FedSA-LoRA, FLoRA, FedEx-LoRA) & ablations
│   ├── run_fedlora.py            # Unified federated training & evaluation harness (supports --hetero_ranks & --grad_ckpt)
│   ├── prepare_data.py           # Builds Multi-Task NLP (SST-2/AGNews/BoolQ/SciQ) & Dolly-15k Non-IID splits
│   ├── prepare_cross_domain.py   # Builds 4-Silo Cross-Domain benchmark (MedQA, Finance, LexGLUE Legal, ARC-Challenge)
│   └── summarize_results.py      # Aggregates JSON experiment logs into comparison tables
├── scripts/
│   ├── run_reproduce.sh          # One-click reproduction script for Linux / AutoDL GPUs
│   ├── plot_fig1.py              # Plots 28-layer Attention vs. FFN Spectral Consensus curves
│   └── generate_paper_figures.py # Generates publication-grade PDF figures (Fig 1, 2, 3)
├── results/
│   ├── final_experiment_report.md
│   ├── fedspec_l2_cls.json       # Layer-wise consensus diagnostics (Multi-Task NLP)
│   └── fedspec_l2_dolly.json     # Layer-wise consensus diagnostics (Dolly-15k)
├── figures/                      # Pre-generated vector PDF figures
├── paper/                        # ACL LaTeX manuscript (main.tex, custom.bib, acl.sty, figures/)
└── requirements.txt
```

---

## Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```
> **Note**: When running multiple parallel processes on high-core-count Linux containers (e.g., AutoDL), always set `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` to prevent CPU thread contention.

### 2. Prepare Heterogeneous NLP Benchmarks
```bash
python src/prepare_data.py
python src/prepare_cross_domain.py
```

### 3. Run FedSpec-LoRA & Baselines
Supported `--method` values:
- **Proposed**: `fedspec_l2` (official zero-magic-number **FedSpec-LoRA**)
- **Baselines**: `local`, `fedit`, `ffa_lora`, `fedsa_lora`, `flora`, `fedex_lora`, `fedit_pad`
- **Ablations**: `fedspec_nospec` (QR-SVD only), `fedspec_noorth` ($w_{\text{orth}}=0$), `fedspec_var` ($c_j$ only)

**Standard Run (e.g., Qwen2.5-1.5B or Llama-3.2-3B)**:
```bash
OMP_NUM_THREADS=2 python src/run_fedlora.py \
  --data data/multitask_cls.json \
  --method fedspec_l2 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --rounds 6 --local_steps 20 --batch_size 8 --lr 2e-4 \
  --rank 8 --alpha 16 --seed 42 \
  --out results/fedspec_cls_s42.json
```

**Heterogeneous LoRA Ranks ($r_k \in \{4, 8, 16\}$)**:
```bash
OMP_NUM_THREADS=2 python src/run_fedlora.py \
  --data data/multitask_cls.json \
  --method fedspec_l2 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --hetero_ranks "4,4,8,8,8,8,16,16" \
  --rounds 6 --local_steps 20 --batch_size 8 --lr 2e-4 --seed 42 \
  --out results/fedspec_hetero.json
```

**7B Scaling (Qwen2.5-7B-Instruct with Gradient Checkpointing)**:
```bash
OMP_NUM_THREADS=2 python src/run_fedlora.py \
  --data data/cross_domain_4silo.json \
  --method fedspec_l2 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --rounds 5 --local_steps 15 --batch_size 2 --lr 1.5e-4 \
  --rank 8 --alpha 16 --grad_ckpt --seed 42 \
  --out results/fedspec_7b_cross.json
```

---

## Main Results Summary

| Backbone / Benchmark | Metric | FedIT | FLoRA (NeurIPS'24) | FedSA-LoRA (ICLR'25) | FedEx-LoRA (ACL'25) | **FedSpec-LoRA (Ours)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B** Multi-Task (3 seeds) | Global / Avg | 85.83 / 86.93 | 84.17 / 85.52 | 83.54 / 85.10 | 86.67 / 87.76 | **87.50 / 88.07** |
| **Qwen2.5-1.5B** Dolly-15k (3 seeds) | Global / Avg | 28.67 / 29.16 | 29.01 / 29.14 | 28.26 / 28.40 | 29.09 / 29.37 | **29.53 / 29.57** |
| **Qwen2.5-1.5B** Hetero Rank (4/8/16) | Pers / Worst | 87.50* / 80.00* | 87.19 / 75.00 | --- | --- | **88.44 / 82.50** |
| **Llama-3.2-3B** Multi-Task | Pers / Global | 87.81 / 86.25 | 88.12 / 85.62 | 87.81 / 85.62 | 88.44 / 86.25 | **90.00 / 88.75** |
| **Qwen2.5-7B** Cross-Domain 4-Silo | Global / Avg | 75.00 / 75.13 | 74.00 / 73.25 | 74.50 / 75.63 | 75.00 / 75.38 | **76.50 / 75.88** |
| **Qwen2.5-7B** Server Cost (196 layers) | Time / Extra RAM | 0.86s / 0 MB | 19.25s / 24.3 GB | 0.50s / 0 MB | 20.20s / 24.3 GB | **3.38s / 0 MB** |

*\*Zero-Padding FedIT baseline for heterogeneous ranks.*
