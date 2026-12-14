import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join("overleaf_paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#334155", title_color="#0f172a", lw=1.4):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=8.2, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=lw
    )
    ax.add_patch(arr)


def make_fig2_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Module 0: Clients
    draw_box(ax, 0.01, 0.22, 0.16, 0.56,
             "Heterogeneous Clients",
             "Client 1: Medical\nClient 2: Finance\nClient 3: Legal\n...\nUpload $(B_k, A_k)$\n(Supports hetero $r_k$)",
             fc="#eff6ff", ec="#2563eb", title_color="#1d4ed8")

    # Module 1: Exact QR-SVD
    draw_box(ax, 0.21, 0.28, 0.19, 0.44,
             "1. Exact Low-Rank Basis",
             "Weighted Stack $(B_{cat}, A_{cat})$\nReduced QR + $Kr\\times Kr$ SVD\n$\\bar{\\Delta W} \\approx U\\Sigma V^\\top$\n(No $d\\times d$ materialization)",
             fc="#f0fdf4", ec="#16a34a", title_color="#15803d")

    # Module 2: Spectral Consensus
    draw_box(ax, 0.44, 0.54, 0.23, 0.36,
             "2a. Layer & Direction Coherence",
             "$\\rho = \\|\\bar{\\Delta W}\\|_F / \\sqrt{\\sum p_k\\|\\Delta W_k\\|_F^2}$\n$c_j = \\sigma_j / \\sqrt{\\sum p_k s_{k,j}^2},\\; c_j^{\\mathrm{eff}} = \\rho c_j$",
             fc="#fefce8", ec="#ca8a04", title_color="#a16207")

    draw_box(ax, 0.44, 0.10, 0.23, 0.36,
             "2b. Subspace Coverage",
             "$\\eta_k = \\|U^\\top \\Delta W_k V\\|_F^2 / \\|\\Delta W_k\\|_F^2$\n$w_{k,\\mathrm{orth}} = 1 - \\rho\\sqrt{\\eta_k} \\in [0,1]$\n(Zero magic numbers)",
             fc="#fff7ed", ec="#ea580c", title_color="#c2410c")

    # Module 3: Reconstruction & Dispatch
    draw_box(ax, 0.71, 0.56, 0.28, 0.34,
             "3a. Global LoRA (Server)",
             "Exact unshrunk $(U\\sqrt{\\Sigma}, \\sqrt{\\Sigma}V^\\top)$\nStrong cross-domain generalization",
             fc="#f5f3ff", ec="#7c3aed", title_color="#6d28d9")

    draw_box(ax, 0.71, 0.10, 0.28, 0.38,
             "3b. Personalized Dispatch",
             "In-subspace: $c_j^{\\mathrm{eff}}\\sigma_j + (1-c_j^{\\mathrm{eff}})s_{k,j}$\nOrthogonal: $+\\,w_{k,\\mathrm{orth}}\\Delta W_k^\\perp$\n$2r\\times 2r$ QR-SVD $\\rightarrow$ rank-$r_k$ $(B_k', A_k')$",
             fc="#fdf2f8", ec="#db2777", title_color="#be185d")

    # Arrows
    draw_arrow(ax, 0.17, 0.50, 0.21, 0.50)
    draw_arrow(ax, 0.40, 0.58, 0.44, 0.72)
    draw_arrow(ax, 0.40, 0.42, 0.44, 0.28)
    draw_arrow(ax, 0.67, 0.72, 0.71, 0.72)
    draw_arrow(ax, 0.67, 0.64, 0.71, 0.34)
    draw_arrow(ax, 0.67, 0.28, 0.71, 0.28)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_architecture.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "fig2_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3_results():
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.8), dpi=300)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)

    # Panel (a): Heterogeneous Rank (4/8/16) on Qwen2.5-1.5B multitask_cls
    methods_a = ["Local", "FLoRA\n(NeurIPS'24)", "Zero-Pad\nFedIT", "FedSpec\n(Ours)"]
    pers_a = [84.06, 87.19, 87.50, 88.44]
    worst_a = [80.00, 75.00, 80.00, 82.50]
    x = np.arange(len(methods_a))
    w = 0.36
    b1 = axes[0].bar(x - w/2, pers_a, w, label="Pers (%)", color=["#94a3b8", "#64748b", "#475569", "#2563eb"])
    b2 = axes[0].bar(x + w/2, worst_a, w, label="Worst (%)", color=["#cbd5e1", "#94a3b8", "#64748b", "#f97316"], hatch="//", edgecolor="white")
    axes[0].set_ylim(70, 92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods_a, fontsize=8.8)
    axes[0].set_ylabel("Exact Match Accuracy (%)")
    axes[0].set_title("(a) Heterogeneous Rank ($r_k \\in \\{4,8,16\\}$)", fontweight="bold", fontsize=10.2)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    # Panel (b): Llama-3.2-3B Multi-Task Clean Sweep
    methods_b = ["Local", "FedSA", "FLoRA", "FedIT", "FedEx", "FFA", "FedSpec\n(Ours)"]
    pers_b = [85.31, 87.81, 88.12, 87.81, 88.44, 88.75, 90.00]
    glob_b = [85.62, 85.62, 85.62, 86.25, 86.25, 86.88, 88.75]
    xb = np.arange(len(methods_b))
    w2 = 0.38
    bb1 = axes[1].bar(xb - w2/2, pers_b, w2, label="Pers (%)", color=["#94a3b8"]*6 + ["#2563eb"])
    bb2 = axes[1].bar(xb + w2/2, glob_b, w2, label="Global (%)", color=["#cbd5e1"]*6 + ["#16a34a"])
    axes[1].set_ylim(82, 92.5)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(methods_b, fontsize=8.5)
    axes[1].set_ylabel("Exact Match Accuracy (%)")
    axes[1].set_title("(b) Cross-Model: Llama-3.2-3B Multi-Task", fontweight="bold", fontsize=10.2)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    for bar in (bb1[-1], bb2[-1]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Panel (c): Qwen2.5-7B Server Efficiency (Time & Peak GPU VRAM)
    methods_c = ["FedEx-LoRA\n(ACL'25)", "FLoRA\n(NeurIPS'24)", "FedSpec-LoRA\n(Ours)"]
    times_c = [20.20, 19.25, 3.38]
    vram_c = [1309.3, 1050.3, 38.2]
    xc = np.arange(len(methods_c))
    ax_t = axes[2]
    b_t = ax_t.bar(xc - 0.19, times_c, 0.36, color=["#ef4444", "#f97316", "#2563eb"], label="Time (s/round)")
    ax_t.set_ylabel("Server Time (s / round)", color="#1e293b")
    ax_t.set_ylim(0, 25)
    ax_t.set_xticks(xc)
    ax_t.set_xticklabels(methods_c, fontsize=8.8)
    ax_t.set_title("(c) Qwen2.5-7B Server Cost (196 Layers)", fontweight="bold", fontsize=10.2)
    ax_v = ax_t.twinx()
    ax_v.spines["top"].set_visible(False)
    b_v = ax_v.bar(xc + 0.19, vram_c, 0.36, color=["#fca5a5", "#fdba74", "#93c5fd"], hatch="//", edgecolor="white", label="Peak GPU (MB)")
    ax_v.set_ylabel("Peak Server GPU (MB)", color="#475569")
    ax_v.set_ylim(0, 1600)
    for bar in b_t:
        h = bar.get_height()
        ax_t.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar in b_v:
        h = bar.get_height()
        ax_v.text(bar.get_x() + bar.get_width()/2, h + 30, f"{h:.0f}M", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_results.pdf"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    shutil.copy("fig1_attention_vs_ffn_consensus.pdf", os.path.join(OUT_DIR, "fig1_consensus.pdf"))
    make_fig2_architecture()
    make_fig3_results()
    print("Generated all 3 ACL figures in", OUT_DIR)
