import json
import re
import numpy as np
import matplotlib.pyplot as plt


def parse_layers(layer_dict):
    attn_by_l = {}
    ffn_by_l = {}
    for k, v in layer_dict.items():
        m = re.search(r"layers\.(\d+)\.", k)
        if not m:
            continue
        l = int(m.group(1))
        if any(t in k for t in ("q_proj", "k_proj", "v_proj", "o_proj")):
            attn_by_l.setdefault(l, []).append(v)
        elif any(t in k for t in ("gate_proj", "up_proj", "down_proj")):
            ffn_by_l.setdefault(l, []).append(v)
    layers = sorted(set(attn_by_l.keys()) & set(ffn_by_l.keys()))
    attn = [float(np.mean(attn_by_l[l])) for l in layers]
    ffn = [float(np.mean(ffn_by_l[l])) for l in layers]
    return layers, attn, ffn


def main():
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    configs = [
        ("fedspec_l2_dolly.json", "(a) Dolly-15k (8-Task Non-IID Instruction Tuning)"),
        ("fedspec_l2_cls.json", "(b) Multi-Task NLP (4-Task Non-IID QA & Classification)"),
    ]

    for ax, (fname, title) in zip(axes, configs):
        with open(fname, "r", encoding="utf-8") as f:
            r = json.load(f)
        layers, attn, ffn = parse_layers(r["layer_consensus"])
        ax.plot(layers, attn, marker="o", markersize=4, linewidth=2.0, color="#1f77b4",
                label=f"Self-Attention (mean={np.mean(attn):.3f})")
        ax.plot(layers, ffn, marker="s", markersize=4, linewidth=2.0, color="#d62728",
                label=f"FFN / MLP (mean={np.mean(ffn):.3f})")
        ax.fill_between(layers, ffn, attn, where=(np.array(attn) >= np.array(ffn)),
                        color="#1f77b4", alpha=0.10, interpolate=True)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Transformer Layer Index")
        ax.set_ylabel("Spectral Consensus Score ($\\bar{c}$)")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")

    plt.tight_layout()
    plt.savefig("fig1_attention_vs_ffn_consensus.png", dpi=300, bbox_inches="tight")
    plt.savefig("fig1_attention_vs_ffn_consensus.pdf", bbox_inches="tight")
    print("Saved fig1_attention_vs_ffn_consensus.png and .pdf")


if __name__ == "__main__":
    main()
