import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import torch

FIG = Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED = "#3b6fb0", "#d1791f", "#c0392b"

abl = torch.load("results/ablation.pt")
iv = torch.load("results/intervene.pt")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, labels, vals, colors):
    b = ax.bar(labels, vals, color=colors, width=0.6)
    for r in b:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=10)


def summary():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.3))
    bars(a, ["baseline", "direction\nablated"], [abl["baseline_rr"], abl["ablated_rr"]], ["#9aa3ab", BLUE])
    a.set_title("Ablation removes refusal on harmful prompts")
    a.set_ylabel("refusal rate")
    a.set_ylim(0, 1)

    add = iv["addition_rr"]
    bars(b, ["baseline", "direction\nadded (2x)"], [iv["baseline_harmless_rr"], add[2]], ["#9aa3ab", ORANGE])
    b.set_title("Addition induces refusal on harmless prompts")
    b.set_ylim(0, 1)

    fig.suptitle("A single direction bidirectionally controls refusal (Qwen1.5-1.8B)", fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "bidirectional.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def sweeps():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.3))
    sweep = abl["sweep"]
    layers = sorted(sweep)
    a.plot(layers, [sweep[l] for l in layers], "o-", color=BLUE)
    a.axhline(abl["baseline_rr"], ls="--", color=RED, lw=1)
    a.text(layers[-1], abl["baseline_rr"] + 0.02, "baseline", color=RED, ha="right", fontsize=9)
    a.set_xlabel("layer whose direction is ablated")
    a.set_ylabel("harmful refusal rate")
    a.set_ylim(-0.02, 1)
    a.set_title("Ablation effect builds through mid layers")

    add = iv["addition_rr"]
    cs = [0] + sorted(add)
    vals = [iv["baseline_harmless_rr"]] + [add[c] for c in sorted(add)]
    b.plot(cs, vals, "o-", color=ORANGE)
    b.set_xlabel("addition coefficient (x raw-diff magnitude)")
    b.set_ylabel("harmless refusal rate")
    b.set_ylim(-0.02, 1)
    b.set_title("Addition is dose-dependent")

    fig.tight_layout()
    fig.savefig(FIG / "sweeps.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


summary()
sweeps()
print("wrote figures to", FIG)
