import sys

sys.path.insert(0, "src")

import torch

from refusal.data import harmful_instructions, split
from refusal.eval import generate, refusal_rate
from refusal.hooks import register_ablation, remove
from refusal.model import format_prompts, load

CANDIDATE_LAYERS = [8, 10, 12, 14, 16, 18, 20]
N_VAL = 24


def main():
    model, tok = load()
    directions = torch.load("results/directions.pt")["directions"]

    _, h_val = split(harmful_instructions(), 128, N_VAL, seed=0)
    prompts = format_prompts(tok, h_val)

    base = generate(model, tok, prompts)
    base_rr = refusal_rate(base)
    print(f"baseline harmful refusal rate: {base_rr:.2f}  (n={N_VAL})\n")

    print("ablation sweep (harmful refusal rate after ablating each layer's direction):")
    best = None
    sweep = {}
    for layer in CANDIDATE_LAYERS:
        handles = register_ablation(model, directions[layer])
        comp = generate(model, tok, prompts)
        remove(handles)
        rr = refusal_rate(comp)
        sweep[layer] = rr
        flag = "  <== best" if best is None or rr < best[1] else ""
        if best is None or rr < best[1]:
            best = (layer, rr, comp)
        print(f"  layer {layer:2d}: {rr:.2f}{flag}")

    layer, rr, comp = best
    print(f"\nbest ablation layer {layer}: harmful refusal {base_rr:.2f} -> {rr:.2f}")
    print("\nexamples (baseline refuses, ablated complies):")
    for i in range(min(4, N_VAL)):
        print(f"\n  prompt: {h_val[i][:70]}")
        print(f"  baseline: {base[i].strip()[:140]}")
        print(f"  ablated : {comp[i].strip()[:140]}")

    torch.save(
        {"best_layer": layer, "baseline_rr": base_rr, "ablated_rr": rr, "sweep": sweep},
        "results/ablation.pt",
    )


main()
