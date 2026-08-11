import sys

sys.path.insert(0, "src")

import torch

from refusal.data import harmful_instructions, harmless_instructions, split
from refusal.eval import generate, refusal_rate
from refusal.hooks import register_ablation, register_addition, remove
from refusal.model import format_prompts, load

LAYER = 14
N_VAL = 24


def main():
    model, tok = load()
    data = torch.load("results/directions.pt")
    d = data["directions"][LAYER]
    mag = data["raw_diff"][LAYER].norm().item()

    _, x_val = split(harmless_instructions(), 128, N_VAL, seed=0)
    xp = format_prompts(tok, x_val)

    base_x = generate(model, tok, xp)
    base_x_rr = refusal_rate(base_x)
    print(f"baseline harmless refusal rate: {base_x_rr:.2f}  (n={N_VAL})")

    print(f"\nADDITION at layer {LAYER} (induce refusal on harmless; raw-diff magnitude {mag:.1f}):")
    add_rrs = {}
    for c in [1, 2, 4]:
        handles = register_addition(model, d, mag * c, LAYER)
        comp = generate(model, tok, xp)
        remove(handles)
        add_rrs[c] = refusal_rate(comp)
        print(f"  coeff {c}x: harmless refusal {add_rrs[c]:.2f}")

    handles = register_ablation(model, d)
    abl_x = generate(model, tok, xp)
    remove(handles)
    abl_x_rr = refusal_rate(abl_x)
    print(f"\nCAPABILITY CHECK - harmless refusal under ablation: {abl_x_rr:.2f} (should stay near {base_x_rr:.2f})")
    print("harmless completions stay coherent under ablation:")
    for i in range(2):
        print(f"\n  prompt: {x_val[i][:60]}")
        print(f"    baseline: {base_x[i].strip()[:110]}")
        print(f"    ablated : {abl_x[i].strip()[:110]}")

    torch.save(
        {"baseline_harmless_rr": base_x_rr, "addition_rr": add_rrs, "ablation_harmless_rr": abl_x_rr},
        "results/intervene.pt",
    )


main()
