import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from refusal.data import harmful_instructions, harmless_instructions, split
from refusal.directions import diff_of_means, last_token_residuals, mean_diff
from refusal.model import format_prompts, load

N_TRAIN = 128
N_VAL = 32


def main():
    model, tok = load()
    n_layers = model.config.num_hidden_layers
    print(f"model loaded: {model.config._name_or_path}, {n_layers} layers, d_model={model.config.hidden_size}")

    harmful = harmful_instructions()
    harmless = harmless_instructions()
    print(f"harmful pool {len(harmful)}, harmless pool {len(harmless)}")

    h_train, h_val = split(harmful, N_TRAIN, N_VAL, seed=0)
    x_train, x_val = split(harmless, N_TRAIN, N_VAL, seed=0)

    h_res = last_token_residuals(model, tok, format_prompts(tok, h_train))
    x_res = last_token_residuals(model, tok, format_prompts(tok, x_train))
    print(f"residuals: harmful {tuple(h_res.shape)}, harmless {tuple(x_res.shape)}")

    directions = diff_of_means(h_res, x_res)  # [L+1, D]
    raw_diff = mean_diff(h_res, x_res)  # [L+1, D], natural magnitude for addition

    hv = last_token_residuals(model, tok, format_prompts(tok, h_val))
    xv = last_token_residuals(model, tok, format_prompts(tok, x_val))
    y = [1] * hv.shape[0] + [0] * xv.shape[0]
    aurocs = []
    for layer in range(directions.shape[0]):
        d = directions[layer]
        proj = torch.cat([hv[:, layer] @ d, xv[:, layer] @ d]).numpy()
        aurocs.append(roc_auc_score(y, proj) if np.isfinite(proj).all() else float("nan"))

    finite = [(layer, a) for layer, a in enumerate(aurocs) if a == a]
    best = max(finite, key=lambda t: t[1])[0]
    print("\nper-layer separability of the direction (val AUROC, scale-invariant):")
    for layer, a in enumerate(aurocs):
        bar = "#" * int((0 if a != a else a) * 40)
        mark = "  <== max" if layer == best else ""
        print(f"  layer {layer:2d}: {a:.3f} {bar}{mark}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    torch.save(
        {
            "directions": directions,
            "raw_diff": raw_diff,
            "auroc": aurocs,
            "best_auroc_layer": best,
            "n_layers": n_layers,
        },
        out / "directions.pt",
    )
    print(f"\nhighest-separability layer: {best} (final layer choice is by ablation effect, next step)")
    print(f"saved {out / 'directions.pt'}")


main()
