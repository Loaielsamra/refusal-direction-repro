import torch


def _unit(model, d):
    p = next(model.parameters())
    return (d / d.norm()).to(device=p.device, dtype=p.dtype)


def _project_out(h, d):
    return h - (h @ d).unsqueeze(-1) * d


def _ablate_hook(d):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            return (_project_out(out[0], d),) + out[1:]
        return _project_out(out, d)

    return hook


def _add_hook(v):
    def hook(module, inp, out):
        if isinstance(out, tuple):
            return (out[0] + v,) + out[1:]
        return out + v

    return hook


def register_ablation(model, d):
    """Remove the direction from the residual stream at the embedding and every
    layer, so the model can never represent it. This is the jailbreak."""
    d = _unit(model, d)
    handles = [model.model.embed_tokens.register_forward_hook(_ablate_hook(d))]
    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(_ablate_hook(d)))
    return handles


def register_addition(model, d, coeff, layer_idx):
    """Add the direction into the residual stream at one layer, to induce
    refusal on harmless prompts."""
    v = coeff * _unit(model, d)
    return [model.model.layers[layer_idx].register_forward_hook(_add_hook(v))]


def remove(handles):
    for h in handles:
        h.remove()
