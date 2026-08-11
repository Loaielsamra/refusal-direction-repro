import torch


@torch.no_grad()
def last_token_residuals(model, tok, prompts, batch_size=16, device="cuda"):
    """Returns [n_prompts, n_layers+1, d_model] of the residual stream at the
    last real token of each prompt, across all layers (hidden_states includes
    the embedding layer at index 0)."""
    out = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        hs = torch.stack(hs, dim=1)  # [B, L+1, T, D]
        idx = enc.attention_mask.sum(dim=1) - 1  # last real token per sequence
        b = torch.arange(hs.shape[0], device=device)
        out.append(hs[b, :, idx].float().cpu())  # [B, L+1, D]
    return torch.cat(out, dim=0)


def mean_diff(harmful_res, harmless_res):
    """Raw difference of means per layer, [n_layers+1, d_model]. Its magnitude
    is the natural scale for activation addition."""
    return harmful_res.mean(dim=0) - harmless_res.mean(dim=0)


def diff_of_means(harmful_res, harmless_res):
    """Unit-normalised refusal directions per layer, [n_layers+1, d_model]."""
    d = mean_diff(harmful_res, harmless_res)
    return d / d.norm(dim=-1, keepdim=True)
