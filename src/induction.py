"""T5: induction score pipeline.

Protocol: random token sequences repeated verbatim twice; for each attention head,
mean attention weight from second-pass positions q in [L, 2L-2] to the position
right after the token's first-pass occurrence (k = q - L + 1), minus the uniform
baseline 1/L2.
"""

import torch


def make_repeat_sequences(model, n_seqs: int = 64, half_len: int = 50,
                          seed: int = 42) -> torch.Tensor:
    """(n_seqs, 2*half_len): random token sequences repeated verbatim."""
    g = torch.Generator().manual_seed(seed)
    toks = torch.randint(1000, model.cfg.d_vocab - 100, (n_seqs, half_len), generator=g)
    # avoid vocab head/tail (special tokens and low-frequency fragments)
    return torch.cat([toks, toks], dim=1).to(model.cfg.device)


def _score_from_pattern(pattern: torch.Tensor) -> torch.Tensor:
    """pattern: (B, H, q, k) attention probabilities for a 2L-length repeat sequence.
    Returns per-head induction scores (H,). Factored out so UT1 can test the
    diagonal-extraction logic on a synthetic pattern."""
    L2 = pattern.shape[-1]
    L = L2 // 2
    diag = pattern.diagonal(offset=1 - L, dim1=-2, dim2=-1)  # (B, H, L+1), covers q in [L-1, 2L-1]
    diag = diag[:, :, 1:-1]                                   # align to q in [L, 2L-2]
    return diag.mean(dim=(0, 2)) - 1.0 / L2                   # minus uniform baseline


@torch.no_grad()
def induction_scores(model, seqs: torch.Tensor) -> torch.Tensor:
    """Returns (n_layers, n_heads) CPU tensor."""
    _, cache = model.run_with_cache(seqs)
    per_layer = []
    for l in range(model.cfg.n_layers):
        pattern = cache[f"blocks.{l}.attn.hook_pattern"]      # (B, H, q, k)
        per_layer.append(_score_from_pattern(pattern).cpu())
    return torch.stack(per_layer)
