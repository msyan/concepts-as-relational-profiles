"""T4: representation collapse metric — mean pairwise cosine similarity of
resid_post over a fixed text set, per layer. The text set is frozen in
data/collapse_texts.json and reused across checkpoints so curves are comparable.

Run `python -m src.collapse` once (after T2) to freeze the 100-sentence set.
"""

import json
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parent.parent / "data"


@torch.no_grad()
def mean_pairwise_cosine(model, texts: list[str], max_positions: int = 4096) -> torch.Tensor:
    """For each layer, collect resid_post at all positions (subsampled to
    max_positions), return mean off-diagonal pairwise cosine, shape (n_layers,)."""
    n_layers = model.cfg.n_layers
    all_resid = [[] for _ in range(n_layers)]
    for text in texts:
        tokens = model.to_tokens(text)
        _, cache = model.run_with_cache(tokens)
        for l in range(n_layers):
            all_resid[l].append(cache[f"blocks.{l}.hook_resid_post"][0].cpu())  # (seq, d)
    out = []
    for l in range(n_layers):
        H = torch.cat(all_resid[l], dim=0)
        if H.shape[0] > max_positions:
            idx = torch.randperm(H.shape[0], generator=torch.Generator().manual_seed(42))[:max_positions]
            H = H[idx]
        Hn = H / H.norm(dim=-1, keepdim=True)
        C = Hn @ Hn.T
        n = C.shape[0]
        out.append(((C.sum() - n) / (n * (n - 1))).item())   # exclude diagonal
    return torch.tensor(out)


def build_collapse_texts(n: int = 100, seed: int = 42) -> list[str]:
    """Sample n sentences from the template x word expansions (444 with the
    current 37-word pilot vocab); freeze to JSON."""
    from src.vocab import load_templates, load_vocab
    vocab = load_vocab()
    templates = load_templates()
    words = [w for ws in vocab["categories"].values() for w in ws]
    sentences = [t["text"].replace("X", w) for t in templates for w in words]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(sentences), generator=g)[:n].tolist()
    subset = [sentences[i] for i in sorted(idx)]
    (DATA / "collapse_texts.json").write_text(json.dumps(
        {"metadata": {"seed": seed, "n": n, "pool": len(sentences)}, "texts": subset},
        indent=2, ensure_ascii=False))
    return subset


def load_collapse_texts() -> list[str]:
    return json.loads((DATA / "collapse_texts.json").read_text())["texts"]


if __name__ == "__main__":
    texts = build_collapse_texts()
    print(f"froze {len(texts)} collapse texts, e.g. {texts[:3]}")
