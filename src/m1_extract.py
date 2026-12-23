"""Module 1 extraction: protocol-B representations for the full module-1 word
union (concepts + all probe sets), for GPT-2 small trained and a randomly
initialized same-architecture model (lower-bound control, notes §4 module 1).

Run: python -m src.m1_extract
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.extract import load_model, extract_residual, find_target_positions, instantiate

ROOT = Path(__file__).resolve().parent.parent
REPS = ROOT / "data" / "reps"


@torch.no_grad()
def extract_union(model, words: list[str], templates: list[str]) -> np.ndarray:
    out = []
    for i, w in enumerate(words):
        per_tpl = []
        for tpl in templates:
            pos = find_target_positions(model, tpl, w)
            per_tpl.append(extract_residual(model, instantiate(tpl, w), pos).numpy())
        out.append(np.stack(per_tpl).mean(axis=0))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(words)}", flush=True)
    return np.stack(out)


def main():
    from src.vocab import load_templates
    torch.manual_seed(42)
    vocab = json.loads((ROOT / "data" / "module1_vocab.json").read_text())
    templates = [t["text"] for t in load_templates()]
    words = sorted(set(vocab["concepts"]["all"])
                   | set(vocab["probes"]["highfreq"]) | set(vocab["probes"]["random"])
                   | set(vocab["probes"]["nsm"]) | set(vocab["probes"]["greedy_pool"]))
    print(f"word union: {len(words)}")
    REPS.mkdir(parents=True, exist_ok=True)

    model = load_model("gpt2-small")
    print("extracting trained gpt2-small...", flush=True)
    reps = extract_union(model, words, templates)
    np.savez(REPS / "module1_gpt2small.npz", reps=reps, words=np.array(words))

    print("re-initializing weights (random control)...", flush=True)
    model.init_weights()
    reps_rand = extract_union(model, words, templates)
    np.savez(REPS / "module1_gpt2small_random.npz", reps=reps_rand, words=np.array(words))
    print("done.")


if __name__ == "__main__":
    main()
