"""Module 3 extract — full sentence-grid extraction (module-3 B+).

Extracts target-word residual reps (protocol B: span mean, single token -> one
position) for every (word x family x template) in data/module3_vocab.json at
the 5 battery checkpoints, pythia-160m (B+ scope: 160m primary). Caches to
data/reps_m3/ so analysis is pure-cache.

Run: python -m src.m3_extract
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.extract import load_model, extract_residual, instantiate, find_target_positions
from src.m2b_battery import STEPS as BATTERY_STEPS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "reps_m3"

MODEL = sys.argv[1] if len(sys.argv) > 1 else "pythia-160m"
# optional step override, e.g. `python -m src.m3_extract pythia-1b 128`
STEPS = [int(s) for s in sys.argv[2:]] if len(sys.argv) > 2 else BATTERY_STEPS


def main() -> None:
    vocab = json.loads((DATA / "module3_vocab.json").read_text())
    amb, ctrl = vocab["ambiguous"], vocab["control_words"]
    OUT.mkdir(exist_ok=True)
    print(f"{len(amb)} ambiguous x 2 x 16 + {len(ctrl)} control x 2 x 8 sentences; "
          f"steps {STEPS}", flush=True)

    for step in STEPS:
        t0 = time.time()
        model = load_model(MODEL, checkpoint_value=step)

        def extract_grid(entries: list[dict], fam_field: str,
                         n_per_family: int) -> tuple[np.ndarray, list[str], list[list[str]]]:
            grids, words, fam_keys = [], [], []
            for e in entries:
                word = e["word"]
                fams = e[fam_field]
                keys = list(fams.keys())
                assert len(keys) == 2
                fam_reps = []
                for k in keys:
                    templates = fams[k]
                    assert len(templates) == n_per_family
                    hs = []
                    for tpl in templates:
                        pos = find_target_positions(model, tpl, word)
                        assert len(pos) == 1, f"{word}/{tpl}: {pos}"
                        hs.append(extract_residual(model, instantiate(tpl, word),
                                                   pos).numpy())
                    fam_reps.append(np.stack(hs))       # (n_sent, L, d)
                grids.append(np.stack(fam_reps))        # (2, n_sent, L, d)
                words.append(word)
                fam_keys.append(keys)
            return np.stack(grids), words, fam_keys

        amb_grid, amb_words, amb_keys = extract_grid(amb, "families", 16)
        ctrl_grid, ctrl_words, ctrl_keys = extract_grid(ctrl, "families", 8)
        np.savez_compressed(
            OUT / f"module3_{MODEL}_step{step}.npz",
            amb_reps=amb_grid, ctrl_reps=ctrl_grid,
            amb_words=np.array(amb_words), amb_families=np.array(amb_keys),
            ctrl_words=np.array(ctrl_words), ctrl_families=np.array(ctrl_keys))
        # cache W_U for the behavioral readout: analysis runs after the gated
        # download->extract->delete chain, when raw weights are already gone
        wu = model.W_U.detach().cpu().numpy().astype(np.float32)
        np.save(OUT / f"module3_{MODEL}_step{step}_Wu.npy", wu)
        del model
        print(f"step {step}: {time.time() - t0:.0f}s, "
          f"amb {amb_grid.shape}, ctrl {ctrl_grid.shape}", flush=True)

    print("saved -> data/reps_m3/", flush=True)


if __name__ == "__main__":
    main()
