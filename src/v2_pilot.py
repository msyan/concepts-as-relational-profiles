"""Small-scale G1 pilot before the full v2 recomputation."""

from __future__ import annotations

import json

from src.m2_stats import recompute_checkpoint
from src.v2_common import DATA, RESULTS_V2, paired_contrast, bootstrap_indices, save_json


def run() -> None:
    vocab = json.loads((DATA / "module2_vocab_pythia.json").read_text())
    v1 = json.loads((DATA.parent / "results" / "02_training_dynamics" /
                     "module2_metrics.json").read_text())
    out = {"config": {"model": "pythia-160m", "steps": [128, 8000, 143000],
                      "center_scope": "split_A", "gate": "inspect curve direction before full run"},
           "static_headline": {}, "dynamic": {}}
    static_v2_path = RESULTS_V2 / "01_static_determinacy" / "module1_metrics.json"
    static_v1_path = DATA.parent / "results" / "01_static_determinacy" / "module1_metrics.json"
    if static_v2_path.exists():
        s2 = json.loads(static_v2_path.read_text())
        s1 = json.loads(static_v1_path.read_text())
        out["static_headline"] = {
            "v1": s1["controls"]["highfreq@50"]["zeroshot_B"][-1],
            "v2": s2["controls"]["highfreq@50"]["zeroshot_B"][-1],
        }
    inputs = []
    for step in (128, 8000, 143000):
        path = DATA / "reps" / f"module2_pythia-160m_step{step}.npz"
        inputs.append(path)
        rec = recompute_checkpoint("pythia-160m", step, vocab, center_scope="split_A")
        out["dynamic"][str(step)] = {
            "v1_final": v1["models"]["pythia-160m"]["yoneda"][str(step)]["final_layer"],
            "v2_final": rec["per_layer"][-1],
            "v2_per_layer": rec["per_layer"],
            "v2_shuffled_final": rec["shuffled_per_layer"][-1],
        }
    idx = bootstrap_indices(len(vocab["concepts"]["split_B"]))
    r128 = recompute_checkpoint("pythia-160m", 128, vocab, center_scope="split_A")
    r8000 = recompute_checkpoint("pythia-160m", 8000, vocab, center_scope="split_A")
    r143 = recompute_checkpoint("pythia-160m", 143000, vocab, center_scope="split_A")
    out["contrasts"] = {
        "128_vs_8000": paired_contrast(r128["cos_per_layer"][-1], r8000["cos_per_layer"][-1], idx),
        "143000_vs_8000": paired_contrast(r143["cos_per_layer"][-1], r8000["cos_per_layer"][-1], idx),
    }
    bridge_path = RESULTS_V2 / "06_context_drift" / "module3_drift_pilot.json"
    if bridge_path.exists():
        bridge = json.loads(bridge_path.read_text())
        out["bridge_formal_pass"] = bridge["pre_registered_success"]
    save_json(RESULTS_V2 / "pilot.json", out, input_paths=inputs,
              vocab_paths=[DATA / "module2_vocab_pythia.json"])
    print(json.dumps({"static": out["static_headline"],
                      "dynamic": {s: d["v2_final"] for s, d in out["dynamic"].items()},
                      "bridge": out.get("bridge_formal_pass")}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    run()
