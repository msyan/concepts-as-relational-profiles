"""Joint readout of frozen contextual-drift norms across three model scales.

No representations, metrics, or controls are recomputed. This script only joins
existing fields from the three frozen module-3 JSON artifacts.

Run: env/bin/python -m src.m3_drift_norms
Outputs: results/06_context_drift/module3_drift_norms.{json,md}
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "06_context_drift"
SOURCES = {
    "pythia-160m": "module3_drift.json",
    "pythia-410m": "module3_drift_410m.json",
    "pythia-1b": "module3_drift_1b.json",
}
FIELDS = (
    "drift_norm_obs_median",
    "drift_norm_pred_median",
    "magnitude_ratio_final_median",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    hashes_before = {name: sha256(RESULTS / name) for name in SOURCES.values()}
    data = {model: json.loads((RESULTS / name).read_text())
            for model, name in SOURCES.items()}
    common_steps = sorted(set.intersection(*(
        set(map(int, artifact["steps"])) for artifact in data.values()
    )))
    models = {}
    for model, artifact in data.items():
        steps = {}
        for step in sorted(map(int, artifact["steps"])):
            row = artifact["steps"][str(step)]
            steps[str(step)] = {key: float(row[key]) for key in FIELDS}
        ratios = [row["magnitude_ratio_final_median"] for row in steps.values()]
        models[model] = {
            "source": SOURCES[model],
            "steps": steps,
            "magnitude_ratio_range_all_available_steps": [min(ratios), max(ratios)],
        }

    ordering = {}
    for step in common_steps:
        values = [models[model]["steps"][str(step)]["drift_norm_obs_median"]
                  for model in SOURCES]
        ordering[str(step)] = {
            "models_ascending_size": list(SOURCES),
            "obs_norm_medians": values,
            "strictly_increasing_with_scale": bool(values[0] < values[1] < values[2]),
            "pythia_1b_is_largest": bool(values[2] > max(values[:2])),
        }
    all_monotone = all(row["strictly_increasing_with_scale"]
                       for row in ordering.values())
    one_b_largest = all(row["pythia_1b_is_largest"] for row in ordering.values())
    hashes_after = {name: sha256(RESULTS / name) for name in SOURCES.values()}
    out = {
        "config": {
            "created": str(date.today()),
            "analysis_status": "descriptive joint readout of frozen artifacts",
            "common_steps": common_steps,
            "new_computation": False,
            "fields": list(FIELDS),
            "sha256_before": hashes_before,
            "sha256_after": hashes_after,
            "sources_unchanged": hashes_before == hashes_after,
        },
        "models": models,
        "scale_ordering_at_common_steps": ordering,
        "finding": {
            "strictly_increasing_with_scale_at_every_common_step": all_monotone,
            "pythia_1b_largest_at_every_common_step": one_b_largest,
            "supports_general_drift_norms_growing_with_scale_claim": all_monotone,
            "wording_decision": (
                "retain general scale-growth claim" if all_monotone else
                "remove general scale-growth claim; report the qualified ordering"
            ),
        },
    }
    (RESULTS / "module3_drift_norms.json").write_text(json.dumps(out, indent=1))

    lines = [
        "# Module 3 — joint drift-norm readout across scales",
        "",
        "Descriptive join of frozen `drift_norm_obs_median`, "
        "`drift_norm_pred_median`, and `magnitude_ratio_final_median` fields. "
        "No representations or metrics were recomputed. Like-for-like scale "
        "comparisons use only the five checkpoints shared by all three models.",
        "",
        "## Observed drift norms at shared checkpoints",
        "",
        "| step | 160M | 410M | 1B | strict 160M < 410M < 1B |",
        "|---:|---:|---:|---:|---|",
    ]
    for step in common_steps:
        row = ordering[str(step)]
        values = row["obs_norm_medians"]
        lines.append(
            f"| {step} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} "
            f"| {row['strictly_increasing_with_scale']} |"
        )
    lines += [
        "",
        "## Predicted drift norms at shared checkpoints",
        "",
        "| step | 160M | 410M | 1B |",
        "|---:|---:|---:|---:|",
    ]
    for step in common_steps:
        values = [models[model]["steps"][str(step)]["drift_norm_pred_median"]
                  for model in SOURCES]
        lines.append(f"| {step} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} |")
    lines += [
        "",
        "## Magnitude-ratio ranges over all available checkpoints",
        "",
        "| model | available checkpoints | minimum | maximum |",
        "|---|---:|---:|---:|",
    ]
    for model in SOURCES:
        m = models[model]
        lo, hi = m["magnitude_ratio_range_all_available_steps"]
        lines.append(f"| {model} | {len(m['steps'])} | {lo:.6f} | {hi:.6f} |")
    lines += [
        "",
        "## Verdict",
        "",
        f"- Strictly increasing 160M < 410M < 1B at every shared checkpoint: **{all_monotone}**.",
        f"- 1B has the largest observed drift norm at every shared checkpoint: **{one_b_largest}**.",
        "- The general phrase **'drift norms growing with scale' is not supported** "
        "across the observed trajectories: 160M slightly exceeds 410M at steps 0, "
        "128, and 2000. A qualified statement may report that 1B has the largest "
        "observed norms at the shared checkpoints and that the final-checkpoint "
        "ordering is monotone, without generalizing either to a universal scale law.",
        f"- Frozen sources unchanged: **{out['config']['sources_unchanged']}**. "
        "SHA-256 values and every available per-checkpoint value are stored in "
        "`results/06_context_drift/module3_drift_norms.json`.",
        "",
    ]
    (RESULTS / "module3_drift_norms.md").write_text("\n".join(lines))
    print("saved -> results/06_context_drift/module3_drift_norms.{json,md}", flush=True)


if __name__ == "__main__":
    main()
