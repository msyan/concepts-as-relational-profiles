"""Audit the revised manuscript, appendix, links, and paper synchronization."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.v2_common import (PAPER_FIGURE_MAP, RESULTS_V2, ROOT,
                           paper_figures_synchronized, paper_main_changed_from_v1,
                           save_json)


def main() -> None:
    paper = ROOT / "paper"
    text = (paper / "main.md").read_text()
    appendix = (paper / "appendix.md").read_text()
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}
    required = [
        "0.5186", "0.5784", "0.0352", "0.5842", "0.1384",
        "0.7968 @128", "0.6719 @32000", "0.7842 @128", "0.6129 @8000",
        "0.8247 @256", "0.5667 @16000", "0.7081", "0.6967", "0.6029",
        "+0.00068 [−0.0024, 0.0037]", "+0.00392 [−0.0118, 0.0195]",
        "0.01054", "−0.1057 to −0.0317", "810 off-diagonal cells",
        "43.1%", "63.4%", "0.4172", "0.2766", "0.0130", "0.0170",
        "0.7084 [0.6896, 0.7275]", "0.6278 [0.5602, 0.6953]",
        "0.6945 [0.6723, 0.7160]", "0.4584 [0.4261, 0.4899]",
        "0.6254 [0.6002, 0.6504]", "0.4519 [0.4171, 0.4866]",
        "0.8997", "0.7925", "0.7694", "0.4779", "0.4812",
    ]
    missing = [value for value in required if value not in text]
    checks["required_v2_claims_present"] = not missing
    details["missing_v2_claims"] = missing
    banned = [
        "causal rejection", "late-emerging", "nonlinearity buys nothing",
        "in-sample ceiling", "direct-linear ceiling", "sufficient statistic",
        "0.515", "0.021 for shuffled", "[authors", "venue/ID", "to be completed", "†",
    ]
    present = [value for value in banned if value.lower() in text.lower()]
    checks["banned_legacy_claims_absent"] = not present
    details["banned_claims_present"] = present
    checks["no_zero_p_value"] = re.search(r"p\s*=\s*0(?:\s|$)", text) is None
    displays = re.findall(r"\$\$(.*?)\$\$", text, flags=re.S)
    remainder = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    inlines = re.findall(r"(?<!\$)\$([^$\n]+)\$(?!\$)", remainder)
    math_formulas = [*displays, *inlines]
    checks["latex_delimiters_and_braces"] = (
        re.search(r"\\[\(\)\[\]]", text) is None
        and bool(math_formulas)
        and all(formula.strip() and formula.count("{") == formula.count("}")
                for formula in math_formulas))
    details["math_formula_counts"] = {"inline": len(inlines), "display": len(displays)}
    checks["no_legacy_lu_2025"] = "Lu et al., 2025" not in text
    checks["main_and_figures_marked_v2"] = (
        paper_main_changed_from_v1() and "split-A-only v2 protocol" in text)
    checks["paper_figures_synchronized"] = paper_figures_synchronized()
    hash_verification = json.loads((RESULTS_V2 / "hash_verification.json").read_text())
    checks["protected_v1_unchanged"] = hash_verification.get(
        "protected_v1_unchanged", hash_verification["passed"])
    figure_failures = []
    for number, stem in PAPER_FIGURE_MAP.items():
        if text.count(f"**Figure {number}.**") != 1:
            figure_failures.append(f"caption {number}")
        if f"figures/{stem}.png" not in text:
            figure_failures.append(f"link {stem}")
        for suffix in (".png", ".pdf"):
            if not (paper / "figures" / f"{stem}{suffix}").exists():
                figure_failures.append(f"missing {stem}{suffix}")
    checks["seven_figures_linked_and_present"] = not figure_failures
    details["figure_failures"] = figure_failures
    table_failures = [str(number) for number in range(1, 7)
                      if text.count(f"**Table {number}.**") != 1]
    checks["six_tables_present_in_order"] = not table_failures
    details["table_failures"] = table_failures
    table6 = text.split("**Table 6.**", 1)[1].split("The descriptive 1B trajectory", 1)[0]
    checks["bridge_bold_only_full_pass"] = table6.count("**0.") == 3
    ablation = json.loads((RESULTS_V2 / "03_robustness_and_mechanism" / "induction_zero_ablation.json").read_text())
    missing_ablation = []
    missing_heads = []
    for step in ablation["config"]["steps"]:
        for condition in ablation["config"]["conditions"]:
            if f"| {step} | {condition} |" not in appendix:
                missing_ablation.append(f"{step}/{condition}")
            for layer, head in ablation["checkpoints"][str(step)]["heads"][condition]["heads"]:
                if f"L{layer}H{head}" not in appendix:
                    missing_heads.append(f"{step}/{condition}/L{layer}H{head}")
    checks["appendix_all_20_ablation_conditions"] = not missing_ablation
    checks["appendix_all_head_identities"] = not missing_heads
    details["missing_ablation_conditions"] = missing_ablation
    details["missing_head_identities"] = missing_heads[:20]
    cross = json.loads((RESULTS_V2 / "04_crosslayer" / "module2_crosslayer_v2.json").read_text())
    missing_cross = [key for key in cross["summaries"] if f"| {key} |" not in appendix]
    checks["appendix_all_10_crosslayer_matrices"] = not missing_cross
    details["missing_crosslayer_matrices"] = missing_cross
    bridge = json.loads((RESULTS_V2 / "06_context_drift" / "module3_drift_1b.json").read_text())
    bridge_section = appendix.split("**1B.**", 1)[1].split("### F.2", 1)[0]
    missing_bridge = [step for step in bridge["config"]["steps"]
                      if f"| {step} |" not in bridge_section]
    checks["appendix_all_1b_18_checkpoints"] = not missing_bridge
    details["missing_1b_checkpoints"] = missing_bridge
    checks["appendix_oracle_quantiles"] = all(
        f"| {model} | oracle_gain_quantiles | {q} |" in appendix
        for model in ("pythia-70m", "pythia-160m") for q in ("5", "25", "50", "75", "95"))
    broken_links = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        target = match.group(1)
        if target.startswith(("http://", "https://", "#")):
            continue
        local = target.split("#", 1)[0]
        if local and not (paper / local).resolve().exists():
            broken_links.append(target)
    checks["main_local_links_resolve"] = not broken_links
    details["broken_local_links"] = broken_links
    details["counts"] = {
        "main_words": len(text.split()),
        "appendix_words": len(appendix.split()),
        "ablation_conditions": 20,
        "crosslayer_matrices": len(cross["summaries"]),
        "bridge_1b_checkpoints": len(bridge["config"]["steps"]),
        "figures": len(PAPER_FIGURE_MAP),
        "tables": 6,
    }
    passed = all(checks.values())
    save_json(RESULTS_V2 / "paper_audit.json", {
        "config": {"protocol": "v2", "paper": "paper/main.md", "appendix": "paper/appendix.md"},
        "checks": checks,
        "passed": passed,
        "details": details,
    }, input_paths=[paper / "main.md", paper / "appendix.md", paper / "outline.md",
                    paper / "glossary.md", paper / "category_positioning.md",
                    ROOT / "notes" / "draft_revision_plan_v2.md"])
    print(f"paper audit: {'PASS' if passed else 'FAIL'}; {sum(checks.values())}/{len(checks)} checks", flush=True)
    if not passed:
        raise AssertionError(json.dumps({k: v for k, v in checks.items() if not v}) + "\n" + json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    main()
