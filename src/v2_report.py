"""Generate the Chinese v2 experimental report and manuscript-revision recommendations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.v2_common import RESULTS_V2, ROOT, paper_main_changed_from_v1, save_json


def read(relative: str) -> dict:
    return json.loads((RESULTS_V2 / relative).read_text())


def f(x, n=4) -> str:
    return f"{x:.{n}f}"


def interval(c) -> str:
    return f"[{f(c['ci_lo'])}, {f(c['ci_hi'])}]"


def contrast(c) -> str:
    return f"{c['mean_diff']:+.4f} {interval(c)}; p={c['p_two_sided']:.4f}"


def main() -> None:
    s1 = json.loads((ROOT / "results" / "01_static_determinacy" / "module1_metrics.json").read_text())
    s2 = read("01_static_determinacy/module1_metrics.json")
    d1 = json.loads((ROOT / "results" / "02_training_dynamics" / "module2_metrics.json").read_text())
    d2 = read("02_training_dynamics/module2_metrics.json")
    stats = read("02_training_dynamics/module2_stats.json")
    late = read("02_training_dynamics/module2_late_followup.json")
    abl = read("03_robustness_and_mechanism/induction_zero_ablation.json")
    cross = read("04_crosslayer/module2_crosslayer_v2.json")
    comp = read("05_compositionality/module2_compositionality.json")
    robust = read("03_robustness_and_mechanism/module2_robustness.json")
    battery = read("03_robustness_and_mechanism/module2_battery.json")
    bridges = {m: read(f"06_context_drift/{name}") for m, name in (
        ("160M", "module3_drift.json"), ("410M", "module3_drift_410m.json"),
        ("1B", "module3_drift_1b.json"))}
    L = []
    L.append("""# 中间路线 v2：实验结果与文稿修订建议报告

> 实验日期：2026-12-09；文稿切换：2026-12-10  
> 状态：按 `notes/intermediate_revision_plan.md` 完成隔离重算与补充实验，并已按 `notes/draft_revision_plan_v2.md` 完成论文 v2 切换。  
> 实验阶段的 `results/` 未覆盖；`paper/main.md`、`paper/appendix.md` 和 `paper/figures/` 现为 v2 文稿口径。新原始消融缓存位于 `data/reps_ablation_v2/`。

## 1. 总结论

1. **A-only 协议保留主要静态与动力学事实，但所有 headline 必须换成 v2 数值。** GPT-2 high-frequency n=50 的末层零样本余弦为 **0.5186**，shuffled 为 **0.0352**；三尺度仍呈早期峰值、induction 窗口附近下降、末段回升，step-2000 二段 elbow 不变。
2. **Induction 结论必须收窄为即时、局部干预结论。** top-10 heads 在五时点的逐点效应绝对值均不超过约 0.005 cos，两个预固定动态交互均小且 95% CI 跨零；这支持“所测头集合的即时贡献及阶段间交互很小”，不支持排除训练历史上的间接 driver。局部时点的特异性与随机组间变异必须一起报告。
3. **跨层强增量结论未获支持。** 所有 10 个矩阵的非对角 held-out residual R² 均值均为负，810 个非对角单元中没有任何单元的 residual R² 95% CI 高于零。虽然相对 shuffled profile 的改善常为正，但它不足以产生相对零预测的正 held-out R²；应退回描述性跨层迁移，删除“survives redundancy control”“sufficient statistic”“same relational object confirmed”等强句。
4. **Bridge 的正式判定仍只在 step 128/143000 报告。** A-only 下 160M 两点均失败，410M 两点均通过，1B 在 128 失败、143000 通过；正式 pass/fail 格局与 v1 一致。1B 全 18 点只作描述性轨迹，不使用“late-emerging”作为正式判据。
5. **Composition 必须区分三种估计量。** raw composition 的右尾仍存在；aggregate additive gain 小且末段下降；逐链 oracle gain 在 143000 的负值比例为 43.1%（160M）和 63.4%（70M），不能把 raw 的右尾解释成普遍逐链加法收益。

## 2. 协议、版本与验证门

- v2 主口径为 `center_scope=split_A`：均值只由 A 估计，并同时应用于 A、B 和 probes；B 不参与 ridge 拟合或 greedy 选择。v1 的 `all_concepts` 默认路径保留。
- GPT-2 greedy 只用 A 的末层 profile；Pythia greedy 在 step 143000 的 A 上选择并冻结至其他时点，明确是 **final-A-referenced post-hoc battery**。
- `python -m src.tests` 全部通过（含真实模型加载）：改变 B 不改变 A-only 均值或 greedy 顺序；160M step-128 v1 重放差异 `<1e-6`；重算前后原始 SHA-256 不变。
- 跨层 profile 对角线与 v2 动力学逐层结果最大差为 **0**；direct diagonal 作为 sanity reference 记录于 JSON。
- 消融恰好包含 5×4=20 个条件，其中 4 个复用 v1 缓存、16 次新提取；新缓存约 302 MB。所有随机头的 induction scores 均保存在 `induction_zero_ablation.json`。
- 410M W_U 通过 safetensors 范围读取并按 TransformerLens 的 final-LN/双轴中心化规则处理；step 0 与完整模型最大差 `7.45e-09`，step 128 为 0，其余时点复用同一已验证实现。
- 最终机器可读验收见 `validation.json`，完整产物和 v1→v2 差异见 `manifest.json`。

## 3. 静态决定性：主结果保留，更新对照数值

| 指标（GPT-2 末层，high-frequency n=50） | v1 | v2 A-only |
|---|---:|---:|""")
    for key, label in (("zeroshot_B", "zero-shot B"), ("fit_A", "in-sample A reference"),
                       ("shuffled", "shuffled"), ("random_init", "random init")):
        L.append(f"| {label} | {f(s1['controls']['highfreq@50'][key][-1])} | {f(s2['controls']['highfreq@50'][key][-1])} |")
    L.append(f"| i.i.d. Gaussian | {f(s1['controls']['synthetic_iid@50']['zeroshot_B'])} | {f(s2['controls']['synthetic_iid@50']['zeroshot_B'])} |")
    L.append("""

GloVe high-frequency / random / NSM 在 v2 分别为 """
             + " / ".join(f(s2["controls"][k]["zeroshot_B"]) for k in
                          ("glove_highfreq@50", "glove_random@50", "glove_nsm@50"))
             + "。random-init 仍高于 trained model，故仍应解释为退化低秩几何的反例，而不是待击败的下限。fit_A 只能称 **in-sample fit/reference**，不能称严格 ceiling。")
    L.append("""

Probe battery 在 143000 的五类策略 n=5 仍全部超过 0.5：""")
    for model in ("pythia-70m", "pythia-160m"):
        layer = battery["models"][model]["143000"]["n_layers"] - 1
        vals = [battery["models"][model]["143000"]["cells"][f"{strategy}@5"]["zeroshot_B_per_layer"][layer]
                for strategy in ("random", "highfreq", "nsm", "greedy", "pca")]
        L.append(f"- {model}: " + ", ".join(f"{name}={f(value)}" for name, value in zip(
            ("random", "highfreq", "NSM", "greedy", "PCA"), vals)))
    L.append("""

因此“末点低 probe 成本”保留，但 greedy 是末点 A 参考的 post-hoc 顺序，不能据此把整个 battery 改称预注册、跨阶段验证性实验。

## 4. 三尺度动力学：形态与末段方向保留

| 模型 | 早期峰值（step） | 后期谷值（step） | 143000 | elbow | v1→v2 末点变化 |
|---|---:|---:|---:|---:|---:|
""")
    for model in d2["config"]["models"]:
        rows = d2["models"][model]["yoneda"]
        steps = [int(s) for s in rows]
        peak = max((s for s in steps if s <= 512), key=lambda s: rows[str(s)]["final_layer"])
        trough = min((s for s in steps if s >= 512), key=lambda s: rows[str(s)]["final_layer"])
        final = rows["143000"]["final_layer"]
        old = d1["models"][model]["yoneda"]["143000"]["final_layer"]
        L.append(f"| {model} | {f(rows[str(peak)]['final_layer'])} ({peak}) | {f(rows[str(trough)]['final_layer'])} ({trough}) | {f(final)} | {d2['models'][model]['changepoint']['elbow_step']} | {final-old:+.4f} |")
    L.append("""

128-vs-8000 的配对概念对比仍为：""")
    for model in d2["config"]["models"]:
        L.append(f"- {model}: {contrast(stats['models'][model]['contrasts']['128_vs_8000'])}")
    L.append("""

64000→143000 的 v2 结果：

| 模型 | determinacy 差值 [95% CI]; p | fit_A 差值 [95% CI]; p | ratio 差值 [95% CI]; p |
|---|---|---|---|
""")
    for model in d2["config"]["models"]:
        c = late["models"][model]["contrast_143000_minus_64000"]
        L.append(f"| {model} | {contrast(c['determinacy'])} | {contrast(c['fit_A'])} | {contrast(c['universality_ratio'])} |")
    L.append("""

早期峰值、谷深随尺度增加、step-2000 elbow 和末段恢复均可保留；410M 的最深单点谷在 v2 为 step 16000，不能再写成 8000–16000 并列的精确点值。所有区间只覆盖概念抽样，不覆盖训练种子；末段仍是观察到的 endpoint trend，不是渐近结晶证据。

## 5. 五时点 induction zero-ablation

### 5.1 全部 20 个逐点结果

| step | 条件 | ablated mean | Δ vs baseline [95% CI] | p |
|---|---|---:|---|---:|
""")
    for step in abl["config"]["steps"]:
        for condition in abl["config"]["conditions"]:
            row = abl["checkpoints"][str(step)]["conditions"][condition]
            c = row["vs_baseline"]
            L.append(f"| {step} | {condition} | {f(row['mean'])} | {c['mean_diff']:+.5f} {interval(c)} | {c['p_two_sided']:.4f} |")
    L.append("""

### 5.2 预固定动态交互与随机组间变异

| 交互 | 条件 | 效应差 [95% CI] | p |
|---|---|---|---|
""")
    for label in ("decline_8000_minus_128", "late_143000_minus_64000"):
        for condition in abl["config"]["conditions"]:
            c = abl["dynamic_interactions"][label][condition]
            L.append(f"| {label} | {condition} | {c['mean_diff']:+.5f} {interval(c)} | {c['p_two_sided']:.4f} |")
        v = abl["dynamic_interactions"][label]["random_between_set_variation"]
        L.append(f"| {label} | 随机组间 range / SD | {v['range']:.5f} / {v['sample_sd']:.5f} | — |")
    ind_decline = abl["dynamic_interactions"]["decline_8000_minus_128"]["ind_zero"]
    ind_late = abl["dynamic_interactions"]["late_143000_minus_64000"]["ind_zero"]
    L.append(f"""

**解释。** induction 的下降阶段交互为 {ind_decline['mean_diff']:+.5f} {interval(ind_decline)}，末段交互为 {ind_late['mean_diff']:+.5f} {interval(ind_late)}；两者均跨零。step 8000 的 induction 效应对三组随机对照均为正且区间不含零，step 2000 则只有 seed-42 对照复现 v1 的反向特异性，说明局部特异性不能跨对照泛化。末段随机交互 range 为 {abl['dynamic_interactions']['late_143000_minus_64000']['random_between_set_variation']['range']:.5f}，大于 induction 点估计的绝对值。建议写“top-10 的即时必要贡献较小，未检测到其解释两个阶段对比的证据；机制仍开放”，不要写“causal rejection of the training-dynamics driver”。完整头集合、scores、shuffled 和 ind-vs-random 对比均在 JSON。

## 6. 跨层 direct-linear 增量控制

| 模型 / step | profile off-diag | direct-ridge off-diag | residual R² mean | residual R² median | residual cosine | R² CI>0 比例 |
|---|---:|---:|---:|---:|---:|---:|
""")
    for key, row in cross["summaries"].items():
        L.append(f"| {key} | {f(row['profile_offdiag_mean'])} | {f(row['direct_offdiag_mean'])} | {f(row['residual_r2_offdiag_mean'])} | {f(row['residual_r2_offdiag_median'])} | {f(row['residual_cos_offdiag_mean'])} | {row['residual_r2_ci_above_zero_fraction']:.1%} |")
    L.append("""

主指标是 A 内固定 5-fold direct cross-fitting 后的 held-out pooled residual R²，零预测的 R² 定义为 0；零向量没有余弦定义，辅助表按实现约定记为 0。所有矩阵均完成 20 次 profile、20 次 direct 和 10 次 residual profile 置换。相对 shuffle 的 R² 改善在不少单元显著为正，但其点估计仍低于零预测；这属于“比错误配对好，但不足以泛化预测 direct residual”，不能选择性用来恢复强增量叙事。正向或负向 residual 结果都不反证关系结构本身，只要求把 §5.4 退回描述性跨层迁移。direct map 应统一称 **direct-ridge reference**，不是任意 readout 的理论 ceiling。

## 7. Bridge：正式判据与完整 1B 轨迹

| 模型 | step | headline [95% CI] | split-half floor (p) | control words (p) | 正式判定 |
|---|---:|---|---|---|---|
""")
    for model, bridge in bridges.items():
        for step in ("128", "143000"):
            row = bridge["steps"][step]
            h = row["headline_final"]
            floor = row["comparisons"]["splithalf_floor"]
            ctrl = row["comparisons"]["control_words"]
            L.append(f"| {model} | {step} | {f(h['mean'])} [{f(h['ci_lo'])}, {f(h['ci_hi'])}] | {f(floor['control_mean'])} ({floor['p_one_sided']:.4g}) | {f(ctrl['control_mean'])} ({ctrl['p_one_sided']:.4g}) | {'PASS' if row['formal_pass'] else 'FAIL'} |")
    L.append("""

### 1B 全 18 点五对照表（除两个正式点外均描述性）

| step | headline | split-half | random dir. | control words | mismatched | shuffled coords |
|---:|---:|---:|---:|---:|---:|---:|
""")
    b1 = bridges["1B"]
    for step in b1["config"]["steps"]:
        row = b1["steps"][str(step)]
        c = row["comparisons"]
        L.append(f"| {step} | {f(row['headline_final']['mean'])} | {f(c['splithalf_floor']['control_mean'])} | {f(c['random_direction']['control_mean'])} | {f(c['control_words']['control_mean'])} | {f(c['mismatched_dphi']['control_mean'])} | {f(c['shuffled_coords']['control_mean'])} |")
    L.append("""

正式格局未变，但正文所有 bridge 点值、CI、p 和 behavioral readout 应重新从 v2 JSON 引用。其他时点的 `formal_pass` 字段仅为完整诊断计算，不得挑选为新的正式判据。“late-emerging”应删除；可写“1B 在预指定的末点通过、在早期点未通过”。

## 8. Composition 与稳健性

| 模型 | step | raw composition | aggregate gain | oracle gain mean | oracle 负值比例 | raw median | raw >0.3 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
""")
    for model in ("pythia-160m", "pythia-70m"):
        for step in ("64000", "143000"):
            row = comp["models"][model]["trajectory"][step]
            L.append(f"| {model} | {step} | {f(row['composition'])} | {f(row['aggregate_additive_gain'])} | {f(row['oracle_gain_mean'])} | {row['oracle_gain_negative_fraction']:.1%} | {f(row['composition_quantiles']['50'])} | {row['composition_positive_03_fraction']:.1%} |")
    L.append("""
143000−64000 的 aggregate additive gain 对比：""")
    for model in ("pythia-160m", "pythia-70m"):
        c = comp["models"][model]["contrast_143000_minus_64000"]["aggregate_additive_gain"]
        L.append(f"- {model}: {contrast(c)}")
    L.append("""

因此可保留“raw alignment 上升、aggregate additive gain 小且末段下降”，但应把“heavy-tailed/right tail”限定于 raw composition。oracle 只作敏感性诊断，其负值比例和分位数必须同报。

固定 median-heuristic RBF 在三个尺度、两个时点均差于线性，差值范围为 """
             + f"{min(row['rbf_minus_linear'] for m in robust['q4_kernel_ridge'].values() for row in m.values()):.4f} 至 "
             + f"{max(row['rbf_minus_linear'] for m in robust['q4_kernel_ridge'].values() for row in m.values()):.4f}"
             + "。没有嵌套调参，所以只能说该配置未显示优势，不能推广成“非线性无益”或“线性充分”。")
    L.append("""

## 9. `paper/main.md` 修订执行记录（2026-12-10 已实施）

以下原建议已纳入 v2 正文、附录和图表，具体成文以 `paper/main.md` 为准。

1. **摘要、§1（原第 7、17–19 行）**：将 0.515/0.021 更新为 0.519/0.035；删除“causal rejection”和“cross-layer survives redundancy control”；把贡献改为五时点即时消融与 direct-linear residual 的边界结果。
2. **§3（第 52–54 行）**：把“concept-distribution mean”明确为“split-A mean，并同样减去于 A/B/probes”；fit_A 改为 in-sample reference；P2 不把 held-out 回归泛化写成 uniqueness up to isomorphism 的验证。
3. **§4（第 60、68 行）**：静态 headline 标明 GPT-2、high-frequency、n=50；说明 greedy 的 final-A post-hoc 性质；bootstrap p 使用有限重抽样校正，不再出现 `p=0`，CI 半宽按 v2 实际值更新。
4. **§5.1（第 74–78 行）**：更新 static 全套对照与 greedy 数值；RBF 限定 median-heuristic 单配置，不写“nonlinearity buys nothing”。
5. **§5.2（第 82–90 行）**：用 v2 三尺度 18 点统一替换；410M 谷点改为 16000；保留非单调形态、scale-deepened valley、step-2000 elbow 和末段恢复，但不宣称渐近稳定。analogy/behavioral 的“monotonic”改为“总体上升，存在局部回落”。
6. **§5.3（第 98 行）**：整段改写为五时点、四组 zero-ablation 的完整结果；保留局部效应，但强调两个动态交互跨零、随机组间变异和训练历史因果不可识别。旧 top-k/mean ablation 只作辅助。
7. **§5.4（第 102–104 行）**：删除“ceiling”“sufficient statistic”“rules out redundancy”“P4 confirmed”。可保留 profile/direct 描述矩阵，并明确 residual R² 主分析未提供正向增量证据。P4 与 PRH 的对应降为动机性类比。
8. **§5.5（第 108–112 行）**：raw、aggregate 和 per-chain oracle 分段报告；右尾仅限 raw，补 oracle 负值比例与分位数；aggregate 末段下降结论保留。
9. **§5.6（第 118–139 行）**：替换为 v2 表；正式判定只给 128/143000；删除 1B“late-emerging”；1B 全 18 点和其他尺度非正式点均标描述性。
10. **§6–7（第 143–153 行）**：同步收窄因果、跨层和范畴论对账；新增限制：final-A-referenced battery、直接线性残差无正 R²、有限 bridge 词集、单 run/单 token/英文概念集。补齐图注、附录、参考文献、仓库链接和 DOI 占位。

### 摘要核心句建议稿（英文，仅供后续修订）

> Using an inductive split-A-only centering protocol, relational determinacy remains non-monotonic across three Pythia scales. Five-checkpoint zero ablation shows small immediate effects of the measured top-10 induction heads and no detectable contribution to the two pre-specified dynamic contrasts, without excluding training-history drivers. Cross-layer profiles transfer descriptively, but cross-fitted residual analysis does not yield positive held-out R² beyond direct-ridge prediction. Compositionality is weak at the aggregate level and heterogeneous across chains, while the bridge criterion remains phase- and scale-dependent at the two pre-specified checkpoints.

## 10. 产物导航

- 主配置与验收：`config.json`、`validation.json`、`manifest.json`
- 静态：`01_static_determinacy/module1_metrics.json`
- 动力学：`02_training_dynamics/module2_{metrics,stats,late_followup}.json`
- 消融与稳健性：`03_robustness_and_mechanism/`
- 跨层：`04_crosslayer/module2_crosslayer_v2.json`（含全部单元与置换汇总）
- Composition：`05_compositionality/module2_compositionality.json`
- Bridge：`06_context_drift/`
- 七张 v2 图及图注：`figures/`（PNG + PDF，经 `promote-paper` 同步至 `paper/figures/`）
""")
    report_path = RESULTS_V2 / "intermediate_revision_report.md"
    report_text = "\n".join(L)
    report_text = re.sub(r"(?m)^(\|[-: |]+\|)\n\n", r"\1\n", report_text)
    report_path.write_text(report_text)
    summary = {
        "config": {"paper_modified": paper_main_changed_from_v1(), "center_scope": "split_A"},
        "static_main_retained": True,
        "dynamics_main_retained": True,
        "causal_scope": "small immediate measured-head effects; no training-history exclusion",
        "crosslayer_positive_increment_supported": False,
        "bridge_formal": {m: b["pre_registered_success"] for m, b in bridges.items()},
        "composition_oracle_negative_fraction_143000": {
            m: comp["models"][m]["trajectory"]["143000"]["oracle_gain_negative_fraction"]
            for m in ("pythia-70m", "pythia-160m")},
        "report": str(report_path.relative_to(ROOT)),
    }
    inputs = [RESULTS_V2 / p for p in (
        "01_static_determinacy/module1_metrics.json",
        "02_training_dynamics/module2_metrics.json", "02_training_dynamics/module2_stats.json",
        "02_training_dynamics/module2_late_followup.json",
        "03_robustness_and_mechanism/induction_zero_ablation.json",
        "03_robustness_and_mechanism/module2_battery.json",
        "03_robustness_and_mechanism/module2_robustness.json",
        "04_crosslayer/module2_crosslayer_v2.json",
        "05_compositionality/module2_compositionality.json",
        "06_context_drift/module3_drift.json", "06_context_drift/module3_drift_410m.json",
        "06_context_drift/module3_drift_1b.json")]
    save_json(RESULTS_V2 / "report_summary.json", summary, input_paths=inputs)
    print(f"saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
