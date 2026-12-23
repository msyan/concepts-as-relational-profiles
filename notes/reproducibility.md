# Yoneda × LLM 复现指南

本文件记录当前代码、冻结约定与实验入口。论文与结果的导航见根目录 `README.md`；
历史决策、中期报告与 pilot 记录统一放在 `archives/`，不再与当前结果混放。

## 环境与通用命令

在**仓库根目录**运行：

```bash
python3.12 -m venv env
source env/bin/activate
pip install torch transformer-lens einops numpy pandas matplotlib tqdm \
    datasets huggingface_hub scikit-learn wordfreq jupyter
python -m src.tests                         # UT1–UT7；含真实模型加载与 v2 协议门
python -m src.v2_figures                    # 只读 v2 metrics，重建 results_v2/figures/
python -m src.v2_appendix                   # 从 v2 JSON 直接生成 paper/appendix.md
```

- 网络：`src/__init__.py` 内置 `HF_ENDPOINT=https://hf-mirror.com` 与
  `HF_HUB_DISABLE_XET=1`，显式环境变量优先。
- 本网络的 python `huggingface_hub` TLS 握手曾间歇失败；410M/1B 权重改走
  `scripts/m3_410m_download.sh` / `scripts/m3_1b_gated.sh`，落地到
  `data/models{尺寸}/step*/`。`src/extract.py` 优先读取这些本地目录。
- 设备：全程 CPU、float32、seed 42。TransformerLens 对当前 torch 的 MPS 路径有
  “silently incorrect” 警告，因此不使用 MPS。

## 全局冻结约定

表示提取采用**协议 B**：12 模板均值、目标词位置 span 均值；模板 X 槽不带前导空格。
词过滤采用 spaced-form 单 token（`is_single_token_spaced`），概念集与 probe 集不相交。
重构前必须逐层、逐 checkpoint 中心化；论文 v2 只由 split A 估计均值，并同时应用于 A、B 和 probes；ridge `alpha=1.0`。混淆分析见
`results/01_static_determinacy/module1_main.md`，模板 span 审计见
`results/06_context_drift/module3_drift.md`。

## V2 A-only 重算与补充实验（当前论文主口径）

`results/` 保持 v1 实验冻结；v2 指标、报告和生成图写入 `results_v2/`。论文正文、附录和 `paper/figures/` 已切换到 v2，图片只通过显式 `promote-paper` 同步。
共享中心化接口在 `src/protocol.py`，默认仍支持 `all_concepts`，v2 显式使用 `split_A`。
首次运行先执行 `python -m src.v2_pipeline snapshot` 和 `python -m src.v2_pipeline prepare`；
两者都会拒绝覆盖已冻结的基线快照或 v2 词表。

```bash
# 静态、三尺度动力学与 battery
env/bin/python -m src.m1_recon --center-scope split_A \
  --results-dir results_v2/01_static_determinacy \
  --greedy-output data/module1_greedy_v2.json
env/bin/python -m src.v2_dynamics
env/bin/python -m src.m2b_battery metrics --center-scope split_A \
  --results-dir results_v2/03_robustness_and_mechanism \
  --vocab-path data/module2_battery_vocab_v2.json

# 五时点 zero-ablation、已有消融缓存、跨层增量控制
env/bin/python -m src.v2_ablation run
env/bin/python -m src.v2_ablation legacy
env/bin/python -m src.v2_crosslayer run
env/bin/python -m src.v2_crosslayer aggregate

# Bridge 与辅助分析
env/bin/python -m src.v2_bridge pythia-160m
env/bin/python -m src.v2_bridge pythia-410m
env/bin/python -m src.v2_bridge pythia-1b
env/bin/python -m src.v2_aux

# 论文产物、显式图片同步与端到端验收
env/bin/python -m src.v2_figures
env/bin/python -m src.v2_appendix
env/bin/python -m src.tests
env/bin/python -m src.v2_pipeline promote-paper
env/bin/python -m src.v2_pipeline verify-hashes --allow-paper-promotion
env/bin/python -m src.v2_paper_audit
env/bin/python -m src.v2_report
env/bin/python -m src.v2_manifest
```

`src/v2_crosslayer.py benchmark` 可先对一个完整矩阵计时。410M bridge 只需 W_U 时，
优先用 `env/bin/python scripts/download_wu.py 0 128 512 2000 143000` 做 safetensors
字节范围下载（每时点只取 `embed_out.weight`）；完整模型提取仍可用
`bash scripts/m3_410m_download.sh 128 512 2000 143000`，脚本接受显式时点列表。
最终实验与修订记录为 `results_v2/intermediate_revision_report.md`；详细执行方案为 `notes/draft_revision_plan_v2.md`。`promote-paper` 只同步生成图，`verify-hashes` 默认仍严格禁止论文变化，只有最终验收显式使用 `--allow-paper-promotion` 时才豁免 `paper/main.md` 和 `paper/figures/`；v1 原始输入及 `results/` 的任何变化仍会被拒绝。

## 当前代码地图

| 分析阶段 | 入口 | 主要输出 |
|---|---|---|
| 共享组件 | `extract.py`、`vocab.py`、`induction.py`、`collapse.py`、`tests.py`、`protocol.py` | 模型加载、协议 B、伴随指标、A-only 接口与 UT1–UT7 |
| V2 分析编排 | `v2_dynamics.py`、`v2_ablation.py`、`v2_crosslayer.py`、`v2_bridge.py`、`v2_aux.py` | `results_v2/` 的当前主结果 |
| V2 论文交付 | `v2_figures.py`、`v2_appendix.py`、`v2_paper_audit.py`、`v2_pipeline.py`、`v2_report.py`、`v2_manifest.py` | 七图、附录、论文审计、图片 promotion、报告与验收 |
| 静态基线与决定性 | `m0_analogy.py`；`m1_vocab.py` → `m1_extract.py` → `m1_recon.py` → `m1_report.py` | `results/01_static_determinacy/` |
| 训练动力学 | `m2_vocab.py` → `m2_dynamics.py` → `m2_report.py` → `m2_stats.py` | `results/02_training_dynamics/` |
| 第三尺度与末段复核 | `m2_410m.py metrics|stats`；`m2_late_followup.py` | `02_training_dynamics/module2_410m.*`、`module2_late_followup.*` |
| Probe battery | `m2b_battery.py vocab|extract|metrics|plot` | `03_robustness_and_mechanism/module2_battery.*` |
| 各向异性与稳健性 | `m2c_anisotropy.py`、`m2e_robustness.py` | `03_robustness_and_mechanism/` |
| 历史 induction 局部消融 | `induction_ablation.py`、`induction_ablation_topk.py`；当前主分析为 `v2_ablation.py` | v1 辅助结果；v2 五时点即时效应与动态交互 |
| 跨层迁移 | `m2d_crosslayer.py`、`m2d_direct_control.py` | `results/04_crosslayer/` |
| 复合性边界 | `t1_compositionality.py` | `results/05_compositionality/` |
| 语境漂移 | `m3_extract.py [model] [steps...]` → `m3_analysis.py [model] [steps...]`；`m3_drift_norms.py` | `results/06_context_drift/` |
| 历史 v1 出版图 | `fig_paper.py` | 仅用于有意重建 v1 图；当前论文使用 `v2_figures.py` |

`m2_dynamics.py extract pythia-410m [steps...]` 与 `m3_extract.py` 支持幂等续跑。
410M/1B 的下载—提取门控链保留在 `scripts/`。早期协议对比、pilot 与模块 3 词表草稿
合并脚本已归档；当前 `m3_analysis.py` 不依赖归档 pilot 模块。

## 冻结输入与本地缓存

主要冻结输入：

- `templates.json`、`pilot_vocab.json`、`collapse_texts.json`：协议与固定文本。
- `analogy_filtered.json`、`analogy_filtered_pythia.json`：analogy 题集。
- `module1_vocab.json`、`module2_vocab_pythia.json`、`module2_battery_vocab.json`：
  概念集与 probe 集。
- `t1_chains.json`：262 条 WordNet hypernym 链及 fold 拆分。
- `module3_vocab.json`：45 歧义词 × 2 族 × 16 句，加 12 对照词 × 2 族 × 8 句。

以下目录是可再生表示缓存，保留在 `data/` 供分析复跑，但不纳入 Git：
`reps/module2_*.npz`、`reps_battery/`、`reps_t1/`、`reps_ablation/`、`reps_m3/`。
`data/glove/` 与 `data/models*/` 同样是本地外部数据。小型静态 GPT-2 表示、冻结
JSON metrics、报告与出版图纳入版本控制。

## 结果与论文的对应关系

`results/01`–`06` 按论文分析顺序组织，每个目录同时保存报告、数值 JSON 与诊断图。
根目录 `README.md` 的 **Analysis map** 给出每阶段的精确文件链接。最终论文为
`paper/main.md`，提纲为 `paper/outline.md`，术语表为 `paper/glossary.md`，范畴论定位
素材为 `paper/category_positioning.md`，文献核查为 `notes/literature_positioning.md`。

v1 实验产物已冻结。v2 A-only 重算和补充实验位于 `results_v2/`；`paper/main.md`、`paper/appendix.md` 和 `paper/figures/` 已切换到 v2。数值附录由 `src/v2_appendix.py` 直接生成，`results_v2/paper_sync.json` 记录论文与图片哈希。公开仓库链接、archival DOI 和 venue 模板仍是发布阶段事项。历史进度、风险登记和交接记录见 `archives/notes/`，不作为当前结果入口。
