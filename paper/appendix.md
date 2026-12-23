# Appendix: Concepts as Relational Profiles

This appendix supplements `paper/main.md` and uses the split-A-only v2 protocol throughout. All numerical tables are generated directly from versioned JSON artifacts by `env/bin/python -m src.v2_appendix`; no values are copied from the v1 manuscript. Intervals are 95% bootstrap intervals over the resampling unit identified in the main text and do not include training-seed uncertainty.

## A. Protocol, vocabularies, and notation

The per-layer, per-checkpoint center is $\mu_A=|A|^{-1}\sum_{t\in A}h_t$. It is subtracted from A, B, and probes before profiles and reconstruction targets are computed. B does not enter centering, ridge fitting, or greedy selection. The legacy `all_concepts` route remains available only for v1 reproduction and transductive sensitivity analysis.

The concept set contains 400 English single-token concepts in 17 categories. Splits are 315/85 for GPT-2 and 309/91 for Pythia. The static headline uses high-frequency-50; Pythia dynamics and bridge experiments use mixed-136. The battery contains four word-selection strategies—high-frequency, random, NSM, and greedy—plus a PCA reference. GPT-2 greedy selection uses final-layer A profiles. Pythia greedy selection uses step-143000 A profiles and is frozen for the remaining checkpoints, so it is final-A-referenced and post-hoc.


| Term | Definition |
|---|---|
| Relational profile $\phi(t)$ | Cosines between a centered concept representation and the frozen probe representations |
| Zero-shot reconstruction cosine | Mean cosine between the shared readout prediction and true centered representation on B |
| In-sample reference | The same readout evaluated on A; not a theoretical upper bound |
| Generalization ratio | Zero-shot B cosine divided by in-sample A reference |
| Direct-ridge reference | Ridge map from source representations to target representations; not an arbitrary-readout upper bound |
| Residual R² | Held-out pooled residual prediction score; zero residual prediction has R²=0 |
| Raw composition | Mean $\cos(d_1+d_2,d_{12})$ over evaluation chains |
| Aggregate additive gain | Mean composition minus the stronger single-level baseline mean |
| Per-chain oracle gain | Composition minus the best single-level baseline separately within each chain; sensitivity only |
| Formal bridge verdict | Five-control decision at steps 128 and 143000 only |
| Participation ratio | $(\sum\lambda)^2/\sum\lambda^2$ for the concept-cloud covariance spectrum |
| Immediate ablation effect | Ablated minus baseline determinacy at the same checkpoint; not a training-history effect |


## B. Static and developmental results

### B.1 Static controls


| Condition | Final-layer value |
|---|---|
| Zero-shot B | 0.5186 |
| In-sample A reference | 0.5784 |
| Shuffled | 0.0352 |
| Random initialization | 0.5842 |
| Gaussian | 0.1384 |
| GloVe high-frequency-50 | 0.4552 |
| GloVe random-50 | 0.5605 |
| GloVe NSM-50 | 0.5056 |
| Uncentered zero-shot B | 0.9763 |
| Uncentered shuffled | 0.9753 |
| Uncentered random initialization | 0.9997 |


Source: `results_v2/01_static_determinacy/module1_metrics.json`.


### B.2 Complete 18-checkpoint trajectories


**pythia-70m.**


| Step | Zero-shot | 95% CI | In-sample ref. | Ratio | Shuffled |
|---|---|---|---|---|---|
| 0 | 0.7190 | [0.7064, 0.7319] | 0.8336 | 0.8625 | 0.0299 |
| 2 | 0.7190 | [0.7064, 0.7319] | 0.8336 | 0.8625 | 0.0299 |
| 8 | 0.7190 | [0.7064, 0.7319] | 0.8338 | 0.8623 | 0.0313 |
| 32 | 0.7098 | [0.6968, 0.7231] | 0.8315 | 0.8536 | 0.0355 |
| 64 | 0.7383 | [0.7253, 0.7515] | 0.8298 | 0.8898 | 0.0737 |
| 128 | 0.7968 | [0.7862, 0.8070] | 0.8518 | 0.9355 | 0.0947 |
| 256 | 0.7905 | [0.7782, 0.8030] | 0.8424 | 0.9384 | 0.0718 |
| 512 | 0.7493 | [0.7391, 0.7595] | 0.8263 | 0.9068 | 0.0096 |
| 1000 | 0.7603 | [0.7496, 0.7705] | 0.8365 | 0.9089 | 0.0190 |
| 2000 | 0.7050 | [0.6945, 0.7156] | 0.7903 | 0.8921 | -0.0177 |
| 3000 | 0.6990 | [0.6865, 0.7118] | 0.7875 | 0.8877 | -0.0361 |
| 4000 | 0.6899 | [0.6772, 0.7027] | 0.7811 | 0.8832 | -0.0200 |
| 5000 | 0.6809 | [0.6665, 0.6953] | 0.7766 | 0.8769 | -0.0422 |
| 8000 | 0.6722 | [0.6584, 0.6858] | 0.7663 | 0.8772 | -0.0350 |
| 16000 | 0.6761 | [0.6608, 0.6908] | 0.7656 | 0.8830 | -0.0404 |
| 32000 | 0.6719 | [0.6564, 0.6873] | 0.7580 | 0.8865 | -0.0093 |
| 64000 | 0.6849 | [0.6689, 0.7008] | 0.7684 | 0.8914 | -0.0066 |
| 143000 | 0.7081 | [0.6843, 0.7323] | 0.7629 | 0.9282 | -0.0814 |


**pythia-160m.**


| Step | Zero-shot | 95% CI | In-sample ref. | Ratio | Shuffled |
|---|---|---|---|---|---|
| 0 | 0.6606 | [0.6460, 0.6754] | 0.8035 | 0.8222 | -0.0037 |
| 2 | 0.6606 | [0.6460, 0.6754] | 0.8035 | 0.8222 | -0.0037 |
| 8 | 0.6618 | [0.6471, 0.6766] | 0.8043 | 0.8228 | -0.0036 |
| 32 | 0.6527 | [0.6362, 0.6687] | 0.7988 | 0.8171 | -0.0091 |
| 64 | 0.7638 | [0.7498, 0.7776] | 0.8277 | 0.9227 | -0.0117 |
| 128 | 0.7842 | [0.7705, 0.7973] | 0.8379 | 0.9359 | -0.0430 |
| 256 | 0.7836 | [0.7678, 0.7993] | 0.8339 | 0.9397 | -0.0618 |
| 512 | 0.7527 | [0.7402, 0.7650] | 0.8266 | 0.9106 | -0.0146 |
| 1000 | 0.7250 | [0.7137, 0.7362] | 0.8103 | 0.8948 | -0.0146 |
| 2000 | 0.6698 | [0.6563, 0.6833] | 0.7655 | 0.8750 | -0.0326 |
| 3000 | 0.6468 | [0.6333, 0.6604] | 0.7480 | 0.8647 | -0.0326 |
| 4000 | 0.6367 | [0.6221, 0.6512] | 0.7346 | 0.8668 | -0.0485 |
| 5000 | 0.6250 | [0.6080, 0.6414] | 0.7231 | 0.8643 | -0.0505 |
| 8000 | 0.6129 | [0.5976, 0.6286] | 0.7137 | 0.8587 | -0.0105 |
| 16000 | 0.6270 | [0.6080, 0.6456] | 0.7134 | 0.8788 | -0.0456 |
| 32000 | 0.6468 | [0.6277, 0.6660] | 0.7149 | 0.9048 | -0.0204 |
| 64000 | 0.6577 | [0.6374, 0.6779] | 0.7167 | 0.9176 | -0.0231 |
| 143000 | 0.6967 | [0.6628, 0.7294] | 0.7205 | 0.9669 | -0.0898 |


**pythia-410m.**


| Step | Zero-shot | 95% CI | In-sample ref. | Ratio | Shuffled |
|---|---|---|---|---|---|
| 0 | 0.6324 | [0.6147, 0.6500] | 0.7898 | 0.8007 | -0.0073 |
| 2 | 0.6324 | [0.6147, 0.6500] | 0.7898 | 0.8007 | -0.0073 |
| 8 | 0.6306 | [0.6134, 0.6479] | 0.7894 | 0.7988 | -0.0083 |
| 32 | 0.6751 | [0.6555, 0.6945] | 0.7868 | 0.8580 | -0.0598 |
| 64 | 0.7896 | [0.7749, 0.8038] | 0.8379 | 0.9424 | -0.0219 |
| 128 | 0.7794 | [0.7651, 0.7937] | 0.8372 | 0.9309 | 0.0020 |
| 256 | 0.8247 | [0.8105, 0.8384] | 0.8579 | 0.9612 | -0.0646 |
| 512 | 0.8233 | [0.8115, 0.8351] | 0.8659 | 0.9509 | -0.0899 |
| 1000 | 0.7442 | [0.7337, 0.7543] | 0.8149 | 0.9132 | -0.0268 |
| 2000 | 0.6559 | [0.6420, 0.6695] | 0.7501 | 0.8743 | -0.0243 |
| 3000 | 0.6182 | [0.6049, 0.6315] | 0.7147 | 0.8650 | -0.0170 |
| 4000 | 0.6006 | [0.5854, 0.6153] | 0.6978 | 0.8606 | 0.0080 |
| 5000 | 0.5921 | [0.5759, 0.6083] | 0.6940 | 0.8531 | 0.0054 |
| 8000 | 0.5687 | [0.5531, 0.5842] | 0.6768 | 0.8403 | 0.0021 |
| 16000 | 0.5667 | [0.5513, 0.5822] | 0.6702 | 0.8457 | -0.0111 |
| 32000 | 0.5701 | [0.5539, 0.5866] | 0.6638 | 0.8588 | 0.0035 |
| 64000 | 0.5826 | [0.5652, 0.5995] | 0.6665 | 0.8741 | 0.0184 |
| 143000 | 0.6029 | [0.5862, 0.6194] | 0.6755 | 0.8926 | -0.0137 |


### B.3 Pre-specified developmental contrasts

| Model | Contrast | Difference [95% CI]; two-sided p |
|---|---|---|
| pythia-70m | 128_vs_8000 | +0.12459 [0.1101, 0.1397]; p=0.0002 |
| pythia-70m | 0_vs_128 | -0.07783 [-0.0905, -0.0653]; p=0.0002 |
| pythia-70m | 8000_vs_143000 | -0.03591 [-0.0581, -0.0145]; p=0.0014 |
| pythia-70m | 512_vs_2000 | +0.04426 [0.0354, 0.0532]; p=0.0002 |
| pythia-160m | 128_vs_8000 | +0.17132 [0.1519, 0.1905]; p=0.0002 |
| pythia-160m | 0_vs_128 | -0.12361 [-0.1377, -0.1098]; p=0.0002 |
| pythia-160m | 8000_vs_143000 | -0.08379 [-0.1153, -0.0520]; p=0.0002 |
| pythia-160m | 512_vs_2000 | +0.08287 [0.0698, 0.0955]; p=0.0002 |
| pythia-410m | 128_vs_8000 | +0.21063 [0.1933, 0.2270]; p=0.0002 |
| pythia-410m | 0_vs_128 | -0.14695 [-0.1611, -0.1327]; p=0.0002 |
| pythia-410m | 8000_vs_143000 | -0.03418 [-0.0466, -0.0222]; p=0.0002 |
| pythia-410m | 512_vs_2000 | +0.16746 [0.1534, 0.1810]; p=0.0002 |


### B.4 Final-interval contrasts

| Model | Quantity | 143000−64000 |
|---|---|---|
| pythia-70m | determinacy | +0.02319 [0.0033, 0.0439]; p=0.0214 |
| pythia-70m | fit_A | -0.00552 [-0.0138, 0.0030]; p=0.1996 |
| pythia-70m | universality_ratio | +0.03685 [0.0092, 0.0662]; p=0.008799 |
| pythia-70m | effective_rank_all400 | -28.02911 |
| pythia-70m | effective_rank_split_A | -27.73220 |
| pythia-160m | determinacy | +0.03901 [0.0127, 0.0646]; p=0.0028 |
| pythia-160m | fit_A | +0.00379 [-0.0093, 0.0164]; p=0.5771 |
| pythia-160m | universality_ratio | +0.04931 [0.0089, 0.0899]; p=0.0138 |
| pythia-160m | effective_rank_all400 | -15.89555 |
| pythia-160m | effective_rank_split_A | -16.52784 |
| pythia-410m | determinacy | +0.02029 [0.0137, 0.0268]; p=0.0002 |
| pythia-410m | fit_A | +0.00891 [0.0057, 0.0121]; p=0.0002 |
| pythia-410m | universality_ratio | +0.01851 [0.0079, 0.0293]; p=0.0009999 |
| pythia-410m | effective_rank_all400 | -3.67406 |
| pythia-410m | effective_rank_split_A | -2.94449 |


### B.5 Low-probe-cost battery at step 143000

| Model | Readout at n=5 | Final-layer zero-shot cosine |
|---|---|---|
| pythia-70m | random | 0.5537 |
| pythia-70m | highfreq | 0.5283 |
| pythia-70m | nsm | 0.5368 |
| pythia-70m | greedy | 0.5549 |
| pythia-70m | pca | 0.6114 |
| pythia-160m | random | 0.5979 |
| pythia-160m | highfreq | 0.5846 |
| pythia-160m | nsm | 0.5886 |
| pythia-160m | greedy | 0.6164 |
| pythia-160m | pca | 0.6517 |


### B.6 Effective-rank sensitivity

| Model | Step | All-400 descriptive | Split-A sensitivity |
|---|---|---|---|
| pythia-160m | 0 | 118.6846 | 110.1157 |
| pythia-160m | 64000 | 19.0532 | 19.5949 |
| pythia-160m | 143000 | 3.1576 | 3.0670 |
| pythia-70m | 0 | 102.8065 | 96.5473 |
| pythia-70m | 64000 | 33.0630 | 32.6440 |
| pythia-70m | 143000 | 5.0339 | 4.9118 |
| pythia-410m | 0 | 127.5627 | 118.1039 |
| pythia-410m | 64000 | 44.6619 | 44.1759 |
| pythia-410m | 143000 | 40.9878 | 41.2314 |


### B.7 Category summaries

| Model | Step | Minimum category | Maximum category | Spread |
|---|---|---|---|---|
| pythia-70m | 128 | abstract=0.7447 | tools=0.8305 | 0.0859 |
| pythia-70m | 143000 | sports_games=0.6129 | kitchen=0.7907 | 0.1778 |
| pythia-160m | 128 | abstract=0.7432 | buildings=0.8429 | 0.0997 |
| pythia-160m | 143000 | sports_games=0.5694 | buildings=0.7890 | 0.2196 |
| pythia-410m | 128 | plants_nature=0.7026 | emotions=0.8316 | 0.1290 |
| pythia-410m | 143000 | sports_games=0.5221 | professions=0.6837 | 0.1616 |


Each category has five or six B concepts. The 160M step-143000 category values are:


| Category | n B | Mean zero-shot cosine |
|---|---|---|
| abstract | 5 | 0.7061 |
| animals | 6 | 0.6877 |
| body | 5 | 0.6529 |
| buildings | 6 | 0.7890 |
| clothing | 6 | 0.6021 |
| emotions | 5 | 0.7469 |
| foods | 5 | 0.7002 |
| furniture | 6 | 0.7776 |
| kitchen | 5 | 0.7848 |
| music_arts | 6 | 0.6643 |
| plants_nature | 5 | 0.6560 |
| professions | 6 | 0.7880 |
| school_science | 5 | 0.6422 |
| sports_games | 5 | 0.5694 |
| tools | 5 | 0.6786 |
| vehicles | 5 | 0.6659 |
| verbs | 5 | 0.7062 |


### B.8 Anisotropy and RBF sensitivity

| Model | Cloud ρ | p | Dispersion ρ | p | Cloud @128 | Cloud @143000 |
|---|---|---|---|---|---|---|
| pythia-70m | -0.3003 | 0.2260 | 0.0320 | 0.8997 | 0.9043 | 0.9893 |
| pythia-160m | 0.0217 | 0.9320 | 0.0341 | 0.8933 | 0.9224 | 0.9860 |



| Model | Step | Linear | RBF | Median-heuristic γ | RBF−linear |
|---|---|---|---|---|---|
| pythia-70m | 128 | 0.7968 | 0.6765 | 0.067707 | -0.1203 |
| pythia-70m | 143000 | 0.7081 | 0.5699 | 0.019321 | -0.1383 |
| pythia-160m | 128 | 0.7842 | 0.6801 | 0.078956 | -0.1041 |
| pythia-160m | 143000 | 0.6967 | 0.5963 | 0.013429 | -0.1003 |
| pythia-410m | 128 | 0.7794 | 0.6756 | 0.078682 | -0.1037 |
| pythia-410m | 143000 | 0.6029 | 0.5199 | 0.113563 | -0.0830 |


## C. Induction zero-ablation

The intervention is zero ablation at `blocks.l.attn.hook_z` for the checkpoint-specific top-10 induction heads and three layer-matched random sets. Four cached conditions were reused from v1 and 16 were newly extracted. The primary scope is immediate measured-head contribution at the measured checkpoints.

### C.1 All 20 pointwise conditions


| Step | Condition | Ablated mean | Δ baseline [95% CI]; p |
|---|---|---|---|
| 128 | ind_zero | 0.7867 | +0.00249 [0.00145, 0.00357]; p=0.0002 |
| 128 | rnd42_zero | 0.7862 | +0.00200 [0.00112, 0.00287]; p=0.0002 |
| 128 | rnd43_zero | 0.7853 | +0.00108 [0.00016, 0.00199]; p=0.0222 |
| 128 | rnd44_zero | 0.7856 | +0.00142 [0.00052, 0.00235]; p=0.002 |
| 2000 | ind_zero | 0.6662 | -0.00361 [-0.00543, -0.00181]; p=0.0002 |
| 2000 | rnd42_zero | 0.6689 | -0.00088 [-0.00211, 0.00035]; p=0.156 |
| 2000 | rnd43_zero | 0.6657 | -0.00414 [-0.00536, -0.00285]; p=0.0002 |
| 2000 | rnd44_zero | 0.6647 | -0.00513 [-0.00646, -0.00376]; p=0.0002 |
| 8000 | ind_zero | 0.6161 | +0.00317 [0.00039, 0.00593]; p=0.0274 |
| 8000 | rnd42_zero | 0.6112 | -0.00171 [-0.00312, -0.00022]; p=0.0212 |
| 8000 | rnd43_zero | 0.6089 | -0.00398 [-0.00567, -0.00231]; p=0.0002 |
| 8000 | rnd44_zero | 0.6106 | -0.00230 [-0.00404, -0.00059]; p=0.0104 |
| 64000 | ind_zero | 0.6585 | +0.00083 [-0.00361, 0.00514]; p=0.6989 |
| 64000 | rnd42_zero | 0.6561 | -0.00158 [-0.00381, 0.00059]; p=0.1552 |
| 64000 | rnd43_zero | 0.6522 | -0.00550 [-0.00829, -0.00277]; p=0.0002 |
| 64000 | rnd44_zero | 0.6493 | -0.00835 [-0.01187, -0.00481]; p=0.0002 |
| 143000 | ind_zero | 0.7014 | +0.00475 [-0.01124, 0.02082]; p=0.5677 |
| 143000 | rnd42_zero | 0.6916 | -0.00509 [-0.01102, 0.00055]; p=0.07839 |
| 143000 | rnd43_zero | 0.6921 | -0.00455 [-0.01295, 0.00341]; p=0.2782 |
| 143000 | rnd44_zero | 0.6954 | -0.00132 [-0.00828, 0.00543]; p=0.7243 |


### C.2 Both pre-specified interactions and all random sets

| Interaction | Condition | Effect difference [95% CI]; p |
|---|---|---|
| decline_8000_minus_128 | ind_zero | +0.00068 [-0.00238, 0.00371]; p=0.6637 |
| decline_8000_minus_128 | rnd42_zero | -0.00370 [-0.00537, -0.00205]; p=0.0002 |
| decline_8000_minus_128 | rnd43_zero | -0.00506 [-0.00696, -0.00314]; p=0.0002 |
| decline_8000_minus_128 | rnd44_zero | -0.00372 [-0.00570, -0.00170]; p=0.0004 |
| decline_8000_minus_128 | Random-set range / SD | 0.00136 / 0.00078 |
| late_143000_minus_64000 | ind_zero | +0.00392 [-0.01182, 0.01952]; p=0.6363 |
| late_143000_minus_64000 | rnd42_zero | -0.00351 [-0.00887, 0.00178]; p=0.201 |
| late_143000_minus_64000 | rnd43_zero | +0.00095 [-0.00762, 0.00893]; p=0.8093 |
| late_143000_minus_64000 | rnd44_zero | +0.00703 [0.00016, 0.01322]; p=0.0446 |
| late_143000_minus_64000 | Random-set range / SD | 0.01054 / 0.00529 |


### C.3 Induction-versus-random paired contrasts

| Step | Contrast | Difference [95% CI]; p |
|---|---|---|
| 128 | ind_zero−rnd42_zero | +0.00049 [-0.00068, 0.00169]; p=0.422 |
| 128 | ind_zero−rnd43_zero | +0.00142 [0.00006, 0.00282]; p=0.041 |
| 128 | ind_zero−rnd44_zero | +0.00107 [-0.00021, 0.00236]; p=0.1026 |
| 2000 | ind_zero−rnd42_zero | -0.00274 [-0.00519, -0.00025]; p=0.0314 |
| 2000 | ind_zero−rnd43_zero | +0.00053 [-0.00152, 0.00250]; p=0.6045 |
| 2000 | ind_zero−rnd44_zero | +0.00151 [-0.00078, 0.00375]; p=0.1964 |
| 8000 | ind_zero−rnd42_zero | +0.00488 [0.00189, 0.00785]; p=0.0024 |
| 8000 | ind_zero−rnd43_zero | +0.00716 [0.00411, 0.01017]; p=0.0002 |
| 8000 | ind_zero−rnd44_zero | +0.00548 [0.00208, 0.00880]; p=0.0016 |
| 64000 | ind_zero−rnd42_zero | +0.00241 [-0.00229, 0.00692]; p=0.3058 |
| 64000 | ind_zero−rnd43_zero | +0.00633 [0.00126, 0.01122]; p=0.0142 |
| 64000 | ind_zero−rnd44_zero | +0.00918 [0.00422, 0.01410]; p=0.0004 |
| 143000 | ind_zero−rnd42_zero | +0.00985 [-0.00502, 0.02477]; p=0.1966 |
| 143000 | ind_zero−rnd43_zero | +0.00930 [-0.00659, 0.02497]; p=0.2518 |
| 143000 | ind_zero−rnd44_zero | +0.00607 [-0.00937, 0.02132]; p=0.454 |


### C.4 Head identities and induction scores

| Step | Condition | Head (induction score) |
|---|---|---|
| 128 | ind_zero | L8H4 (0.0054); L9H8 (0.0047); L2H0 (0.0045); L5H7 (0.0045); L6H9 (0.0044); L8H11 (0.0044); L10H11 (0.0044); L5H10 (0.0043); L4H6 (0.0043); L9H3 (0.0043) |
| 128 | rnd42_zero | L2H1 (0.0032); L4H9 (0.0042); L5H4 (0.0039); L5H5 (0.0030); L6H10 (0.0032); L8H7 (0.0042); L8H0 (0.0035); L9H0 (0.0028); L9H6 (0.0031); L10H8 (0.0003) |
| 128 | rnd43_zero | L2H6 (0.0033); L4H8 (0.0032); L5H3 (0.0037); L5H0 (0.0038); L6H0 (0.0037); L8H9 (0.0029); L8H2 (0.0014); L9H11 (0.0042); L9H6 (0.0031); L10H9 (0.0006) |
| 128 | rnd44_zero | L2H8 (0.0033); L4H1 (0.0034); L5H8 (0.0038); L5H2 (0.0028); L6H4 (0.0027); L8H0 (0.0035); L8H10 (0.0033); L9H1 (0.0030); L9H11 (0.0042); L10H0 (0.0031) |
| 2000 | ind_zero | L4H6 (0.9637); L4H10 (0.9543); L4H11 (0.8817); L4H8 (0.6441); L5H6 (0.4773); L5H0 (0.4002); L5H10 (0.2311); L6H6 (0.1138); L5H9 (0.0994); L5H5 (0.0918) |
| 2000 | rnd42_zero | L4H3 (-0.0078); L4H0 (0.0033); L4H7 (-0.0064); L4H4 (-0.0075); L5H3 (0.0281); L5H1 (-0.0036); L5H7 (0.0831); L5H11 (0.0157); L5H4 (0.0448); L6H5 (0.0031) |
| 2000 | rnd43_zero | L4H3 (-0.0078); L4H0 (0.0033); L4H2 (0.0068); L4H7 (-0.0064); L5H7 (0.0831); L5H3 (0.0281); L5H2 (0.0367); L5H8 (-0.0077); L5H11 (0.0157); L6H3 (0.0193) |
| 2000 | rnd44_zero | L4H2 (0.0068); L4H3 (-0.0078); L4H0 (0.0033); L4H5 (-0.0098); L5H4 (0.0448); L5H1 (-0.0036); L5H8 (-0.0077); L5H11 (0.0157); L5H3 (0.0281); L6H4 (0.0043) |
| 8000 | ind_zero | L4H6 (0.9664); L4H11 (0.9080); L4H10 (0.8889); L4H8 (0.7695); L5H0 (0.7262); L5H6 (0.6561); L5H7 (0.2269); L5H5 (0.2102); L5H10 (0.2045); L6H6 (0.1645) |
| 8000 | rnd42_zero | L4H3 (-0.0084); L4H0 (-0.0027); L4H7 (-0.0078); L4H4 (-0.0089); L5H3 (0.0297); L5H1 (-0.0091); L5H8 (-0.0086); L5H11 (-0.0014); L5H4 (0.0705); L6H5 (-0.0029) |
| 8000 | rnd43_zero | L4H3 (-0.0084); L4H0 (-0.0027); L4H2 (-0.0064); L4H7 (-0.0078); L5H8 (-0.0086); L5H3 (0.0297); L5H2 (0.0881); L5H9 (0.1274); L5H11 (-0.0014); L6H3 (0.0140) |
| 8000 | rnd44_zero | L4H2 (-0.0064); L4H3 (-0.0084); L4H0 (-0.0027); L4H5 (-0.0099); L5H4 (0.0705); L5H1 (-0.0091); L5H9 (0.1274); L5H11 (-0.0014); L5H3 (0.0297); L6H4 (-0.0024) |
| 64000 | ind_zero | L4H6 (0.9274); L4H10 (0.8116); L5H0 (0.7671); L5H6 (0.6803); L9H5 (0.6075); L4H8 (0.6062); L8H2 (0.6042); L4H11 (0.4779); L5H7 (0.3356); L8H11 (0.3269) |
| 64000 | rnd42_zero | L4H3 (-0.0084); L4H0 (-0.0092); L4H7 (-0.0095); L4H4 (-0.0094); L5H5 (0.0278); L5H1 (-0.0098); L5H2 (0.0941); L8H7 (0.0211); L8H8 (0.2213); L9H9 (0.2628) |
| 64000 | rnd43_zero | L4H3 (-0.0084); L4H0 (-0.0092); L4H2 (-0.0092); L4H7 (-0.0095); L5H4 (0.0198); L5H8 (-0.0097); L5H11 (-0.0084); L8H10 (0.0287); L8H8 (0.2213); L9H2 (0.1722) |
| 64000 | rnd44_zero | L4H2 (-0.0092); L4H3 (-0.0084); L4H0 (-0.0092); L4H5 (-0.0095); L5H9 (0.0035); L5H5 (0.0278); L5H2 (0.0941); L8H1 (0.1243); L8H0 (-0.0071); L9H3 (0.0051) |
| 143000 | ind_zero | L4H6 (0.9353); L8H2 (0.9004); L4H10 (0.7795); L5H0 (0.7603); L4H8 (0.7347); L5H6 (0.7338); L9H8 (0.6651); L8H8 (0.5926); L9H9 (0.5872); L4H11 (0.5711) |
| 143000 | rnd42_zero | L4H3 (-0.0084); L4H0 (-0.0089); L4H7 (-0.0095); L4H4 (-0.0092); L5H3 (0.0049); L5H8 (-0.0094); L8H5 (-0.0034); L8H11 (0.5112); L9H6 (0.5339); L9H7 (0.3412) |
| 143000 | rnd43_zero | L4H3 (-0.0084); L4H0 (-0.0089); L4H2 (-0.0090); L4H7 (-0.0095); L5H9 (0.0057); L5H5 (0.0199); L8H10 (0.0809); L8H3 (0.0258); L9H3 (0.0060); L9H6 (0.5339) |
| 143000 | rnd44_zero | L4H2 (-0.0090); L4H3 (-0.0084); L4H0 (-0.0089); L4H5 (-0.0094); L5H7 (0.5596); L5H10 (0.1282); L8H11 (0.5112); L8H10 (0.0809); L9H11 (-0.0091); L9H1 (-0.0090) |


### C.5 Legacy auxiliary conditions


These cached mean- and zero-ablation conditions use A-only scoring but are not primary dynamic evidence. `k1`, `k5`, and `k30` are available only at step 2000.


| Legacy condition (step_condition) | Final-layer cosine | Shuffled |
|---|---|---|
| 143000_ind_mean | 0.6986 | -0.0854 |
| 143000_ind_zero | 0.7014 | -0.0615 |
| 143000_rnd_mean | 0.6988 | -0.0746 |
| 143000_rnd_zero | 0.6916 | -0.0462 |
| 2000_ind_mean | 0.6666 | -0.0326 |
| 2000_ind_zero | 0.6662 | -0.0276 |
| 2000_k1_ind_mean | 0.6698 | -0.0322 |
| 2000_k1_ind_zero | 0.6707 | -0.0322 |
| 2000_k1_rnd_mean | 0.6703 | -0.0333 |
| 2000_k1_rnd_zero | 0.6697 | -0.0333 |
| 2000_k30_ind_mean | 0.6623 | -0.0332 |
| 2000_k30_ind_zero | 0.6521 | -0.0259 |
| 2000_k30_rnd_mean | 0.6706 | -0.0294 |
| 2000_k30_rnd_zero | 0.6652 | -0.0303 |
| 2000_k5_ind_mean | 0.6682 | -0.0334 |
| 2000_k5_ind_zero | 0.6689 | -0.0295 |
| 2000_k5_rnd_mean | 0.6700 | -0.0351 |
| 2000_k5_rnd_zero | 0.6680 | -0.0355 |
| 2000_rnd_mean | 0.6713 | -0.0351 |
| 2000_rnd_zero | 0.6689 | -0.0357 |


## D. Cross-layer transfer and residual analysis

Direct predictions are cross-fitted within A with five shuffled folds (`random_state=42`). A full-A direct map generates B residuals. The primary score is held-out pooled residual R²; zero prediction has R²=0. Each matrix uses 20 profile permutations, 20 direct permutations, and 10 residual-profile permutations. Cellwise intervals do not include training-seed uncertainty. Complete cell records are in `results_v2/04_crosslayer/module2_crosslayer_v2.json` and the checkpoint-specific JSON files.


| Matrix | Profile | Off/diag | Direct | Profile/direct | E→L−L→E | Residual R² | Residual cos | R² vs shuffle | CI>0 |
|---|---|---|---|---|---|---|---|---|---|
| pythia-70m/step0 | 0.5989 | 0.8939 | 0.8353 | 0.7170 | 0.0285 | -0.1057 | -0.0517 | 0.0489 | 0.000 |
| pythia-70m/step128 | 0.6153 | 0.8797 | 0.8442 | 0.7289 | 0.1055 | -0.0839 | -0.0322 | 0.0492 | 0.000 |
| pythia-70m/step512 | 0.6080 | 0.8871 | 0.8117 | 0.7491 | 0.0614 | -0.0797 | -0.0554 | 0.0387 | 0.000 |
| pythia-70m/step2000 | 0.6508 | 0.9340 | 0.8249 | 0.7889 | 0.0315 | -0.0702 | -0.0559 | 0.0340 | 0.000 |
| pythia-70m/step143000 | 0.5756 | 0.8462 | 0.7544 | 0.7629 | 0.0728 | -0.0591 | -0.0704 | 0.0123 | 0.000 |
| pythia-160m/step0 | 0.5459 | 0.8983 | 0.8027 | 0.6800 | 0.0233 | -0.0860 | -0.0339 | 0.0466 | 0.000 |
| pythia-160m/step128 | 0.5764 | 0.8791 | 0.8115 | 0.7103 | 0.0904 | -0.0673 | -0.0205 | 0.0478 | 0.000 |
| pythia-160m/step512 | 0.6170 | 0.9188 | 0.8135 | 0.7585 | 0.0678 | -0.0617 | -0.0306 | 0.0417 | 0.000 |
| pythia-160m/step2000 | 0.6400 | 0.9394 | 0.8311 | 0.7700 | 0.0282 | -0.0660 | -0.0426 | 0.0361 | 0.000 |
| pythia-160m/step143000 | 0.5924 | 0.8936 | 0.7579 | 0.7817 | 0.0634 | -0.0317 | -0.0373 | 0.0074 | 0.000 |


There are 810 off-diagonal cells in total; none has residual-R² 95% CI above zero. Positive improvement over shuffle is a secondary diagnostic and does not imply positive R² relative to zero residual prediction.


## E. Compositionality

### E.1 Complete trajectories


**pythia-70m.**


| Step | Raw | Baseline d1 | Baseline d2 | Aggregate | Oracle mean | Oracle neg. |
|---|---|---|---|---|---|---|
| 0 | 0.0599 | 0.0233 | 0.0482 | 0.0117 | -0.0369 | 0.737 |
| 2 | 0.0599 | 0.0233 | 0.0482 | 0.0117 | -0.0369 | 0.737 |
| 8 | 0.0601 | 0.0234 | 0.0483 | 0.0118 | -0.0367 | 0.740 |
| 32 | 0.0595 | 0.0219 | 0.0479 | 0.0116 | -0.0362 | 0.737 |
| 64 | 0.0586 | 0.0214 | 0.0448 | 0.0138 | -0.0871 | 0.836 |
| 128 | 0.0933 | 0.0388 | 0.0678 | 0.0255 | -0.1194 | 0.809 |
| 256 | 0.1946 | 0.1736 | 0.1406 | 0.0210 | -0.0370 | 0.634 |
| 512 | 0.1986 | 0.1737 | 0.1429 | 0.0249 | -0.0145 | 0.546 |
| 1000 | 0.1866 | 0.1677 | 0.1227 | 0.0189 | -0.0205 | 0.637 |
| 2000 | 0.2214 | 0.1951 | 0.1674 | 0.0263 | -0.0109 | 0.584 |
| 3000 | 0.2173 | 0.1862 | 0.1730 | 0.0311 | -0.0085 | 0.546 |
| 4000 | 0.2182 | 0.1863 | 0.1728 | 0.0319 | -0.0096 | 0.534 |
| 5000 | 0.2046 | 0.1746 | 0.1577 | 0.0300 | -0.0118 | 0.576 |
| 8000 | 0.2145 | 0.1859 | 0.1626 | 0.0285 | -0.0099 | 0.553 |
| 16000 | 0.2263 | 0.1924 | 0.1852 | 0.0338 | -0.0096 | 0.542 |
| 32000 | 0.2386 | 0.2107 | 0.1929 | 0.0279 | -0.0104 | 0.550 |
| 64000 | 0.2507 | 0.2245 | 0.1971 | 0.0262 | -0.0112 | 0.546 |
| 143000 | 0.2766 | 0.2597 | 0.2078 | 0.0170 | -0.0475 | 0.634 |


**pythia-160m.**


| Step | Raw | Baseline d1 | Baseline d2 | Aggregate | Oracle mean | Oracle neg. |
|---|---|---|---|---|---|---|
| 0 | 0.0605 | 0.0198 | 0.0462 | 0.0143 | -0.0368 | 0.718 |
| 2 | 0.0605 | 0.0198 | 0.0462 | 0.0143 | -0.0368 | 0.718 |
| 8 | 0.0589 | 0.0187 | 0.0451 | 0.0138 | -0.0376 | 0.740 |
| 32 | 0.0553 | 0.0175 | 0.0431 | 0.0121 | -0.0349 | 0.752 |
| 64 | 0.0292 | -0.0047 | 0.0379 | -0.0087 | -0.0969 | 0.790 |
| 128 | 0.0884 | 0.0424 | 0.0717 | 0.0167 | -0.0532 | 0.710 |
| 256 | 0.1856 | 0.1583 | 0.1435 | 0.0273 | -0.0320 | 0.630 |
| 512 | 0.2159 | 0.1875 | 0.1519 | 0.0284 | -0.0130 | 0.553 |
| 1000 | 0.2184 | 0.1903 | 0.1619 | 0.0281 | -0.0152 | 0.576 |
| 2000 | 0.2285 | 0.1967 | 0.1757 | 0.0318 | -0.0064 | 0.538 |
| 3000 | 0.2410 | 0.2060 | 0.1941 | 0.0350 | -0.0097 | 0.519 |
| 4000 | 0.2449 | 0.2113 | 0.1978 | 0.0336 | -0.0078 | 0.492 |
| 5000 | 0.2519 | 0.2250 | 0.2038 | 0.0269 | -0.0049 | 0.511 |
| 8000 | 0.2528 | 0.2254 | 0.2022 | 0.0274 | -0.0063 | 0.534 |
| 16000 | 0.2633 | 0.2384 | 0.2189 | 0.0249 | -0.0055 | 0.492 |
| 32000 | 0.2906 | 0.2723 | 0.2406 | 0.0183 | -0.0094 | 0.523 |
| 64000 | 0.3198 | 0.3033 | 0.2714 | 0.0166 | -0.0071 | 0.534 |
| 143000 | 0.4172 | 0.4043 | 0.3897 | 0.0130 | -0.0035 | 0.431 |


### E.2 Final-interval contrasts

| Model | Quantity | 143000−64000 [95% CI]; p |
|---|---|---|
| pythia-70m | composition | +0.02596 [-0.0063, 0.0576]; p=0.121 |
| pythia-70m | baseline_d1 | +0.03515 [0.0011, 0.0684]; p=0.043 |
| pythia-70m | baseline_d2 | +0.01063 [-0.0085, 0.0294]; p=0.2726 |
| pythia-70m | aggregate_additive_gain | -0.00919 [-0.0139, -0.0044]; p=0.0007999 |
| pythia-160m | composition | +0.09743 [0.0547, 0.1385]; p=0.0002 |
| pythia-160m | baseline_d1 | +0.10100 [0.0585, 0.1416]; p=0.0002 |
| pythia-160m | baseline_d2 | +0.11829 [0.0782, 0.1564]; p=0.0002 |
| pythia-160m | aggregate_additive_gain | -0.00357 [-0.0068, -0.0003]; p=0.0314 |


### E.3 Raw and oracle quantiles at step 143000

| Model | Distribution | Percentile / statistic | Value |
|---|---|---|---|
| pythia-70m | composition_quantiles | 5 | -0.5036 |
| pythia-70m | composition_quantiles | 25 | -0.0020 |
| pythia-70m | composition_quantiles | 50 | 0.4322 |
| pythia-70m | composition_quantiles | 75 | 0.6179 |
| pythia-70m | composition_quantiles | 95 | 0.7716 |
| pythia-70m | oracle_gain_quantiles | 5 | -0.2905 |
| pythia-70m | oracle_gain_quantiles | 25 | -0.0747 |
| pythia-70m | oracle_gain_quantiles | 50 | -0.0146 |
| pythia-70m | oracle_gain_quantiles | 75 | 0.0157 |
| pythia-70m | oracle_gain_quantiles | 95 | 0.0554 |
| pythia-70m | oracle negative fraction | — | 0.6336 |
| pythia-70m | raw fraction >0.3 | — | 0.5878 |
| pythia-160m | composition_quantiles | 5 | -0.6417 |
| pythia-160m | composition_quantiles | 25 | 0.0398 |
| pythia-160m | composition_quantiles | 50 | 0.6757 |
| pythia-160m | composition_quantiles | 75 | 0.8353 |
| pythia-160m | composition_quantiles | 95 | 0.9057 |
| pythia-160m | oracle_gain_quantiles | 5 | -0.0653 |
| pythia-160m | oracle_gain_quantiles | 25 | -0.0182 |
| pythia-160m | oracle_gain_quantiles | 50 | 0.0048 |
| pythia-160m | oracle_gain_quantiles | 75 | 0.0222 |
| pythia-160m | oracle_gain_quantiles | 95 | 0.0367 |
| pythia-160m | oracle negative fraction | — | 0.4313 |
| pythia-160m | raw fraction >0.3 | — | 0.6756 |


## F. Contextual drift bridge

Formal pass/fail is defined only at steps 128 and 143000. All other rows below are descriptive, even when a machine-readable diagnostic pass field exists. Control-word comparison is unpaired; the other formal comparisons follow the paired bridge-word protocol.

### F.1 All bridge checkpoints and five controls



**160M.**


| Step | Headline | Split-half | Random dir. | Control words | Mismatched | Shuffled | Status |
|---|---|---|---|---|---|---|---|
| 0 | 0.4777 | 0.4834 | 0.0289 | 0.4946 | -0.0056 | 0.0073 | descriptive |
| 128 | 0.7084 | 0.6961 | 0.0287 | 0.7148 | -0.0206 | 0.0210 | formal |
| 512 | 0.5907 | 0.5469 | 0.0293 | 0.5591 | 0.0618 | 0.0223 | descriptive |
| 2000 | 0.4063 | 0.3649 | 0.0289 | 0.3710 | 0.0052 | 0.0179 | descriptive |
| 143000 | 0.6278 | 0.5202 | 0.0290 | 0.5567 | 0.1139 | 0.0662 | formal |


**410M.**


| Step | Headline | Split-half | Random dir. | Control words | Mismatched | Shuffled | Status |
|---|---|---|---|---|---|---|---|
| 0 | 0.4568 | 0.4665 | 0.0248 | 0.4594 | -0.0143 | 0.0033 | descriptive |
| 128 | 0.6945 | 0.6580 | 0.0251 | 0.6366 | -0.0439 | 0.0190 | formal |
| 512 | 0.6318 | 0.6059 | 0.0246 | 0.6261 | 0.0036 | 0.0305 | descriptive |
| 2000 | 0.4016 | 0.3449 | 0.0248 | 0.3633 | 0.0288 | 0.0282 | descriptive |
| 143000 | 0.4584 | 0.3739 | 0.0249 | 0.3187 | 0.0232 | 0.0441 | formal |


**1B.**


| Step | Headline | Split-half | Random dir. | Control words | Mismatched | Shuffled | Status |
|---|---|---|---|---|---|---|---|
| 0 | 0.2898 | 0.2812 | 0.0174 | 0.2790 | 0.0005 | 0.0021 | descriptive |
| 2 | 0.2898 | 0.2812 | 0.0174 | 0.2790 | 0.0005 | 0.0021 | descriptive |
| 8 | 0.2882 | 0.2818 | 0.0173 | 0.2799 | -0.0019 | 0.0026 | descriptive |
| 32 | 0.3454 | 0.3165 | 0.0175 | 0.3255 | -0.0405 | 0.0065 | descriptive |
| 64 | 0.6006 | 0.5700 | 0.0176 | 0.5590 | -0.0899 | 0.0071 | descriptive |
| 128 | 0.6254 | 0.5871 | 0.0175 | 0.6065 | -0.0732 | 0.0414 | formal |
| 256 | 0.6009 | 0.5550 | 0.0177 | 0.5639 | 0.0008 | 0.0267 | descriptive |
| 512 | 0.5566 | 0.4842 | 0.0177 | 0.5233 | -0.0538 | 0.0284 | descriptive |
| 1000 | 0.4088 | 0.3713 | 0.0176 | 0.3696 | -0.0003 | 0.0236 | descriptive |
| 2000 | 0.3330 | 0.2666 | 0.0176 | 0.2818 | -0.0196 | 0.0245 | descriptive |
| 3000 | 0.3103 | 0.2613 | 0.0177 | 0.2766 | -0.0169 | 0.0238 | descriptive |
| 4000 | 0.3439 | 0.2687 | 0.0176 | 0.2731 | -0.0094 | 0.0326 | descriptive |
| 5000 | 0.3403 | 0.2691 | 0.0176 | 0.2831 | -0.0221 | 0.0332 | descriptive |
| 8000 | 0.3405 | 0.2549 | 0.0175 | 0.2466 | -0.0340 | 0.0440 | descriptive |
| 16000 | 0.3593 | 0.2629 | 0.0176 | 0.2512 | -0.0322 | 0.0419 | descriptive |
| 32000 | 0.3890 | 0.2900 | 0.0177 | 0.2576 | -0.0408 | 0.0498 | descriptive |
| 64000 | 0.4116 | 0.3147 | 0.0176 | 0.2645 | -0.0378 | 0.0575 | descriptive |
| 143000 | 0.4519 | 0.3471 | 0.0177 | 0.2844 | -0.0368 | 0.0579 | formal |


### F.2 Behavioral readout and magnitude ratios

| Model | Step | Unembedding cosine | Norm ratio median | Observed norm | Predicted norm |
|---|---|---|---|---|---|
| 160M | 0 | 0.4789 | 3.0766 | 2.8231 | 0.8977 |
| 160M | 128 | 0.7232 | 3.8105 | 4.4252 | 1.1684 |
| 160M | 512 | 0.7819 | 3.2283 | 4.4824 | 1.4522 |
| 160M | 2000 | 0.5886 | 3.9920 | 10.2256 | 2.6653 |
| 160M | 143000 | 0.8997 | 3.5767 | 12.3847 | 3.1191 |
| 410M | 0 | 0.4576 | 3.1893 | 2.4999 | 0.7797 |
| 410M | 128 | 0.6973 | 4.2736 | 4.3617 | 0.9933 |
| 410M | 512 | 0.7925 | 3.6649 | 5.3087 | 1.4520 |
| 410M | 2000 | 0.5776 | 4.2481 | 10.0682 | 2.7898 |
| 410M | 143000 | 0.4779 | 3.4944 | 20.2624 | 5.4862 |
| 1B | 0 | 0.2904 | 4.9429 | 4.0754 | 0.7977 |
| 1B | 2 | 0.2904 | 4.9430 | 4.0754 | 0.7977 |
| 1B | 8 | 0.2887 | 4.9348 | 4.0185 | 0.7876 |
| 1B | 32 | 0.3467 | 4.2101 | 2.6612 | 0.6757 |
| 1B | 64 | 0.6002 | 3.2002 | 4.7289 | 1.5315 |
| 1B | 128 | 0.6439 | 4.5048 | 6.6524 | 1.3891 |
| 1B | 256 | 0.7472 | 3.8856 | 7.5741 | 2.0265 |
| 1B | 512 | 0.7694 | 3.2015 | 8.3678 | 2.6724 |
| 1B | 1000 | 0.6468 | 3.8987 | 10.9562 | 2.6335 |
| 1B | 2000 | 0.5392 | 4.7461 | 22.5589 | 5.0332 |
| 1B | 3000 | 0.5020 | 5.0791 | 29.7963 | 6.4789 |
| 1B | 4000 | 0.5183 | 4.9002 | 39.1750 | 8.6409 |
| 1B | 5000 | 0.4946 | 4.7741 | 46.1132 | 9.8575 |
| 1B | 8000 | 0.4792 | 4.9878 | 62.9109 | 12.4236 |
| 1B | 16000 | 0.4675 | 4.4571 | 83.4074 | 19.4221 |
| 1B | 32000 | 0.4665 | 4.1028 | 89.8241 | 21.8903 |
| 1B | 64000 | 0.4732 | 4.0914 | 86.5219 | 18.7453 |
| 1B | 143000 | 0.4812 | 3.7767 | 55.2433 | 13.7498 |


The unembedding readout is descriptive and has no confirmatory controls. Magnitude ratios are medians of observed divided by predicted drift norms.


### F.3 Per-word heterogeneity at step 143000

| Model | n words | Min | Median | Max | Q25 | Q75 |
|---|---|---|---|---|---|---|
| 160M | 45 | 0.2216 | 0.6031 | 0.9442 | 0.4069 | 0.8458 |
| 410M | 45 | 0.2822 | 0.4550 | 0.6753 | 0.3668 | 0.5388 |
| 1B | 45 | 0.2020 | 0.4586 | 0.7043 | 0.3512 | 0.5348 |


### F.4 Unembedding validation

| 410M step | W_U shape | Maximum absolute difference | Passed |
|---|---|---|---|
| 0 | 1024 × 50304 | 7.45e-09 | True |
| 128 | 1024 × 50304 | 0 | True |


## G. Evidence map and reproduction

The canonical data sources are:

- Static: `results_v2/01_static_determinacy/module1_metrics.json`.
- Dynamics: `results_v2/02_training_dynamics/module2_{metrics,stats,late_followup}.json`.
- Robustness and ablation: `results_v2/03_robustness_and_mechanism/`.
- Cross-layer: `results_v2/04_crosslayer/module2_crosslayer_v2.json` and `checkpoints/`.
- Composition: `results_v2/05_compositionality/module2_compositionality.json`.
- Bridge: `results_v2/06_context_drift/`.
- Figures: `src/v2_figures.py` and `results_v2/figures/`.
- Validation: `results_v2/validation.json`, `hash_verification.json`, and `manifest.json`.

The main-text figure numbering follows order of first citation. Source filenames are retained for pipeline compatibility: Figure 1=`fig1_schematic`, Figure 2=`fig3_static`, Figure 3=`fig2_dynamics`, Figure 4=`fig7_robustness`, Figure 5=`fig4_crosslayer`, Figure 6=`fig6_compositionality`, and Figure 7=`fig5_bridge`.

Run from the repository root:

```bash
env/bin/python -m src.tests
env/bin/python -m src.v2_figures
env/bin/python -m src.v2_appendix
env/bin/python -m src.v2_pipeline verify-hashes --allow-paper-promotion
env/bin/python -m src.v2_paper_audit
env/bin/python -m src.v2_report
env/bin/python -m src.v2_manifest
```

The strict `verify-hashes` behavior remains available for experiment-stage checks. The explicit `--allow-paper-promotion` option permits changes only under `paper/main.md` and `paper/figures/`, while continuing to reject changes to v1 raw inputs and `results/`.

Environment versions recorded in the manifest:


| Package | Version |
|---|---|
| numpy | 2.5.3 |
| torch | 2.14.0 |
| transformer-lens | 3.9.0 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |


The public repository URL and archival DOI remain release actions rather than fabricated citation fields. The Chinese execution plan is `notes/draft_revision_plan_v2.md`; the completed experimental basis and validation history are in `results_v2/intermediate_revision_report.md`.
