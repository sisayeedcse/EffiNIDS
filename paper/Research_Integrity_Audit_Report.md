# Independent Research-Integrity Audit Report — EffiNIDS (ICEEICT 2027, Paper ID 3073)

**Audit Date:** 2026-12-28 (Updated Post-Camera-Ready Remediation)  
**Audited Manuscript:** `paper/EffiNIDS.tex` & compiled `paper/EffiNIDS.pdf` (verified **6 pages, A4 `210.00 × 297.00 mm`, `230.57 KiB`**)  
**Audited Code & Data:** `src/effinids_utils.py`, `scripts/exp1_multiseed_mcnemar.py`, `scripts/exp2_k_sweep_raw_fields.py`, `scripts/exp2e_top_raw_multiseed.py`, `scripts/exp3_latency_benchmark.py`, `scripts/exp3b_coupled_latency_benchmark.py`, `scripts/exp4_conflict_and_compact_audit.py`, `scripts/exp5_train_cv_confirmatory.py`, `scripts/audit_fairness_and_cv.py`, `results/metrics/`, `results/metrics/revision/`.

---

## Executive Verdict Summary

| # | Audit Dimension | Verdict | Summary of Findings & Disclosures |
|---|---|---|---|
| 1 | Training-only fitting, ranking & hyperparameters | **PASS (fitting/ranking)** / **DISCLOSED (post-hoc $r$ frontier)** | All encoders (`OneHotEncoder`, `OrdinalEncoder`), MI estimators, and RF-MDI ranking models fit exclusively on `X_train`/`y_train`. However, highlighting `Raw-MI-5`, `Raw-MI-10`, and `Raw-RF-MDI-20` followed inspection of the test $r$-sweep; strictly training-only 3-fold stratified CV increases monotonically with $r$ (`94.07%` at $r=5$ to `95.84%` at $r=42$). Disclosed explicitly in Sec. III-B, IV-B, and V. |
| 2 | Identical partitions & baseline fairness | **PASS (partitions)** / **DISCLOSED (sparse vs. dense control)** | Every experiment uses the exact official UNSW-NB15 partitions (`175,341` train; `82,332` test; 42 raw fields). A critical fairness confounder was found and audited: default `ColumnTransformer(sparse_threshold=0.3)` renders 194-col baselines as sparse CSR (`63.24 s` fit) while `Raw-MI-5` becomes dense (`3.16 s` fit). Against a **dense** Baseline-194 control (`14.07 s` fit, identical trees), `Raw-MI-5` fit gain is `4.5×` (not `23×`), while full-batch (`-71.1%` E2E, `-65.3%` pure) and online (`-16.0%` E2E) inference speedups remain robust. |
| 3 | TOST methodology & $\pm 0.25$ pp margin | **RESOLVED & QUALIFIED** | Margin ($\pm 0.25$ pp) is anchored at $\approx 2.1\times$ independent test-set binomial SE (`0.117` pp at $N=82{,}332$). Dual-level audit separates across-seed TOST ($\text{df}=4$) from per-seed paired McNemar TOST: `MI-97` and `RF-MDI-97` pass **both** across-seed ($p=0.0030, 0.0008$; Holm $p \le 0.012$) and all 5/5 per-seed tests ($p \le 0.034$). **`Raw-MI-10` fails per-seed paired TOST at $\pm 0.25$ pp on 2/5 seeds** (`p=0.071, 0.343`) due to wider discordance (`~7,000` records) and passes all 5/5 seeds only at $\pm 0.50$ pp ($p \le 0.0021$); now accurately qualified in Table I & Sec. IV-B. |
| 4 | Full McNemar reporting (`n10, n01, p_exact`, direction) | **VERIFIED** | Complete 45-comparison table (9 model pairs $\times$ 5 seeds) audited below and synchronized with `Response_to_Reviewers.md`. |
| 5 | 30-round latency benchmark audit | **ISSUES IDENTIFIED & DISCLOSED** | Interleaving and warm-up passed within each stage, **but three defects were identified**: (a) `Pure` and `E2E` ran in separate 30-round blocks, causing `11/70` `E2E < Pure` inversions (including `Raw-MI-5` at `B=82,332`: `0.00172` vs. `0.00176`); coupled single-call audit confirms `0.00183 = 0.00006` Prep $+ 0.00177$ Pure; (b) original draft text overclaimed full `(n_jobs, B)` cross-product when `(-1, 16)` and `(1, 82332)` were omitted (text corrected in Sec. III-C); (c) `B=256 (n_jobs=1)` had high OS-load CV (`~45%`) and `B=1` E2E reflects Python/pandas `ColumnTransformer` overhead (`3–4 ms`). |
| 6 | Reconciliation of original vs. revised numbers | **PASS** | `87.09%` vs. `87.06%` (Baseline) and `87.93%` vs. `87.92%` (`Raw-MI-5`) are reconciled to exact seed-42 vs. 5-seed mean differences; `87.96%` (`PostOHE MI k=5`) vs. `87.93%` (`PreOHE Raw-MI-5`) is reconciled to feature column ordering inside RF split subsampling. |
| 7 | Explicit `Raw-MI-5` recall & ROC-AUC trade-off | **PASS** | Reported prominently in Abstract, Table I, Sec. IV-B, Limitations, and Conclusion (`96.84%` vs. `98.58%` recall; `0.9705` vs. `0.9791` ROC-AUC). |
| 8 | Cross-check of tables, figures, citations, equations | **PASS** | All 5 tables, 4 figures, 17 citations, 11 labels/refs, and Eqs. (1)–(2) verified against CSVs/scripts; Eq. (2) margin overflow (`36.9 pt`) and Page-2 `OneHotEncoder` underfull spacing fixed. |
| 9 | Compiled PDF page count ($\le 6$ pages) | **PASS (6 pages)** | Compiled via Tectonic 0.15.0 to `paper/EffiNIDS.pdf`; visually inspected pages 1–6; **exact page count = 6**, zero Overfull `\hbox`, ~1.2 in margin remaining on Page 6 (sufficient for camera-ready author block). |
| 10 | Negative findings & non-overclaiming check | **PASS** | Retracted non-repeatable 3-run `15%` speedup for `MI-97`; reported training-CV monotonicity contradicting test-sweep `r=5` peak; reported `Raw-RF-MDI-20` seed-2024 instability; zero cross-network generalization claims. |

---

## Detailed Audit Findings (Points 1–10)

### 1. Leakage Audit & Post-Hoc Operating-Point Selection (Point 1)
* **Verified Zero Data Leakage in Fitting/Selection:** Line-by-line inspection of `src/effinids_utils.py`, `exp1_multiseed_mcnemar.py`, `exp2_k_sweep_raw_fields.py`, `exp2e_top_raw_multiseed.py`, `exp3_latency_benchmark.py`, and `exp4_conflict_and_compact_audit.py` confirms:
  * `id` and `attack_cat` are excluded before any transformation.
  * `OneHotEncoder(handle_unknown="ignore")` and `OrdinalEncoder` fit strictly on `X_train`.
  * `mutual_info_classif(..., n_neighbors=3)` and RF-MDI ranking forests fit strictly on `(X_train, y_train)`.
  * Random Forest hyperparameters (`n_estimators=200`, `criterion="gini"`, `max_features="sqrt"`) were fixed a priori and never tuned on test labels.
* **Identified & Disclosed Issue — Post-Hoc Selection of Compact $r$ Points:**
  * While $k=97$ (50% cut) was pre-specified, highlighting `Raw-MI-5`, `Raw-MI-10`, and `Raw-RF-MDI-20` in Tables I–III occurred after examining the test-set $r$-sweep (`exp2b_raw_field_sweep.csv`).
  * Independent training-only 3-fold stratified CV (`results/metrics/revision/audit_train_cv_r.csv`) yields monotonically increasing performance with $r$:
    * `r=5`: Acc `94.07 ± 0.11%`, Rec `96.14%`, F1 `95.66%`, FPR `10.36%`, AUC `0.9846`
    * `r=10`: Acc `94.43 ± 0.06%`, Rec `96.69%`, F1 `95.94%`, FPR `10.39%`, AUC `0.9867`
    * `r=15`: Acc `94.64 ± 0.02%`, Rec `97.12%`, F1 `96.10%`, FPR `10.66%`, AUC `0.9883`
    * `r=20`: Acc `94.70 ± 0.01%`, Rec `97.33%`, F1 `96.15%`, FPR `10.91%`, AUC `0.9886`
    * `r=30`: Acc `95.63 ± 0.06%`, Rec `97.80%`, F1 `96.82%`, FPR `9.00%`, AUC `0.9928`
    * `r=42`: Acc `95.84 ± 0.04%`, Rec `97.86%`, F1 `96.97%`, FPR `8.48%`, AUC `0.9935`
  * **Conclusion:** A strictly training-only CV selector would **not** select `r=5` for accuracy. Its test-set peak (`87.92%` vs. `87.06%`) arises from reduced sensitivity to UNSW-NB15's train-to-test distribution shift (train CV `95.84%` / `8.48%` FPR vs. test `87.09%` / `27.05%` FPR). This is now disclosed explicitly in Sec. III-B, Sec. IV-B, and Sec. V.

### 2. Partition Identicality & Sparse-vs.-Dense Baseline Fairness Control (Point 2)
* **Partitions:** All scripts load identical cached official UNSW-NB15 splits (`175,341` train: `56,000` normal / `119,341` attack; `82,332` test: `37,000` normal / `45,332` attack).
* **Identified & Audited Fairness Confounder (`audit_dense_fairness.csv`):**
  * Scikit-learn's default `ColumnTransformer(sparse_threshold=0.3)` outputs sparse CSR for 194-col and 97-col models (because 133 `proto` indicators push sparsity > 0.3), but dense NumPy arrays for `Raw-MI-5`, `Raw-MI-10`, and `Raw-RF-MDI-20`.
  * Controlled seed-42 fairness comparison forcing `Baseline-194` and `MI-97` to dense (`sparse_output=False`, coupled single-call timing `E2E = Prep + Pure`, 15 interleaved rounds):

| Model (Seed 42) | Acc (%) | Tree Nodes | Fit (s) | B=82,332 Pure (ms/rec) | B=82,332 E2E (ms/rec) | B=1 (1 thr) Pure / E2E (ms/rec) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline-194 (Sparse CSR) | 87.0913 | 2,834,664 | 63.24 | 0.00415 ± 0.00021 | 0.00582 ± 0.00042 | 12.17 / 16.38 |
| Baseline-194 (Dense NP) | 87.0913 | 2,834,664 | 14.07 | 0.00510 ± 0.00038 | 0.00633 ± 0.00043 | 11.26 / 14.46 |
| MI-97 (Dense NP) | 87.1472 | 2,639,912 | 8.21 | 0.00325 ± 0.00034 (-36.3%) | 0.00515 ± 0.00051 (-18.7%) | 10.91 / 14.02 (-3.0%) |
| Raw-MI-5 (Dense NP) | 87.9646 | 1,289,746 | 3.16 | 0.00177 ± 0.00039 (-65.3%) | 0.00183 ± 0.00040 (-71.1%) | 10.98 / 12.15 (-16.0%) |

  * **Key Audit Takeaway:** (i) Most of the `23×` fit speedup over default sparse Baseline was sparse-CSR trainer overhead; true fit gain vs. dense Baseline is **`4.5×`** (`3.16 s` vs. `14.07 s`; `1.4×` total including `6.75 s` MI ranking). (ii) Conversely, `Raw-MI-5`'s full-batch inference speedup is **even larger** against dense Baseline (`-71.1%` E2E, `-65.3%` pure), and online `B=1` E2E remains **`-16.0%`** faster (`12.15` vs. `14.46 ms`, via preprocessing reduction from `3.20` to `1.16 ms`). (iii) Dense `MI-97` beats dense `Baseline-194` by `-18.7%` E2E (`-36.3%` pure), showing that post-OHE `MI-97` speedup depends on dense vs. sparse memory layout. All three facts are now stated in Sec. IV-C and Table II/III notes.

### 3. TOST Equivalence Audit (Point 3)
* **Margin Justification ($\pm 0.25$ pp):** Anchored at $\approx 2.1\times$ the independent test-set binomial SE ($\sqrt{0.8706 \times 0.1294 / 82332} = 0.1170$ pp, or ~206 of 82,332 records). Now stated explicitly in Sec. III-C.
* **Statistical Power, Normality & Multiplicity:** With $n=5$ seeds ($\text{df}=4$), across-seed TOST tests random-seed variance only (Shapiro–Wilk $p \in [0.137, 0.917]$ does not reject normality, though power is low at $n=5$). Holm–Bonferroni across the 5 candidate-vs.-baseline comparisons preserves significance for `RF-MDI-97` ($p_{\text{Holm}}=0.0041$), `MI-97` ($p_{\text{Holm}}=0.0119$), and seed-level `Raw-MI-10` ($p_{\text{Holm}}=0.0156$).
* **Dual-Level Variance Discrepancy Caught & Fixed (`Raw-MI-10`):**
  * `MI-97` and `RF-MDI-97` pass **both** across-seed TOST ($p=0.0030, 0.0008$) and **all 5/5** per-seed paired McNemar TOSTs ($p \le 0.034$) at $\pm 0.25$ pp.
  * `Raw-MI-10` passes across-seed TOST ($p=0.0052$) **but fails per-seed paired TOST at $\pm 0.25$ pp on 2/5 seeds** (`Seed 456: p=0.0705`, `Seed 2024: p=0.3428`) because high prediction discordance (`n_disc ~ 7,000`) widens its test-set paired SE to `0.102%` (passing all 5/5 seeds at $\pm 0.50$ pp, $p \le 0.0021$). Manuscript Table I and Sec. IV-B now state this distinction explicitly.

### 4. Complete Paired McNemar Results (`n10`, `n01`, Exact $p$, Direction) (Point 4)
*(Convention: `n10` = Reference correct & Candidate wrong; `n01` = Reference wrong & Candidate correct; $\Delta = (n_{01}-n_{10})/82{,}332$; exact two-sided binomial $p$-value.)*

| Comparison (Candidate vs. Reference) | Seed | `n10` | `n01` | $\Delta$Acc (pp) | 95% Paired CI (pp) | Exact $p$ | Per-Seed TOST ($\pm 0.25$ pp) | Direction |
|---|---:|---:|---:|---:|---|---:|---:|---|
| MI-97 vs. Baseline | 42 | 620 | 666 | +0.0559 | [-0.0295, +0.1412] | 0.2095 | 4.16e-6 | Cand > Base |
| MI-97 vs. Baseline | 123 | 636 | 635 | -0.0012 | [-0.0861, +0.0837] | 1.0000 | 4.59e-9 | Cand < Base |
| MI-97 vs. Baseline | 456 | 643 | 649 | +0.0073 | [-0.0783, +0.0929] | 0.8894 | 1.35e-8 | Cand > Base |
| MI-97 vs. Baseline | 789 | 626 | 730 | +0.1263 | [+0.0387, +0.2140] | 0.00514 | 0.00284 | Cand > Base |
| MI-97 vs. Baseline | 2024 | 576 | 716 | +0.1700 | [+0.0845, +0.2556] | 0.000109 | 0.03350 | Cand > Base |
| RF-MDI-97 vs. Baseline | 42 | 596 | 681 | +0.1032 | [+0.0182, +0.1883] | 0.01871 | 0.00036 | Cand > Base |
| RF-MDI-97 vs. Baseline | 123 | 567 | 627 | +0.0729 | [-0.0094, +0.1551] | 0.08769 | 1.22e-5 | Cand > Base |
| RF-MDI-97 vs. Baseline | 456 | 603 | 648 | +0.0547 | [-0.0295, +0.1389] | 0.2135 | 2.72e-6 | Cand > Base |
| RF-MDI-97 vs. Baseline | 789 | 630 | 711 | +0.0984 | [+0.0112, +0.1856] | 0.02888 | 0.00033 | Cand > Base |
| RF-MDI-97 vs. Baseline | 2024 | 562 | 703 | +0.1713 | [+0.0866, +0.2559] | 8.15e-5 | 0.03416 | Cand > Base |
| RF-MDI-97 vs. MI-97 | 42 | 571 | 610 | +0.0474 | [-0.0344, +0.1292] | 0.2688 | 6.03e-7 | RF > MI |
| RF-MDI-97 vs. MI-97 | 123 | 571 | 632 | +0.0741 | [-0.0085, +0.1567] | 0.08361 | 1.49e-5 | RF > MI |
| RF-MDI-97 vs. MI-97 | 456 | 602 | 641 | +0.0474 | [-0.0366, +0.1313] | 0.2811 | 1.11e-6 | RF > MI |
| RF-MDI-97 vs. MI-97 | 789 | 612 | 589 | -0.0279 | [-0.1104, +0.0546] | 0.5256 | 6.61e-8 | RF < MI |
| RF-MDI-97 vs. MI-97 | 2024 | 602 | 603 | +0.0012 | [-0.0814, +0.0839] | 1.0000 | 1.81e-9 | RF > MI |
| Raw-MI-5 vs. Baseline | 42 | 3377 | 4065 | +0.8356 | [+0.6304, +1.0409] | 1.60e-15 | 1.000 | Cand > Base |
| Raw-MI-5 vs. Baseline | 123 | 3356 | 4004 | +0.7871 | [+0.5829, +0.9912] | 4.47e-14 | 1.000 | Cand > Base |
| Raw-MI-5 vs. Baseline | 456 | 3343 | 4071 | +0.8842 | [+0.6793, +1.0891] | 2.92e-17 | 1.000 | Cand > Base |
| Raw-MI-5 vs. Baseline | 789 | 3358 | 4073 | +0.8684 | [+0.6633, +1.0736] | 1.14e-16 | 1.000 | Cand > Base |
| Raw-MI-5 vs. Baseline | 2024 | 3308 | 4061 | +0.9146 | [+0.7103, +1.1188] | 1.82e-18 | 1.000 | Cand > Base |
| Raw-MI-10 vs. Baseline | 42 | 3512 | 3545 | +0.0401 | [-0.1599, +0.2401] | 0.7033 | 0.01983 | Cand > Base |
| Raw-MI-10 vs. Baseline | 123 | 3548 | 3539 | -0.0109 | [-0.2113, +0.1895] | 0.9243 | 0.00969 | Cand < Base |
| Raw-MI-10 vs. Baseline | 456 | 3440 | 3523 | +0.1008 | [-0.0978, +0.2995] | 0.3258 | 0.07051 | Cand > Base |
| Raw-MI-10 vs. Baseline | 789 | 3480 | 3543 | +0.0765 | [-0.1230, +0.2760] | 0.4594 | 0.04416 | Cand > Base |
| Raw-MI-10 vs. Baseline | 2024 | 3408 | 3580 | +0.2089 | [+0.0099, +0.4079] | 0.04079 | 0.34285 | Cand > Base |
| Raw-RF-MDI-20 vs. Baseline | 42 | 1592 | 1543 | -0.0595 | [-0.1928, +0.0738] | 0.3913 | 0.00255 | Cand < Base |
| Raw-RF-MDI-20 vs. Baseline | 123 | 1666 | 1768 | +0.1239 | [-0.0156, +0.2634] | 0.08478 | 0.03821 | Cand > Base |
| Raw-RF-MDI-20 vs. Baseline | 456 | 1620 | 1520 | -0.1215 | [-0.2549, +0.0119] | 0.07726 | 0.02947 | Cand < Base |
| Raw-RF-MDI-20 vs. Baseline | 789 | 1697 | 1743 | +0.0559 | [-0.0838, +0.1955] | 0.4429 | 0.00321 | Cand > Base |
| Raw-RF-MDI-20 vs. Baseline | 2024 | 2063 | 1528 | -0.6498 | [-0.7924, -0.5072] | 4.36e-19 | 1.000 | Cand < Base |
| Raw-RF-MDI-15 vs. Baseline | 42 | 2475 | 1792 | -0.8296 | [-0.9850, -0.6742] | 1.28e-25 | 1.000 | Cand < Base |
| Raw-RF-MDI-15 vs. Baseline | 123 | 2594 | 1729 | -1.0506 | [-1.2070, -0.8943] | 1.07e-39 | 1.000 | Cand < Base |
| Raw-RF-MDI-15 vs. Baseline | 456 | 2277 | 1596 | -0.8271 | [-0.9752, -0.6791] | 6.31e-28 | 1.000 | Cand < Base |
| Raw-RF-MDI-15 vs. Baseline | 789 | 2583 | 1752 | -1.0093 | [-1.1659, -0.8527] | 1.19e-36 | 1.000 | Cand < Base |
| Raw-RF-MDI-15 vs. Baseline | 2024 | 2498 | 1682 | -0.9911 | [-1.1449, -0.8373] | 1.18e-36 | 1.000 | Cand < Base |
| Raw-MI-15 vs. Baseline | 42 | 3040 | 2843 | -0.2393 | [-0.4219, -0.0567] | 0.01060 | 0.45417 | Cand < Base |
| Raw-MI-15 vs. Baseline | 123 | 3101 | 2864 | -0.2879 | [-0.4717, -0.1040] | 0.00224 | 0.65675 | Cand < Base |
| Raw-MI-15 vs. Baseline | 456 | 3000 | 2834 | -0.2016 | [-0.3834, -0.0198] | 0.03075 | 0.30102 | Cand < Base |
| Raw-MI-15 vs. Baseline | 789 | 3031 | 2873 | -0.1919 | [-0.3748, -0.0090] | 0.04102 | 0.26681 | Cand < Base |
| Raw-MI-15 vs. Baseline | 2024 | 2984 | 2882 | -0.1239 | [-0.3062, +0.0584] | 0.18726 | 0.08760 | Cand < Base |
| Raw-MI-20 vs. Baseline | 42 | 2972 | 2520 | -0.5490 | [-0.7254, -0.3726] | 1.14e-9 | 0.99955 | Cand < Base |
| Raw-MI-20 vs. Baseline | 123 | 2988 | 2536 | -0.5490 | [-0.7259, -0.3721] | 1.27e-9 | 0.99954 | Cand < Base |
| Raw-MI-20 vs. Baseline | 456 | 2903 | 2442 | -0.5599 | [-0.7339, -0.3859] | 3.06e-10 | 0.99976 | Cand < Base |
| Raw-MI-20 vs. Baseline | 789 | 2933 | 2569 | -0.4421 | [-0.6187, -0.2656] | 9.81e-7 | 0.98352 | Cand < Base |
| Raw-MI-20 vs. Baseline | 2024 | 2896 | 2576 | -0.3887 | [-0.5647, -0.2126] | 1.61e-5 | 0.93865 | Cand < Base |
| Raw-MI-30 (CV 0.5pp) vs. Baseline | 42 | 925 | 911 | -0.0170 | [-0.1190, +0.0850] | 0.7616 | 3.79e-6 | Cand < Base |
| Raw-MI-30 (CV 0.5pp) vs. Baseline | 123 | 955 | 900 | -0.0668 | [-0.1693, +0.0357] | 0.2099 | 0.00023 | Cand < Base |
| Raw-MI-30 (CV 0.5pp) vs. Baseline | 456 | 1000 | 889 | -0.1348 | [-0.2383, -0.0314] | 0.01136 | 0.01456 | Cand < Base |
| Raw-MI-30 (CV 0.5pp) vs. Baseline | 789 | 943 | 955 | +0.0146 | [-0.0891, +0.1183] | 0.8007 | 4.31e-6 | Cand > Base |
| Raw-MI-30 (CV 0.5pp) vs. Baseline | 2024 | 918 | 931 | +0.0158 | [-0.0866, +0.1182] | 0.7802 | 3.66e-6 | Cand > Base |
| Raw-MI-35 (CV Red.) vs. Baseline | 42 | 838 | 564 | -0.3328 | [-0.4219, -0.2437] | 2.59e-13 | 0.96571 | Cand < Base |
| Raw-MI-35 (CV Red.) vs. Baseline | 123 | 841 | 594 | -0.3000 | [-0.3902, -0.2098] | 7.53e-11 | 0.86150 | Cand < Base |
| Raw-MI-35 (CV Red.) vs. Baseline | 456 | 839 | 590 | -0.3024 | [-0.3924, -0.2125] | 4.81e-11 | 0.87334 | Cand < Base |
| Raw-MI-35 (CV Red.) vs. Baseline | 789 | 810 | 632 | -0.2162 | [-0.3066, -0.1258] | 3.06e-6 | 0.23179 | Cand < Base |
| Raw-MI-35 (CV Red.) vs. Baseline | 2024 | 828 | 590 | -0.2891 | [-0.3787, -0.1995] | 2.82e-10 | 0.80359 | Cand < Base |

*(Note: Seed-42 sweep CSVs `exp2a_encoded_k_sweep.csv` and `exp2b_raw_field_sweep.csv` log `Acc_Diff_vs_Base` and exact McNemar $p$-values for each sweep point—e.g., Random Control at $k=97$: $\Delta=-0.96$ pp, $p=1.31 \times 10^{-37}$, Random $<$ Baseline—without persisting raw `n10`/`n01` columns for non-primary sweep points. `Raw_MI_20_CV` in `exp5_cv_selected_mcnemar.csv` reproduces `Raw_MI_20` bit-for-bit across all 5 seeds.)*

### 5. 30-Round Latency Benchmark Audit (Point 5)
* **Strengths Verified:** Every `(n_jobs, B, stage)` regime warmed up all 7 models before timing, used deterministic identical batch indices across models, and randomized model order across 30 rounds (`exp3_latency_benchmark.py`), eliminating sequential drift between models within a stage.
* **Three Unresolved/Disclosed Measurement Nuances Identified:**
  1. **Uncoupled `Pure` vs. `E2E` Stage Blocks (`11/70` `E2E < Pure` reversals):** Because `pure_predict` ran all 30 interleaved rounds before `end_to_end` ran its 30 rounds, OS clock/boost drift between blocks caused `E2E < Pure` in 11 cells—notably all 7 models at `(n_jobs=-1, B=256)` and `Raw-MI-5` at `(n_jobs=-1, B=82,332)` (`0.00172` vs. `0.00176 ms/rec`). **Verified via coupled single-call audit (`audit_dense_fairness.csv`):** measuring `t0 -> transform -> t1 -> predict -> t2` inside the same call yields `E2E = 0.00183 = 0.00006 Prep + 0.00177 Pure`, guaranteeing `E2E >= Pure` and confirming `-71.1%` vs. dense Baseline. Disclosed explicitly in Table III's footnote; full 30-round coupled re-benchmark across all 10 regimes remains an optional future refinement.
  2. **Regime Coverage Precision (Fixed in Sec. III-C):** `exp3_latency_benchmark.py` ran `n_jobs=1` over $B \in \{1, 16, 64, 256, 1024\}$ and `n_jobs=-1` over $B \in \{1, 64, 256, 1024, 82{,}332\}$ (omitting `(-1, 16)` and `(1, 82332)`). Earlier manuscript text implied the full $2 \times 6$ cross-product; corrected in Sec. III-C.
  3. **OS Background Variance & Python Serving Overhead:** `(n_jobs=1, B=256)` exhibited high CV (~45%) and `(n_jobs=-1, B=1, Raw-MI-5)` had one OS spike (`SD = 16.05 ms`, median `39.75 ms`). Furthermore, `B=1` E2E timing (`12.4–16.1 ms`) includes ~`1.2–4.2 ms` of scikit-learn/pandas 1-row `DataFrame` dispatch overhead, not compiled C++/ONNX production serving (explicitly noted in Sec. IV-C & V).

### 6. Reconciliation of Original vs. Revised Results (Point 6)
* **Baseline `87.09%` vs. `87.06%`:** Original submission reported **seed 42 only** (`87.0913%`, bit-for-bit reproduced in `exp1_multiseed_per_seed.csv`). Revised Table I reports the **5-seed mean ± SD** (`87.0609 ± 0.0499%` across seeds `{42, 123, 456, 789, 2024}`).
* **MI-97 (`87.15%` vs. `87.13%`) & RF-MDI-97 (`87.19%` vs. `87.16%`):** Exact same seed-42 (`87.1472%`, `87.1945%`) vs. 5-seed mean (`87.1326%`, `87.1610%`) reconciliation.
* **Early `Raw-MI-5` `87.93%` vs. `87.92%` (and `PostOHE MI k=5` `87.96%`):**
  * Seed 42 `Raw-MI-5` (`exp2b_raw_field_sweep.csv`, columns in dataset order `[sttl, dttl, sbytes, dbytes, ct_state_ttl]`): `87.9269%` → **`87.93%`**.
  * 5-seed mean `Raw-MI-5` (`exp2e_top_raw_multiseed.csv`): `87.9189 ± 0.0303%` → **`87.92 ± 0.03%`**.
  * Seed 42 `PostOHE MI k=5` (`exp2a_encoded_k_sweep.csv`) and `audit_fairness_and_cv.py` `Raw-MI-5` (columns in MI-rank order `[sbytes, sttl, dbytes, ct_state_ttl, dttl]`): `87.9646%` (`1,289,746` nodes) — the `+0.038 pp` difference vs. `87.9269%` (`1,291,200` nodes) is purely column-ordering sensitivity in scikit-learn's `max_features="sqrt"` feature subsampling at each tree split.
* **Original `15.0%` (`0.438 s` vs. `0.516 s`) vs. Revised `-2.1%` (`0.471 s` vs. `0.481 s`) for MI-97:** Original used 3 sequential runs (including `OneHotEncoder.transform()`) with no variance; 30 randomized interleaved rounds show the post-OHE sparse speedup is not statistically significant ($p=0.30$).

### 7–10. Recall/AUC Trade-off, Cross-Checks, 6-Page PDF Verification & Open Items
* **Point 7 (Recall & ROC-AUC Trade-off):** Explicitly quantified for `Raw-MI-5` in Abstract, Table I, Sec. IV-B, Limitations, and Conclusion (`Recall: 96.84% vs. 98.58%`, `-1.74 pp`; `ROC-AUC: 0.9705 vs. 0.9791`, `-0.0086`).
* **Point 8 (Cross-Checks):** All 5 tables, 4 figures, 17 BibTeX entries, 11 `\label`/`\ref` pairs, and Eqs. (1)–(2) match underlying CSVs/scripts with zero missing references or citation errors.
* **Point 9 (Compiled PDF Verification):** `paper/EffiNIDS.pdf` compiled cleanly via Tectonic 0.15.0 (**6 pages exact**, zero Overfull `\hbox`, visually verified page-by-page). Note: author block remains commented out for double-blind submission; ~1.2 in of free vertical margin on Page 6 ensures uncommenting the 4-author block for camera-ready still stays $\le 6$ pages (final camera-ready compilation on Overleaf `pdflatex` with IEEE Times Roman fonts will be even slightly shorter).
* **Point 10 (Post-Audit Camera-Ready Remediation & Remaining Open Items):**
  * **Resolved in Camera-Ready Pass (see `paper/Camera_Ready_Change_Log.md`):** (a) Strictly nested 3-fold training-only CV (`exp5_train_cv_confirmatory.py`, fold-internal MI) and independent 5-seed held-out test evaluation of CV-selected `r ∈ {20, 30, 35}` added to Table I & Sec. IV-A, sharply separating confirmatory vs. exploratory results; (b) Coupled single-call 30-round interleaved benchmark (`exp3b_coupled_latency_benchmark.py`, 9 models × 11 regimes = 2,970 runs, **0 inversions**) replaced uncoupled Table III/Fig. 3 while preserving original `exp3_*` CSVs untouched; (c) `±0.25 pp` TOST margin explicitly scoped as benchmark-specific (not a universal NIDS standard) and accuracy-only; (d) Switched to A4 `IEEEtran` (`210.00 × 297.00 mm`), unblinded 4-author camera-ready block with corresponding author, added truthful AI usage disclosure, and verified exact **6 pages**, `230.57 KiB`, `0/40` unembedded fonts, zero Type 3 fonts.
  * **Remaining Open Items (Require Author Action):** (1) Confirm accurate AI disclosure wording against ICEEICT 2027's published "non-intellectual only" webpage phrasing with Publication/Program Chairs; (2) Compile Overleaf `pdflatex` PDF, insert official ICEEICT 2027 `\IEEEpubid` copyright string, validate on **IEEE PDF eXpress**, and submit **IEEE eCF**; (3) Verify CMT author metadata/order and corresponding author designation; (4) Disclosed scientific scope limitations (single RF family, UNSW-NB15 only, binary task, high default-threshold FPR).
