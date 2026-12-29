# Comprehensive End-to-End Revision & Evolution Report — EffiNIDS (ICEEICT 2027, Paper ID 3073)

**Report Date:** 2026-12-28  
**Original Submission Analyzed:** `EffiNIDS: A Computation-Aware Evaluation of Feature Selection for Network Intrusion Detection` (6-page double-blind IEEE submission, Paper ID 3073)  
**Final Camera-Ready Paper Analyzed:** `paper/EffiNIDS.tex` & `paper/EffiNIDS.pdf` (6-page A4 unblinded IEEE conference manuscript, `230.57 KiB`)  
**Hardware Platform (Identical Across Original & All Revised Runs):** Windows 11 (64-bit), AMD Ryzen 5 5600G (6 cores / 12 threads @ 3.90 GHz), 16 GB DDR4, Python 3.14.6 (`.venv`), `scikit-learn 1.9.1`, `scipy 1.18.1`, `pandas 3.1.0`.

---

## Part 1: Detailed Analysis of the Previously Submitted Paper

### 1.1 Structural & Scope Profile of the Original Submission
The initial 6-page double-blind ICEEICT 2027 submission evaluated binary intrusion detection on the official UNSW-NB15 partitions (`175,341` training records: `56,000` normal / `119,341` attack; `82,332` test records: `37,000` normal / `45,332` attack; 42 raw predictors = 39 numerical + 3 nominal categoricals `proto`, `service`, `state` expanded via `OneHotEncoder` into `194` sparse columns).

It compared **only three single-seed (`random_state=42`) Random Forest models** (`200` trees, Gini, `max_features="sqrt"`):
1. **Baseline RF (`194` encoded features):** Acc `87.09%`, Prec `81.71%`, Rec `98.63%`, Attack F1 `89.38%`, Macro-F1 `86.46%`, FPR `27.05%`, `Train+Sel = 61.28 s`, median full-batch inference `0.516 s` (`0.00626 ms/rec`).
2. **MI Selection (`97` encoded features, 50% post-OHE cut):** Acc `87.15%`, Prec `81.82%`, Rec `98.55%`, Attack F1 `89.41%`, Macro-F1 `86.53%`, FPR `26.82%`, `Train+Sel = 75.26 s` (`+22.8%`), median full-batch inference `0.438 s` (`0.00532 ms/rec`, reported as `-15.0%`).
3. **RF Importance / MDI (`97` encoded features, 50% post-OHE cut):** Acc `87.19%`, Prec `81.88%`, Rec `98.56%`, Attack F1 `89.45%`, Macro-F1 `86.58%`, FPR `26.73%`, `Train+Sel = 124.76 s` (`+103.6%`), median full-batch inference `0.474 s` (`0.00576 ms/rec`, reported as `-8.0%`).

It also included:
* **Feature overlap analysis (Sec. IV-C, Fig. 4):** 71/97 overlap (`73.2%`); both selectors retained all 39/39 numerical features and 58/155 categorical indicators, dropping 97 rare indicators (e.g., `proto_isis`, `proto_xns-idp`, `proto_iso-ip`, `proto_hmp`).
* **Exact-pattern overlap & conflict audit (Sec. IV-D–E, Tables III–IV):** Split 82,332 test rows into 8,541 *Seen* (`10.37%`) and 73,791 *Unseen* (`89.63%`), and further split *Seen* into 8,015 *Seen-Consistent* (`100.00%` Acc) and 526 *Seen-Conflicting* (`9.13%–9.51%` Acc, `>91%` FPR).
* **Contextual comparison (Sec. IV-F, Table V):** Four prior UNSW-NB15 studies (`[4], [6], [12], [13]`) with 14 total references on Page 6.

### 1.2 Seven Core Weaknesses Identified in the Original Submission
1. **Narrow Empirical Novelty (One Cutoff Only, Zero Raw-Field Removal):** Only a single post-OHE cutoff (`194 -> 97`) was evaluated. Because both MI and RF-MDI retained all 39 numericals plus indicators from all 3 categoricals (`proto`, `service`, `state`), **zero of the 42 raw network-flow fields were eliminated**, undermining the paper's "computation-aware" thesis.
2. **Single Seed, No Variance, No Paired Statistical Tests:** Accuracy differences (`+0.06 pp` for MI-97; `+0.10 pp` for RF-MDI-97) came from `random_state=42` alone—smaller than the independent binomial standard error (`0.117 pp` at `N=82,332`)—with zero multi-seed replication, zero McNemar tests, zero confidence intervals, zero equivalence tests (TOST), and no random-selection control.
3. **Unreliable 3-Run Median Full-Batch Latency Without Variance or Online Regimes:** The headline **`-15.0%` speedup** (`0.438 s` vs. `0.516 s`) came from the median of just **3 sequential full-batch runs** (`B = 82,332`, `n_jobs = -1`) with no standard deviation, no warm-up isolation, no paired statistical test, no decomposition of preprocessing (`OneHotEncoder.transform()`) vs. pure classifier `.predict()`, and zero measurement of single-record (`B = 1`) or micro-batch (`B = 16–1024`) online detection latency.
4. **Undisclosed Sparse-vs.-Dense Container Overhead:** Default `ColumnTransformer(sparse_threshold=0.3)` produced sparse CSR matrices for 194- and 97-column pipelines without checking how dense array layout (`sparse_output=False`) changes training and inference costs.
5. **Internal Contradiction Between Section IV-D and Section V (Conclusion):** Section IV-D explicitly cautioned that unmatched exact-pattern strata *"do not, by themselves, demonstrate generalization to novel traffic environments,"* yet Section V contradicted it by claiming *"Diagnostic analyses established that the compact models generalize effectively across 73,791 previously unencountered traffic patterns"* and promoted MI-97 *"For real-time intrusion detection... achieving a 15.0% speedup"* without qualifying it as a full-batch measurement.
6. **Visual & Formatting Defects:**
   * Original **Fig. 2** (Page 3) had severe text collisions: the percentage labels (`87.09% 87.15% 87.19%`, `89.38% 89.41% 89.45%`, `86.46% 86.53% 86.58%`) overlapped horizontally across bars, and the legend box covered the top of the `Macro-F1` bar labels!
   * Original **Table II** lumped feature selection and final model fit into a single `Train+Sel (s)` column with no variance and no tree-node complexity metric.
   * Original submission used US Letter (`\documentclass[conference]{IEEEtran}`) rather than ICEEICT's required **A4** paper size (`210 × 297 mm`), and omitted ROC-AUC entirely.
7. **Incomplete Conflict Root-Cause Breakdown:** The original paper reported `526` conflicting records (`9.51%` Acc, `91.42%` FPR) without explaining *why* combined Seen FPR (`31.11%`) exceeded Unseen FPR (`26.88%`) or breaking down cross-split vs. within-train vs. within-test label flips.

---

## Part 2: Reviewer Feedback Mapping (ICEEICT 2027 Reviews)

| Reviewer | Exact Criticism | Root Gap in Original Paper | How Fully Addressed in Revised Paper |
|---|---|---|---|
| **Reviewer #1** | *"Limited empirical novelty. Shows how much time an existing detector can save by cutting 194 to 97... cut prediction time by 15%, while accuracy stayed almost the same (87.09% vs. 87.15%)."* | Single post-OHE cut (`194 -> 97`), zero raw-field elimination, and an unverified 3-run `15.0%` speedup claim. | Expanded into a two-track computation-aware systems study exposing (1) the **post-OHE pruning pitfall** (`k >= 60` keeps 42/42 raw fields; sparse `MI-97` gives **no** speedup over 30 coupled rounds—original `15%` retracted), (2) **confirmatory nested training-CV** vs. **pre-OHE raw-field frontier** (`proto` removal triggers a sparse-to-dense cliff; exploratory `Raw-MI-5` drops 37/42 raw fields and cuts E2E latency `-21.5%` at `B=1` and `-68.6%` at `B=82,332`), and (3) **online vs. batch scaling & dense-layout controls** (`>2,000×` gap between batch-amortized and online `B=1`, plus `3.1×–3.6×` 12-thread penalty at `B=1`). |
| **Reviewer #4 (Pt. 1)** | *"Accuracy differences in Table I are smaller than their standard error and come from a single seed. A McNemar test on paired predictions and several seeds are needed even for an equivalence claim."* | Single seed (`42`), no SD, no paired McNemar, no equivalence test. | Replicated across **5 seeds** (`{42, 123, 456, 789, 2024}`); added exact two-sided **McNemar tests** (`n10`, `n01`, exact `p`, direction across all 55 model-seed pairs), paired across-seed `t`-tests, and dual-level **TOST** (across-seed & per-seed paired) at a benchmark-specific `±0.25 pp` accuracy margin (`MI-97`, `RF-MDI-97`, and CV-selected `Raw-MI-30` pass both levels; `Raw-MI-10` limitation explicitly noted). |
| **Reviewer #4 (Pt. 2)** | *"Only one reduction level is tested, and both selectors keep all numerical features. A sweep over k that removes raw fields is needed for the computation-aware framing."* | Only `k=97` tested; all 39 numericals and 3 categoricals kept. | Added **Track A post-OHE sweep** (`k ∈ {5, 10, 15, 20, 30, 39, 60, 97, 194}` + Random Control + active raw-field count `r(k)`), **Track B pre-OHE raw-field sweep** (`r ∈ {5, 10, 15, 20, 25, 30, 35, 42}` via Direct Raw MI and Grouped RF-MDI), AND **strictly nested training-only 3-fold CV** (`exp5`) independently evaluated across 5 seeds. |
| **Reviewer #4 (Pt. 3)** | *"Inference saving is the median of three runs with no variance. Report mean and SD over more repetitions, and per-record latency at realistic batch sizes, including single-record and small-batch settings typical of online detection."* | 3 sequential full-batch runs, median only, no variance, no `B=1` or micro-batch measurements. | Replaced with **coupled single-call (`Prep + Pure = E2E`, 0 inversions across 2,970 runs) 30-round randomized interleaved benchmarking** reporting `mean ± SD` (`ms/rec`) and paired `t`-tests across 9 models (including dense controls) and 11 regimes (`n_jobs=1`: `B=1..1024`; `n_jobs=-1`: `B=1..82,332`). |
| **Reviewer #4 (Pt. 4)** | *"Conclusion states models generalize effectively to unseen patterns, which Sec. IV-D explicitly does not claim. Align the two, and describe the 15.0% saving as a batch-level inference result."* | Contradictory overclaim in Sec. V and unqualified "real-time 15.0%" claim. | Removed *"generalize effectively"* everywhere; aligned Sec. V verbatim with Sec. IV-E (*"describing benchmark overlap rather than cross-network generalization"*); retracted non-repeatable 3-run `15.0%` claim and explicitly separated online (`B=1`), micro-batch (`B=16–1024`), and full-batch (`B=82,332`) latency results. |

---

## Part 3: Complete Inventory of Everything Currently Present in the Workspace

### 3.1 Codebase & Reproducible Pipeline (`src/` & `scripts/`)
* [`src/effinids_utils.py`](file:///d:/UNSW-NB15-Research/src/effinids_utils.py) — Single source of truth for cached official UNSW-NB15 loading (`dataset/processed/*.pkl`), leakage-free `ColumnTransformer` factory, encoded-to-raw feature mapping (`count_active_raw_features`), standardized RF factory, full metrics (`evaluate_predictions` including ROC-AUC/PR-AUC), paired McNemar & TOST (`mcnemar_paired_analysis`), and forest node counting (`total_tree_nodes`).
* [`scripts/exp1_multiseed_mcnemar.py`](file:///d:/UNSW-NB15-Research/scripts/exp1_multiseed_mcnemar.py) — 5-seed replication of Baseline-194, MI-97, RF-MDI-97 + decomposed Prep/Sel/Fit times + exact McNemar + dual TOST.
* [`scripts/exp2_k_sweep_raw_fields.py`](file:///d:/UNSW-NB15-Research/scripts/exp2_k_sweep_raw_fields.py) — Post-OHE $k$-sweep (`MI`, `RF-MDI`, `Random Control`), Pre-OHE $r$-sweep (`Direct Raw MI`, `Grouped RF-MDI`), raw predictor ranking export, and 5-seed validation of `r=15, 20`.
* [`scripts/exp2e_top_raw_multiseed.py`](file:///d:/UNSW-NB15-Research/scripts/exp2e_top_raw_multiseed.py) — 5-seed replication & paired McNemar/TOST for compact frontier models (`Raw-MI-5`, `Raw-MI-10`, `Raw-RF-MDI-20`).
* [`scripts/exp3_latency_benchmark.py`](file:///d:/UNSW-NB15-Research/scripts/exp3_latency_benchmark.py) — Initial 30-round randomized interleaved benchmark across 7 models & 10 regimes (preserved untouched for full audit trail).
* [`scripts/exp3b_coupled_latency_benchmark.py`](file:///d:/UNSW-NB15-Research/scripts/exp3b_coupled_latency_benchmark.py) — **Final coupled single-call (`Prep + Pure = E2E`, 0 inversions)** 30-round interleaved benchmark across **9 models** (adding `Baseline_194_Dense` and `MI_97_Dense`) and **11 symmetric regimes** (`2,970` measurements).
* [`scripts/exp4_conflict_and_compact_audit.py`](file:///d:/UNSW-NB15-Research/scripts/exp4_conflict_and_compact_audit.py) — Root-cause decomposition of the 526 conflicting test rows (cross-split vs. within-train vs. within-test) plus exact-pattern stratum metrics for `Raw-MI-5`, `Raw-MI-10`, and `Raw-RF-MDI-20`.
* [`scripts/audit_fairness_and_cv.py`](file:///d:/UNSW-NB15-Research/scripts/audit_fairness_and_cv.py) — Independent audit control testing Sparse CSR vs. Dense NumPy Baseline-194 / MI-97 / Raw-MI-5 and preliminary training-only 3-fold CV.
* [`scripts/exp5_train_cv_confirmatory.py`](file:///d:/UNSW-NB15-Research/scripts/exp5_train_cv_confirmatory.py) — **Strictly leakage-free nested 3-fold training CV** (fold-internal Direct Raw MI ranking) over `r ∈ {5, 10, 15, 20, 25, 30, 35, 42}` plus independent 5-seed held-out test confirmation of CV-selected `r ∈ {20, 30, 35}` with full McNemar & TOST.
* [`scripts/generate_paper_figures.py`](file:///d:/UNSW-NB15-Research/scripts/generate_paper_figures.py) — Generates all publication-grade vector PDF + 300-DPI PNG figures directly from the verified CSVs.

### 3.2 Preserved & New Experimental CSVs (`results/metrics/` — 23 CSV files total)
* **7 Original Submission CSVs (100% untouched):** `baseline_results.csv`, `mutual_information_results.csv`, `random_forest_importance_results.csv`, `mutual_information_feature_ranking.csv`, `random_forest_feature_ranking.csv`, `robustness_seen_unseen_results.csv`, `pattern_consistency_results.csv`.
* **16 Revision, Audit & Camera-Ready CSVs (`results/metrics/revision/`):**
  * `exp1_multiseed_per_seed.csv`, `exp1_multiseed_summary.csv`, `exp1_mcnemar_per_seed.csv`, `exp1_seed_paired_summary.csv`
  * `exp2a_encoded_k_sweep.csv`, `exp2b_raw_field_sweep.csv`, `exp2c_raw_rankings.csv`, `exp2d_compact_multiseed.csv`, `exp2d_compact_mcnemar.csv`, `exp2e_top_raw_multiseed.csv`, `exp2e_top_raw_mcnemar.csv`
  * `exp3_latency_summary.csv`, `exp3_latency_raw_runs.csv` *(preserved original uncoupled runs)*
  * `exp3b_coupled_latency_summary.csv`, `exp3b_coupled_latency_raw_runs.csv` *(final coupled single-call benchmark)*
  * `exp4_compact_pattern_audit.csv`
  * `audit_dense_fairness.csv`, `audit_train_cv_r.csv`
  * `exp5_nested_train_cv_folds.csv`, `exp5_nested_train_cv_summary.csv`, `exp5_cv_selected_multiseed.csv`, `exp5_cv_selected_mcnemar.csv`, `exp5_cv_selected_summary.csv`

### 3.3 Final Manuscript, Figures & Governance Documents (`paper/`)
* **LaTeX & Compiled PDF:** `paper/EffiNIDS.tex`, `paper/EffiNIDS_standalone.tex`, `paper/references.bib` (17 cited entries in IEEE standard abbreviated format), `paper/EffiNIDS.pdf` (**6 pages exact, A4 `210.00 × 297.00 mm`, `230.57 KiB`, 40/40 embedded fonts, zero Type 3 fonts, zero Overfull `\hbox`**), and byte-for-byte synced Overleaf bundle `paper/EffiNIDS_IEEE_Paper_Package/` + `paper/EffiNIDS_IEEE_Paper_Package.zip` (`1,562,679 bytes`).
* **Figures (`paper/figures/` & synced inside package):** `pipeline.{pdf,png}` (Fig. 1), `k_sweep_frontier.{pdf,png}` (Fig. 2), `latency_batch_scaling.{pdf,png}` (Fig. 3), `feature_importance.{pdf,png}` (Fig. 4), plus fixed backup `comparison_bar.{pdf,png}`.
* **Companion Governance Docs:** `paper/Response_to_Reviewers.md`, `paper/Research_Integrity_Audit_Report.md`, `paper/Camera_Ready_Change_Log.md`, and this report `paper/Detailed_Revision_Evolution_Report.md`.

---

## Part 4: Step-by-Step Chronological Process Log (What Was Done, How, Why, and What Was Achieved)

### Phase 0 — Verification, Baseline Reproduction & Leakage-Free Infrastructure
* **What was done:** Confirmed that the uploaded ICEEICT 2027 PDF matched the local repository (`d:\UNSW-NB15-Research`), read the Reviewer #1 and #4 PDFs, created `src/effinids_utils.py`, and cached the official Excel datasets (`dataset/raw/*.xlsx`) to fast local pickles (`dataset/processed/unsw_nb15_{train,test}.pkl`).
* **How & Verification:** Verified `175,341` train rows, `82,332` test rows, `42` predictors (`39` numerical, `3` categorical), and reproduced all three saved seed-42 `.joblib` models **bit-for-bit** (`87.0913%`, `87.1472%`, `87.1945%`).
* **Achieved:** Zero-drift experimental foundation eliminating repeated multi-minute Excel parsing while guaranteeing exact parity with the original submission.

### Phase 1 — Multi-Seed Replication, Exact McNemar & Dual TOST (`exp1`)
* **What was done:** Executed `scripts/exp1_multiseed_mcnemar.py` across 5 seeds (`{42, 123, 456, 789, 2024}`) for Baseline-194, MI-97, and RF-MDI-97, decomposing training cost into `Prep`, `Selection`, and `Final Fit` and adding ROC-AUC/PR-AUC and forest node counts.
* **How:** For each seed, fitted `ColumnTransformer`, MI (`n_neighbors=3`), and RF-MDI ranking forest strictly on `(X_train, y_train)`, trained final 200-tree RFs, and ran exact two-sided binomial McNemar tests, paired across-seed `t`-tests, and TOST at `±0.10`, `±0.25`, and `±0.50 pp`.
* **Achieved:**
  * Established 5-seed distributions: Baseline `87.06 ± 0.05%` (F1 `89.35 ± 0.04%`, FPR `27.05 ± 0.07%`, AUC `0.9791`), MI-97 `87.13 ± 0.03%` (`Δ = +0.072 pp`, `p = 0.099`, McNemar significant on 2/5 seeds), RF-MDI-97 `87.16 ± 0.03%` (`Δ = +0.100 pp`, `p = 0.0073`, McNemar significant on 3/5 seeds).
  * Proved statistical accuracy equivalence within `±0.25 pp` on **both** across-seed TOST (`p = 0.0030` and `0.0008`; Holm-adjusted `p <= 0.012`) **and** all 5/5 per-seed paired TOSTs (`p <= 0.034`), with MI-97 vs. RF-MDI-97 equivalent within `±0.10 pp` (`p = 0.0087`).
  * Exposed that post-OHE halving barely shrinks tree complexity (`2.84M -> 2.64M` nodes, `-6.9%`) and keeps RF fit time nearly unchanged (`72.3 s -> 70.6–73.5 s`), adding `+8.1 s` (MI) and `+73.5 s` (RF-MDI) total overhead.

### Phase 2 — Post-OHE $k$-Sweep, Pre-OHE Raw-Field Sweep & Compact 5-Seed Evaluation (`exp2` & `exp2e`)
* **What was done:** Executed `scripts/exp2_k_sweep_raw_fields.py` and `scripts/exp2e_top_raw_multiseed.py`.
* **How:**
  * **Track A (Post-OHE):** Swept `k ∈ {5, 10, 15, 20, 30, 39, 60, 97, 194}` for MI, RF-MDI, and a Random Control, tracking active raw fields `r(k)` via `count_active_raw_features`.
  * **Track B (Pre-OHE):** Ranked all 42 raw fields *before* OHE using Direct Raw MI (with training `OrdinalEncoder` for categoricals marked discrete) and Grouped RF-MDI (summing OHE column importances per raw field), sweeping `r ∈ {5, 10, 15, 20, 25, 30, 35, 42}` and refitting a clean `ColumnTransformer` on only the retained `r` fields (skipping OHE completely when zero categoricals remain).
  * Replicated compact frontier points (`Raw-MI-5`, `Raw-MI-10`, `Raw-RF-MDI-20`, plus `Raw-MI-15/20` and `Raw-RF-MDI-15`) across all 5 seeds.
* **Achieved:**
  * **Discovery 1 (Post-OHE Pruning Pitfall):** Both MI and RF-MDI keep **42/42 raw fields at `k = 97` and `k = 60`**, dropping raw fields only at `k <= 39`, while far beating Random Control (`57.42%` at `k=5`; `86.13%` at `k=97`, McNemar `p = 1.3 × 10^-37`).
  * **Discovery 2 (Sparse-to-Dense Cliff at `r = 20 -> 25`):** When `proto` (133 OHE columns) enters above `r = 20`, columns jump from `20–28` dense to `165` sparse CSR, nearly doubling full-batch E2E latency (`198 -> 388 ms`).
  * **Discovery 3 (Compact Frontier Trade-Offs):** `Raw-MI-5` (`sbytes`, `sttl`, `dbytes`, `ct_state_ttl`, `dttl`) achieves `100%` feature stability across all 5 seeds, cuts raw inputs by `88.1%` (37/42 dropped), cuts forest size by `54.5%` (`1.29M` nodes), reaches `87.92 ± 0.03%` test Acc (`+0.86 pp`, McNemar `p <= 4.5 × 10^-14` on 5/5 seeds), `89.82%` F1, and `23.01%` FPR (`-4.04 pp`), while explicitly trading attack recall (`96.84%` vs. `98.58%`, `-1.74 pp`) and ROC-AUC (`0.9705` vs. `0.9791`, `-0.0086`). `Raw-RF-MDI-20` showed cross-seed instability (`86.93 ± 0.35%`) when `ct_dst_src_ltm` dropped to rank 21 on seed 2024 (`p = 4.4 × 10^-19`).

### Phase 3 — First 30-Round Interleaved Latency Benchmark (`exp3`) & Conflict Root-Cause Audit (`exp4`)
* **What was done:** Rewrote sequential latency timing (after observing Windows OS scheduling spikes when models ran back-to-back) into `scripts/exp3_latency_benchmark.py` (30 post-warmup randomized interleaved rounds across 7 models and 10 `(n_jobs, B)` regimes), and ran `scripts/exp4_conflict_and_compact_audit.py`.
* **Achieved:**
  * **Retracted the original `15.0%` post-OHE speedup claim:** Over 30 interleaved rounds at full batch, sparse `MI-97` (`-2.1%`, `p = 0.30`) and `RF-MDI-97` (`-0.5%`, `p = 0.73`) had no statistically significant speedup, proving the original 3-run `15.0%` result was noise.
  * **Revealed online vs. batch gap & threading penalty:** Single-record serving (`B = 1`, 1 thread) is `>2,000×` slower per record than batch-amortized full-batch serving, and 12-thread dispatch slows `B = 1` by `~3×`.
  * **Explained the 526 conflicting rows (`exp4`):** Decomposed them into `292` pure cross-split flips (179 patterns), `228` within-training conflicts (98 patterns), and `6` within-test conflicts (2 patterns), with `95.2%` of conflicting test rows labeled Normal (`501/526`) vs. `73.8%` Attack in training (`587/795`)—explaining why deterministic majority prediction drives `>91%` FPR on conflicts and pushes combined Seen FPR (`31.11%`) above Unseen FPR (`26.88%`).

### Phase 4 — Independent Research-Integrity Audit (`audit_fairness_and_cv.py`)
* **What was done:** Conducted a strict 10-point independent audit of every script, CSV, statistical test, equation, and manuscript claim.
* **Four Critical Issues Uncovered by the Audit (Never Hidden):**
  1. **Post-Hoc Selection Bias in `Raw-MI-5/10` & `Raw-RF-MDI-20`:** Preliminary training-only 3-fold CV (`audit_train_cv_r.csv`) increased monotonically from `94.07%` (`r=5`) to `95.84%` (`r=42`), proving `r=5` would not be chosen by training CV alone.
  2. **Sparse-CSR vs. Dense Baseline Fairness Confounder (`audit_dense_fairness.csv`):** Forcing `Baseline-194` to dense (`sparse_output=False`) produced **bit-for-bit identical trees** (`87.0913%`, `2.835M` nodes) while cutting training fit time `4.5×` (`63.24 s -> 14.07 s`), proving that `Raw-MI-5`'s true fit speedup over an optimized dense baseline is `4.5×` (not `23×`), while dense `MI-97` beats dense `Baseline-194` at full batch due to narrower dense row stride.
  3. **Dual-Level TOST Nuance for `Raw-MI-10`:** Although `Raw-MI-10` passed across-seed TOST (`p = 0.0052`) at `±0.25 pp`, it **failed per-seed paired McNemar TOST on 2/5 seeds** (`p = 0.0705, 0.3428`) due to ~7,000 discordant predictions, passing all 5/5 only at `±0.50 pp` (`p <= 0.0021`), while also shifting recall by `-1.87 pp` and FPR by `-2.47 pp`.
  4. **Uncoupled `Pure` vs. `E2E` Stage Blocks in `exp3`:** Running 30 `Pure` rounds before 30 `E2E` rounds caused `11/70` `E2E < Pure` inversions (e.g., `Raw-MI-5` at `B=82,332`: `0.00172` E2E vs. `0.00176` Pure) and left `(-1, 16)` omitted from the symmetric grid.

### Phase 5 — Confirmatory Nested Training-CV Evaluation (`exp5`)
* **What was done:** Built and ran `scripts/exp5_train_cv_confirmatory.py` to resolve Audit Issue #1 completely without touching any prior CSVs.
* **How:** Ran strictly nested 3-fold stratified CV inside `X_train` only, **re-estimating Direct Raw MI strictly inside each training fold** (eliminating even minor fold-ranking leakage), applied 4 pre-specified selection rules *before* touching `X_test`, and independently evaluated all selected reduced subsets (`r ∈ {20, 30, 35}`) across all 5 seeds on `X_test` with full exact McNemar & TOST.
* **Achieved:**
  * Confirmed strictly nested CV picks `r = 42` unconstrained (`95.84%`), `r = 35` best reduced (`95.76%` CV → `86.77 ± 0.05%` test), **`r = 30`** smallest within `0.50 pp` of CV max (`95.63%` CV → **`87.02 ± 0.05%` test, `98.64%` Rec, `0.9792` AUC, passing both across-seed `p=0.0009` and 5/5 per-seed TOST at `±0.25 pp`**), and `r = 20` best `proto`-free dense (`94.70%` CV → `86.56 ± 0.03%` test, `97.35%` Rec, `0.9739` AUC), while ranking `r = 5` **lowest** (`94.07%`).
  * Enabled clean, unambiguous separation in Table I and prose between **Confirmatory** evaluations (`k=97` and nested CV `r*`) and **Exploratory** test-sweep frontier models (`Raw-MI-5`, `Raw-MI-10`, `Raw-RF-MDI-20`).

### Phase 6 — Coupled Single-Call 30-Round Latency Benchmark (`exp3b`)
* **What was done:** Built and ran `scripts/exp3b_coupled_latency_benchmark.py` on an idle CPU, preserving `exp3_*` untouched while writing `exp3b_coupled_latency_{summary,raw_runs}.csv`.
* **How:** Measured `t0 -> transform/slice -> t1 -> predict -> t2` inside every single call across **9 models** (all 7 original + `Baseline_194_Dense` + `MI_97_Dense`) and **11 symmetric regimes** (`n_jobs=1`: `B ∈ {1, 16, 64, 256, 1024}`; `n_jobs=-1`: `B ∈ {1, 16, 64, 256, 1024, 82332}`), shuffling all 9 models in every round and running paired `t`-tests against both sparse and dense baselines.
* **Achieved:**
  * **Zero `E2E < Pure` inversions across all 2,970 measurements (`0 / 2,970`).**
  * Confirmed sparse `MI-97` (`+4.7%`) and `RF-MDI-97` (`+2.6%`) give zero speedup over sparse Baseline at full batch (`0.00588 ms/rec`), whereas dense `Baseline-194` runs `+12.0%` slower at 82k (`0.00658`) where dense `MI-97` restores locality (`-22.7%` vs. dense, `-13.5%` vs. sparse, `p <= 10^-7`) yet still gives zero online speedup at `B=1` (`+0.8%`, `p=0.67`).
  * Confirmed `Raw-MI-5` achieves clean monotonic timings (`0.00005 Prep + 0.00180 Pure = 0.00185 ± 0.00027 ms/rec` at `82k`) and statistically significant savings over **both** sparse and dense baselines at every batch size: `-21.5%` (`-14.9%` dense) at `B=1`, `-24.2%` (`-18.6%`) at `B=16`, `-23.9%` (`-16.0%`) at `B=64`, `-39.8%` (`-27.6%`) at `B=256`, `-41.1%` (`-25.0%`) at `B=1024`, and `-68.6%` (`-71.9%` dense) at `B=82,332` (`p <= 3.5 × 10^-7`), while `PostOHE-MI-5` gives zero gain at `B=1` (`+0.7%`, `p=0.63`) and retains `138 ms` of OHE/CSR prep overhead at `82k`.

### Phase 7 — Publication Figures, Visual QA & Typographic Cleanup
* **What was done:** Replaced the cluttered/overlapping original Fig. 2 and redundant confusion-matrix figure with four high-information-density IEEE figures via `scripts/generate_paper_figures.py` and visually inspected every PNG and compiled PDF page via `read_file`.
* **Visual fixes caught & resolved during QA:** Eliminated legend overlap on the `+12.0%` dense-baseline bar `*` in Fig. 3(b) (`ylim` raised to `58`), moved `"Top-5 (Raw-MI-5)"` callout cleanly into right whitespace in Fig. 4(a), added high-contrast hatched violet styling for categorical `state` in Fig. 4(b), wrapped Eq. (2) into two lines to fix a `36.9 pt` Overfull `\hbox`, and fixed a 1-line stretched `OneHotEncoder` underfull warning.

### Phase 8 — Camera-Ready A4 IEEE Manuscript, Policy Disclosures & Local Preflight Validation
* **What was done:**
  * Switched template to ICEEICT's required **A4** size (`\documentclass[conference,a4paper]{IEEEtran}`) and standard IEEE abbreviated references in `paper/references.bib` (17 cited entries).
  * Restored the unblinded 4-author camera-ready block with Premier University CSE/EEE affiliations, emails, corresponding-author footnote (`S. I. Saif`), and commented `\IEEEpubid{...}` copyright placeholder.
  * Refined TOST language everywhere to clarify `±0.25 pp` is a **benchmark-specific, study-defined accuracy margin**, not a universally established practical threshold, and does not imply equivalence across recall, FPR, or ROC-AUC.
  * Added an accurate, honest **`Acknowledgment and AI Usage Disclosure`** section describing actual AI agent involvement in scripting, auditing, visualization, and drafting/editing without making an unsupported "non-intellectual only" claim.
  * Compiled `paper/EffiNIDS.pdf` via portable Tectonic 0.15.0, visually inspected all 6 pages, verified preflight compliance (**exact 6 pages**, **exact A4 `210.00 × 297.00 mm`**, **`230.57 KiB < 3 MB`**, **40/40 embedded fonts**, **zero Type 3 fonts**, **zero Overfull `\hbox`**, **17/17 citations & 11/11 labels resolved**), generated `EffiNIDS_standalone.tex`, synced `paper/EffiNIDS_IEEE_Paper_Package/` byte-for-byte, and rebuilt `paper/EffiNIDS_IEEE_Paper_Package.zip`.

---

## Part 5: Side-by-Side Comparison Matrix (Previous Submission vs. Final Camera-Ready)

| Dimension | Previous Submission (Original PDF) | Final Camera-Ready Paper (`EffiNIDS.pdf`) |
|---|---|---|
| **Paper Format & Size** | 6 pages, US Letter, blinded (no authors) | **6 pages exact, A4 (`210 × 297 mm`), `230.57 KiB`, unblinded 4-author block + corresponding author** |
| **Experimental Tracks** | Single track: post-OHE `194 -> 97` only | **Two tracks + Confirmatory/Exploratory split:** A priori post-OHE `k=97`, nested training-CV (`r* ∈ {20, 30, 35, 42}`), exploratory post-OHE sweep (`k=5..194` + Random Control), exploratory pre-OHE sweep (`r=5..42`) |
| **Raw Fields Removed** | **0 / 42** (`100%` of raw fields still required) | Confirmatory CV-30 removes **12/42**; Exploratory `Raw-MI-5` removes **37/42 (88.1%)** & all 3 categorical encoders |
| **Seeds & Statistical Rigor** | 1 seed (`42`), no SD, no McNemar, no TOST, no ROC-AUC | **5 seeds (`42..2024`), `mean ± SD`, 55 individual exact McNemar rows (`n10, n01, p_exact`, direction), paired `t`-tests, dual across-seed + per-seed TOST (explicitly scoped as benchmark-specific accuracy margin), ROC-AUC & PR-AUC** |
| **Baseline Accuracy / F1 / FPR** | `87.09%` / `89.38%` / `27.05%` (seed 42 only) | `87.06 ± 0.05%` / `89.35 ± 0.04%` / `27.05 ± 0.07%` (5-seed; seed 42 `87.09%` reconciled bit-for-bit) |
| **MI-97 / RF-MDI-97 Performance** | `87.15%` / `87.19%` (descriptive only) | `87.13 ± 0.03%` / `87.16 ± 0.03%` (pass both across-seed `p <= 0.0030` & 5/5 per-seed TOST at `±0.25 pp`) |
| **Confirmatory CV-Selected Result** | *None* | `Raw-MI-30 (CV 0.5pp)`: `87.02 ± 0.05%` Acc, `98.64%` Rec, `0.9792` AUC (passes both TOST levels); `Raw-MI-20 (CV Dense)`: `86.56%`; `Raw-MI-35`: `86.77%`; unconstrained CV picks `r=42` |
| **Exploratory Compact Frontier** | *None* | `Raw-MI-5`: `87.92 ± 0.03%` Acc, `89.82%` F1, `23.01%` FPR, explicitly reporting `-1.74 pp` recall (`96.84%`) & `-0.0086` AUC (`0.9705`) trade-off and non-CV-optimal exploratory status |
| **Training Cost Reporting** | Single run, lumped `Train+Sel` (`61.3 / 75.3 / 124.8 s`) | 5-seed decomposed `Prep / Sel / Fit / Total` + tree nodes (`2.84M -> 1.29M`) + dense Baseline control (`63.2 s -> 14.1 s` fit; true fit speedup `4.5×` vs. dense, `23×` vs. sparse) |
| **Inference Latency Protocol** | 3 sequential full-batch runs, median only, no variance, no `B=1` | **Coupled single-call (`Prep + Pure = E2E`, 0/2,970 inversions) 30-round interleaved benchmark** across 9 models (incl. dense controls) & 11 regimes (`B=1, 16, 64, 256, 1024, 82332`, 1 & 12 threads) |
| **Headline Speedup Claim** | `MI-97: -15.0%` ("real-time") | **Original `15.0%` retracted** (sparse `MI-97: +4.7%` at 82k; dense `MI-97: -22.7%` vs. dense at 82k, zero at `B=1`); `Raw-MI-5`: **`-21.5%` (`-14.9%` dense) at `B=1`**, **`-68.6%` (`-71.9%` dense) at `B=82,332`** |
| **Pattern & Conflict Audit** | Tables III–IV (`8,015 / 526 / 73,791`), no flip breakdown; Sec. V overclaimed *"generalize effectively"* | Root-cause flip breakdown (`292` cross-split / `228` in-train / `6` in-test; `95.2%` test Normal vs. `73.8%` train Attack), added `Raw-MI-5` strata (`88.66%` Unseen F1, `22.46%` FPR), and **Sec. V strictly aligned with Sec. IV-E** |
| **Figures & Visual Quality** | 4 figs (Fig. 2 had overlapping bar text & legend clash; Fig. 3 raw confusion matrices) | 4 crisp non-overlapping vector PDFs: Two-track Pipeline (Fig. 1), Post- vs. Pre-OHE Frontier (Fig. 2), Coupled Multi-Batch Scaling & Speedup (Fig. 3), Top-15 Raw Predictors (Fig. 4) |
| **References & Disclosures** | 14 references, no AI disclosure | **17 IEEE-abbreviated references** (added McNemar, Dietterich, Schuirmann) + **accurate AI usage disclosure** |

---

## Part 6: Remaining Unresolved Items (Author Action Required Before Submission)

1. **ICEEICT AI Policy Alignment Check:** ICEEICT's published webpage instructs authors acknowledging LLMs to state they were used *"solely for non-intellectual tasks."* Because AI agents genuinely assisted with coding, auditing, and drafting, our manuscript reports an **accurate disclosure** rather than an unsupported narrower claim. Authors must confirm acceptability with the ICEEICT 2027 Program/Publication Chairs before uploading.
2. **Overleaf `pdflatex` + IEEE PDF eXpress + IEEE eCF:** Local compilation used Tectonic 0.15.0 (XeTeX/Latin Modern). Authors must compile `paper/EffiNIDS_IEEE_Paper_Package.zip` on Overleaf (`pdflatex`, standard IEEE Times Roman fonts), insert the official ICEEICT 2027 `\IEEEpubid` copyright code when issued, validate the final PDF through **IEEE PDF eXpress**, and complete **IEEE eCF** in Microsoft CMT.
3. **CMT Author Verification & Submission Stage:** Verify author names, order, affiliations, emails, and corresponding author (`Sayeed Ibne Saif`) match CMT Paper #3073 verbatim, and confirm whether the upcoming upload is the unblinded camera-ready version (if still a double-blind revision round, re-comment lines 29–35 of `paper/EffiNIDS.tex`).
4. **Scientific Scope Limitations (Explicitly Disclosed in Sec. V):** Single dataset (UNSW-NB15), single classifier family (Random Forest), binary task only, Python/scikit-learn serving overhead, and uncalibrated default-threshold FPR (`23.0%–27.7%`).
