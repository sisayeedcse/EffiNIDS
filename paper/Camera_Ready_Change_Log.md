# Final Camera-Ready Change Log & Unresolved Items — EffiNIDS (ICEEICT 2027, Paper ID 3073)

**Date:** 2026-12-28  
**Final Manuscript:** `paper/EffiNIDS.tex`, `paper/EffiNIDS_standalone.tex`, compiled `paper/EffiNIDS.pdf` (**6 pages exact, A4 `210.00 × 297.00 mm`, `230.57 KiB`**), Overleaf bundle `paper/EffiNIDS_IEEE_Paper_Package.zip`.  
**Data-Preservation Guarantee:** All original submission CSVs (`results/metrics/*.csv`) and prior revision CSVs (`results/metrics/revision/exp1_*`, `exp2*`, `exp3_*`, `exp4_*`, `audit_*`) were **preserved completely untouched**. New experiments were written exclusively to new files (`exp3b_*`, `exp5_*`).

---

## Summary of Changes Made (Items 1–6)

### 1. Separation of Confirmatory vs. Exploratory Selection & Nested Training-CV Evaluation
* **New Script & Data (Zero Leakage):** Added `scripts/exp5_train_cv_confirmatory.py`, saving `exp5_nested_train_cv_folds.csv`, `exp5_nested_train_cv_summary.csv`, `exp5_cv_selected_multiseed.csv`, `exp5_cv_selected_mcnemar.csv`, and `exp5_cv_selected_summary.csv`.
* **Nested 3-Fold Training CV (Direct Raw MI re-estimated strictly inside each training fold):**
  * `r=5`: `94.07 ± 0.11%` (AUC `0.9846`) — **ranked lowest by training CV**
  * `r=10`: `94.43 ± 0.06%` (AUC `0.9867`)
  * `r=15`: `94.61 ± 0.06%` (AUC `0.9882`)
  * `r=20` (best `proto`-free dense subset): `94.70 ± 0.01%` (AUC `0.9886`)
  * `r=25` (`proto` enters, 164 cols): `94.67 ± 0.01%` (AUC `0.9888`)
  * `r=30` (smallest `r` within `0.50 pp` of CV max): `95.63 ± 0.06%` (AUC `0.9928`)
  * `r=35` (best reduced `r < 42`): `95.76 ± 0.09%` (AUC `0.9932`)
  * `r=42` (unconstrained CV max): `95.84 ± 0.04%` (AUC `0.9935`)
* **Independent 5-Seed Held-Out Test Results for CV-Selected Models (added to Table I & Sec. IV-A):**
  * `Raw-MI-35 (CV Best Reduced, 35/175)`: `86.77 ± 0.05%` Acc (`Δ = -0.29 pp`, `p=0.00012`), `98.58%` Rec, `89.14%` F1, `27.70%` FPR, `0.9773` AUC (fails `±0.25 pp` TOST).
  * `Raw-MI-30 (CV Within 0.50 pp, 30/170)`: `87.02 ± 0.05%` Acc (`Δ = -0.04 pp`, `p=0.258`), `98.64%` Rec, `89.33%` F1, `27.21%` FPR, `0.9792` AUC — **passes both across-seed TOST (`p=0.0009`) and 5/5 per-seed paired TOSTs at `±0.25 pp`**.
  * `Raw-MI-20 (CV Best Dense, 20/20)`: `86.56 ± 0.03%` Acc (`Δ = -0.50 pp`, `p=0.00014`), `97.35%` Rec, `88.86%` F1, `26.66%` FPR, `0.9739` AUC.
* **Manuscript Reframing:** Table I, Abstract, Sec. I, Sec. III-B, Sec. IV-A/B, Fig. 2 caption, Table V, and Sec. V explicitly partition **Confirmatory** evaluations (`k=97` and nested training-CV `r*`) from **Exploratory** test-sweep frontier models (`Raw-MI-5`, `Raw-MI-10`, `Raw-RF-MDI-20`), explicitly stating that `Raw-MI-5` must not be interpreted as an objectively optimal feature count based on the test set.

### 2. Coupled Single-Call 30-Round Interleaved Latency Benchmark (`exp3b`)
* **Original Results Preserved:** `exp3_latency_summary.csv` and `exp3_latency_raw_runs.csv` remain completely untouched.
* **New Coupled Benchmark:** Added `scripts/exp3b_coupled_latency_benchmark.py`, producing `exp3b_coupled_latency_summary.csv` and `exp3b_coupled_latency_raw_runs.csv` across **9 models** (original 7 + `Baseline_194_Dense` + `MI_97_Dense`) and **11 symmetric regimes** (`n_jobs=1`: `B ∈ {1, 16, 64, 256, 1024}`; `n_jobs=-1`: `B ∈ {1, 16, 64, 256, 1024, 82332}`).
* **Zero Inversions Guaranteed:** Inside every single call, monotonic timestamps `t0 <= t1 <= t2` measure `Prep = t1 - t0`, `Pure = t2 - t1`, and `E2E = Prep + Pure`, achieving **0 `E2E < Pure` inversions across all 2,970 measurements** (resolving the `11/70` uncoupled block inversions from `exp3`).
* **Documented Side-by-Side Changes (Full-Batch `B=82,332`, 12 threads, ms/rec):**

| Model | Old `exp3` E2E (ms/rec, Δ vs SpBase) | Old `exp3` Pure | New Coupled `exp3b` Prep + Pure = E2E (ms/rec) | New Δ vs Sparse / Dense Base |
|---|---:|---:|---:|---:|
| Baseline (42/194, CSR) | 0.00584 (0.0%) | 0.00438 | 0.00164 + 0.00423 = **0.00588 ± 0.00074** | 0.0% / -10.7%* |
| Baseline (42/194, Dense) | *(not in exp3)* | *(n/a)* | 0.00129 + 0.00529 = **0.00658 ± 0.00104** | +12.0%* / 0.0% |
| MI-97 (42/97, CSR) | 0.00572 (-2.1%) | 0.00435 | 0.00178 + 0.00438 = **0.00615 ± 0.00079** | +4.7% / -6.5% |
| MI-97 (42/97, Dense) | *(not in exp3)* | *(n/a)* | 0.00179 + 0.00329 = **0.00508 ± 0.00053** | -13.5%* / -22.7%* |
| RF-MDI-97 (42/97, CSR) | 0.00581 (-0.5%) | 0.00436 | 0.00175 + 0.00427 = **0.00603 ± 0.00060** | +2.6% / -8.4%* |
| PostOHE-MI-5 (5/5, CSR) | 0.00391 (-33.1%*) | 0.00251 | 0.00168 + 0.00237 = **0.00405 ± 0.00047** | -31.1%* / -38.5%* |
| Raw-RF-20 (20/28, Dense) | 0.00294 (-49.7%*) | 0.00262 | 0.00041 + 0.00266 = **0.00308 ± 0.00042** | -47.6%* / -53.2%* |
| Raw-MI-10 (10/10, Dense) | 0.00244 (-58.3%*) | 0.00229 | 0.00006 + 0.00239 = **0.00245 ± 0.00033** | -58.3%* / -62.8%* |
| Raw-MI-5 (5/5, Dense) | 0.00172 (-70.6%*) | 0.00176 *(inv)* | 0.00005 + 0.00180 = **0.00185 ± 0.00027** | **-68.6%* / -71.9%*** |

* **Online `B=1 (1 thr)` Changes (`exp3` -> `exp3b`):** Sparse Baseline `15.66 -> 15.65 ms/rec`; Dense Baseline `14.45 ms/rec`; `Raw-MI-5` `12.44 (-20.6%) -> 12.29 ms/rec` (`-21.5%` vs Sparse, `-14.9%` vs Dense, `p <= 1.4e-13`). Regenerated **Figure 3** (`latency_batch_scaling.{pdf,png}`) and updated **Table III** and **Sec. IV-C** to match `exp3b` verbatim.

### 3. Refined TOST Margin & Statistical Claim Framing
* Explicitly framed `±0.25 pp` in Abstract, Sec. III-C, Table I footnote, Sec. V Limitations, and Conclusion as a **study-defined, benchmark-specific accuracy margin** (anchored at `≈2.1×` UNSW-NB15's binomial SE of `0.117 pp`), **explicitly noting it is NOT a universally established practical NIDS threshold**.
* Explicitly clarified that passing accuracy TOST bounds aggregate accuracy on this fixed benchmark split only—not operational equivalence across recall, FPR, or ROC-AUC (explicitly citing `Raw-MI-10` as a counterexample where across-seed accuracy TOST passes while recall drops `-1.87 pp`, FPR drops `-2.47 pp`, and per-seed TOST fails on 2/5 seeds).
* Noted the low small-sample normality-test power of across-seed TOST (`df=4`).

### 4. Camera-Ready Author Block & Double-Blind vs. Camera-Ready Requirements
* Confirmed official ICEEICT (MIST) requirements: initial submission is double-blind; final **camera-ready submission must be unblinded**, formatted on **A4** paper, max **6 pages**, max **3 MB**, embedded non-Type-3 fonts, IEEE PDF eXpress validated, with IEEE eCF completed.
* Uncommented and formatted the IEEE conference author block in `paper/EffiNIDS.tex` with all four authors, CSE/EEE Premier University (Chattogram-4000, Bangladesh) affiliations, emails, and a clean corresponding-author footnote (`Corresponding author: S. I. Saif (sayeedibnesaif123@gmail.com).`). Added a commented `\IEEEpubid{...}` placeholder for the official ICEEICT 2027 copyright clearance string (without fabricating an ISBN).

### 5. Accurate AI Usage Disclosure
* Added `\section*{Acknowledgment and AI Usage Disclosure}` before References stating accurately that AI-assisted coding and research agents assisted with experimental protocol refinement, Python implementation of the multi-seed, CV, and latency scripts, statistical auditing, figure/table generation, and LaTeX drafting/editing, with all code executed locally on official UNSW-NB15 data, all metrics verified against CSV logs, and full author responsibility.
* **Deliberately avoided** making an unsupported or false claim that AI was used "only for non-intellectual assistance."

### 6. Final Template, Compilation & Preflight Validation
* Switched `\documentclass[conference]{IEEEtran}` → `\documentclass[conference,a4paper]{IEEEtran}` (matching ICEEICT's A4 mandate) and applied standard IEEE journal/conference abbreviations in `references.bib`.
* Compiled `paper/EffiNIDS.pdf` via Tectonic 0.15.0 and verified:
  * **Page count:** **6 pages exact** (strictly `≤ 6`).
  * **Dimensions:** **`210.00 × 297.00 mm` (`595.28 × 841.89 pt`) — exact A4**.
  * **File size:** **`230.57 KiB`** (strictly `< 3 MB`).
  * **Fonts:** **40/40 fonts embedded (`unembedded = 0`)**, **Type 3 fonts = `False`**.
  * **TeX / BibTeX integrity:** `0` Overfull `\hbox`, `17/17` cited keys resolved, `11/11` labels/refs resolved, all 6 pages visually inspected with balanced layout and zero figure/text overlaps.
* Synced `paper/EffiNIDS_standalone.tex`, `paper/EffiNIDS_IEEE_Paper_Package/`, and rebuilt `paper/EffiNIDS_IEEE_Paper_Package.zip`.

---

## Remaining Unresolved Items (Require Author Action Before Upload)

1. **ICEEICT AI Disclosure Policy Conflict (CRITICAL):** ICEEICT's published submission webpage specifies that if LLMs are acknowledged, authors should state they were used *"solely for non-intellectual tasks (such as language polishing or editing)."* Because AI agents in this project genuinely assisted with experimental scripting, statistical auditing, visualization, and drafting/editing, our manuscript includes an **accurate, truthful disclosure** rather than a false "non-intellectual only" claim. **Action required:** Confirm with the ICEEICT 2027 Publication/Program Chairs whether this transparent disclosure complies with conference and IEEE publication policy before camera-ready submission.
2. **IEEE PDF eXpress Online Validation & IEEE eCF (Cannot Be Executed Locally):** IEEE PDF eXpress requires the official ICEEICT 2027 Conference ID and author login credentials on the IEEE portal, and IEEE eCF requires the author's Microsoft CMT submission link. **Action required:** (a) Compile `EffiNIDS_IEEE_Paper_Package.zip` on Overleaf using `pdflatex` (standard IEEE Times Roman fonts—verify it remains `≤ 6` pages on A4, which it will since Times Roman is ~7% narrower than Tectonic's Latin Modern), (b) upload the LaTeX source or compiled PDF to **IEEE PDF eXpress** using ICEEICT 2027's Conference ID, and (c) complete the **IEEE Electronic Copyright Form (eCF)** in CMT.
3. **Official ICEEICT 2027 IEEE Copyright Notice String:** A commented placeholder `\IEEEpubid{...}` is included in `EffiNIDS.tex`. **Action required:** Uncomment and paste the exact copyright clearance notice code issued in the ICEEICT 2027 acceptance/camera-ready kit (if required by the conference before PDF eXpress conversion).
4. **Author Metadata & Submission-Stage Confirmation:** Confirm that (a) author names, spelling, order (`Sayeed Ibne Saif, Nazia Sultana Plabon, Md. Azmayen, Nusrath Saqi`), affiliations, and emails match Microsoft CMT Paper #3073 verbatim; (b) Sayeed Ibne Saif is the intended corresponding author; and (c) the next portal upload is indeed the **unblinded camera-ready** version (if uploading to a second double-blind review round instead, re-comment lines 29–35 of `EffiNIDS.tex`).
5. **Scientific Scope Limitations (Disclosed in Sec. V):** Single dataset (UNSW-NB15), single classifier family (Random Forest), binary-only classification, Python/scikit-learn serving overhead, and high default-threshold FPR (`23.0%–27.7%`).
