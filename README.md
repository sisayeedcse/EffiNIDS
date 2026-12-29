# EffiNIDS: A Computation-Aware Evaluation of Feature Selection for Network Intrusion Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dataset: UNSW-NB15](https://img.shields.io/badge/Dataset-UNSW--NB15-green.svg)](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
[![Paper: IEEEtran A4](https://img.shields.io/badge/Paper-IEEE%20Conference%20(6p%20A4)-orange.svg)](paper/EffiNIDS.pdf)

> **A leakage-controlled, multi-seed, computation-aware evaluation of post-OHE vs. pre-OHE feature selection for Random Forest Network Intrusion Detection on UNSW-NB15 — separating confirmatory evaluation from exploratory sweeps, and profiling coupled single-call inference latency from single-record online serving (`B = 1`) to full-batch throughput (`B = 82,332`).**

**Authors:** Sayeed Ibne Saif, Nazia Sultana Plabon, Md. Azmayen, and Nusrath Saqi  
**Affiliation:** Departments of CSE & EEE, Premier University, Chattogram-4000, Bangladesh  
**Manuscript:** [`paper/EffiNIDS.pdf`](paper/EffiNIDS.pdf) · [`paper/EffiNIDS.tex`](paper/EffiNIDS.tex) · Overleaf Package: [`paper/EffiNIDS_IEEE_Paper_Package.zip`](paper/EffiNIDS_IEEE_Paper_Package.zip) *(ICEEICT 2027, Paper ID 3073)*

---

## Overview & Motivation

Machine learning-based Network Intrusion Detection Systems (NIDS) operate under tight latency budgets, yet one-hot encoding (OHE) of nominal flow attributes (`proto`, `service`, `state`) inflates dimensionality from 42 raw predictors to **194 sparse columns** on UNSW-NB15. Prior NIDS feature-selection evaluations often overlook three practical systems questions:

1. **The Post-OHE Pruning Pitfall:** Does dropping encoded columns *after* one-hot encoding actually remove raw network-flow fields or categorical encoding overhead?
2. **Statistical Rigor & Selection Discipline:** Are tiny single-seed accuracy differences real or sampling noise, and how do strictly leakage-free **training-only CV** selections compare against **exploratory test-sweep** frontiers?
3. **Online vs. Full-Batch Serving Latency:** Do full-batch median speedups hold under 30 randomized interleaved rounds, dense-vs.-sparse memory-layout controls, and realistic online single-record (`B = 1`) or micro-batch (`B = 16–1024`) regimes?

![EffiNIDS Two-Track Workflow](paper/figures/pipeline.png)

### Key Empirical Findings

- **Post-OHE 50% pruning (`194 → 97`) keeps all 42/42 raw fields and yields zero sparse speedup:** Both `MI-97` (`87.13 ± 0.03%`) and `RF-MDI-97` (`87.16 ± 0.03%`) pass a study-defined, benchmark-specific `±0.25 pp` accuracy TOST against Baseline (`87.06 ± 0.05%`), yet retain all 42 raw fields (even at `k = 60`) and deliver **no sparse latency speedup** over 30 coupled interleaved rounds (`+4.7%` and `+2.6%` full-batch E2E; zero online gain at `B = 1`). Under dense controls (`sparse_output=False`), dense `MI-97` beats dense `Baseline-194` by **−22.7%** E2E (`−13.5%` vs. sparse) at full batch via cache locality, still with zero gain at `B = 1` (`+0.8%`). *(The earlier 3-run median `15.0%` speedup claim from the initial single-seed draft has been explicitly retracted.)*
- **Confirmatory Nested Training-CV (`exp5`):** Strictly nested 3-fold stratified CV inside `X_train` (with fold-internal Direct Raw MI) selects `r = 42` unconstrained (`95.84%` CV), **`r = 30`** as the smallest subset within `0.50 pp` of CV max (dropping 12 raw fields including `service` — reaching **`87.02 ± 0.05%`** test accuracy, **`98.64%`** recall, and **`0.9792`** ROC-AUC while passing both across-seed and 5/5 per-seed TOST at `±0.25 pp`), and `r = 20` as the best `proto`-free dense subset (`86.56%`, `0.9739` AUC). Training CV ranks `r = 5` lowest (`94.07%`).
- **Exploratory Pre-OHE Frontier (`exp2`, `exp2e`) & Sparse-to-Dense Cliff:** Dropping `proto` (133 OHE columns) at `r ≤ 20` removes sparse CSR matrices and halves full-batch latency. On the exploratory test-sweep frontier, **`Raw-MI-5`** (`sbytes`, `sttl`, `dbytes`, `ct_state_ttl`, `dttl`; 100% seed stability) drops **37/42 raw fields (88.1%)** and all 3 categorical encoders, shrinks forest size by **54.5%** (`1.29M` vs. `2.84M` nodes), speeds RF fitting **23×** vs. default sparse baseline (**4.5×** vs. dense `Baseline-194`), cuts coupled E2E latency across every batch size (**−21.5% / −14.9% dense at `B = 1`**; **−68.6% / −71.9% dense at `B = 82,332`**), and achieves **`87.92 ± 0.03%`** test accuracy and **`23.01%`** FPR — **explicitly trading attack recall (`96.84%` vs. `98.58%`, `−1.74 pp`) and ROC-AUC (`0.9705` vs. `0.9791`, `−0.0086`)**.
- **Online vs. Full-Batch Serving Gap (`exp3b`):** Batch-amortized latency (`0.00185–0.00658 ms/rec`) understates single-record online latency (`12.29–15.80 ms/rec` at `B = 1`, 1 thread) by **>2,000×**, and 12-thread dispatch slows `B = 1` by **3.1×–3.6×** (`44.5–49.9 ms/rec`), crossing over only near `B = 1024`.
- **Exact-Pattern Overlap & Conflict Audit (`exp4`):** Splits the 82,332 test records into **8,015 Seen-Consistent** (`9.73%`), **526 Seen-Conflicting** (`0.64%`: 292 cross-split flips, 228 within-train conflicts, 6 within-test conflicts; 95.2% labeled Normal in test vs. 73.8% Attack in training), and **73,791 Unseen** (`89.63%`, where reduced models retain `88.16%–88.66%` Attack F1).

---

## Dataset — Official UNSW-NB15 Partitions

| Property | Value |
|---|---|
| Source | UNSW Sydney Cyber Range Lab (official train/test splits) |
| Task | Binary classification: **Normal** (`0`) vs. **Attack** (`1`) |
| Excluded columns | `id` (identifier), `attack_cat` (multiclass target — excluded to prevent leakage) |
| Raw predictors | **42** (39 numerical + 3 nominal categorical: `proto`, `service`, `state`) |
| Full OHE dimensionality | **194** sparse CSR columns (`133 proto + 13 service + 9 state + 39 numerical`) |
| Training set | **175,341** records (56,000 Normal · 119,341 Attack — 68.1% attack prior) |
| Test set | **82,332** records (37,000 Normal · 45,332 Attack — 55.1% attack prior) |

---

## Experimental Results

All primary models use a leakage-controlled Random Forest (`n_estimators=200`, Gini, `max_features="sqrt"`) evaluated across **5 random seeds** (`{42, 123, 456, 789, 2024}`) with exact two-sided McNemar tests, paired across-seed *t*-tests, and dual-level TOST at a study-defined, benchmark-specific `±0.25 pp` accuracy margin (`≈2.1×` UNSW-NB15's test-set binomial SE of `0.117 pp` at `N = 82,332`; explicitly **not** a universally established operational NIDS threshold and bounding accuracy only).

### 1. Confirmatory vs. Exploratory Multi-Seed Performance (`exp1_*`, `exp2e_*`, `exp5_*`)

| Model (Raw / Enc) | Acc (%) | Recall (%) | Attack F1 (%) | FPR (%) | ROC-AUC | ΔAcc (pp) | McNemar (*p* < 0.05) | Across-Seed TOST (±0.25 pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Confirmatory — A Priori Post-OHE (`k = 97`)** | | | | | | | | |
| Baseline (42 / 194) | 87.06 ± 0.05 | 98.58 | 89.35 ± 0.04 | 27.05 ± 0.07 | 0.9791 | — | — | — |
| MI-97 (42 / 97) | 87.13 ± 0.03 | 98.58 | 89.40 ± 0.02 | 26.89 ± 0.08 | 0.9793 | +0.07 | 2/5 | **0.0030** (5/5 per-seed) |
| RF-MDI-97 (42 / 97) | 87.16 ± 0.03 | 98.58 | 89.42 ± 0.02 | 26.83 ± 0.10 | 0.9793 | +0.10* | 3/5 | **0.0008** (5/5 per-seed) |
| **Confirmatory — Nested Training-CV Pre-OHE Selection** | | | | | | | | |
| Raw-MI-35 (CV Best Reduced, 35 / 175) | 86.77 ± 0.05 | 98.58 | 89.14 ± 0.03 | 27.70 ± 0.12 | 0.9773 | −0.29* | 5/5 | 0.940 |
| **Raw-MI-30 (CV Within 0.50 pp, 30 / 170)** | 87.02 ± 0.05 | **98.64** | 89.33 ± 0.04 | 27.21 ± 0.12 | **0.9792** | −0.04 | 1/5 | **0.0009** (5/5 per-seed) |
| Raw-MI-20 (CV Best Dense, 20 / 20) | 86.56 ± 0.03 | 97.35 | 88.86 ± 0.02 | 26.66 ± 0.08 | 0.9739 | −0.50* | 5/5 | 0.999 |
| **Exploratory — Test-Sweep Compact Frontier** *(not CV-optimal)* | | | | | | | | |
| Raw-RF-20 (20 / 28) | 86.93 ± 0.35 | 97.84 | 89.18 ± 0.32 | 26.43 ± 0.13 | 0.9702 | −0.13 | 1/5 | 0.215 |
| Raw-MI-10 (10 / 10) | 87.14 ± 0.04 | 96.71 | 89.23 ± 0.03 | 24.58 ± 0.10 | 0.9691 | +0.08 | 1/5 | **0.0052**† |
| **Raw-MI-5 (5 / 5)** | **87.92 ± 0.03** | 96.84 | **89.82 ± 0.02** | **23.01 ± 0.11** | 0.9705 | **+0.86*** | **5/5** | 1.000 |

*\*Paired across-seed t-test p < 0.01. †`Raw-MI-10` passes across-seed accuracy TOST at ±0.25 pp (p = 0.0052) and 5/5 per-seed TOSTs at ±0.50 pp, but fails 2/5 per-seed TOSTs at ±0.25 pp while shifting recall −1.87 pp and FPR −2.47 pp.*

![Post-OHE vs. Pre-OHE Feature Reduction Frontier](paper/figures/k_sweep_frontier.png)

### 2. Decomposed Five-Seed Training Costs & Forest Size (`exp1_*`, `exp2e_*`, `audit_dense_fairness.csv`)

| Model (Raw / Enc) | Prep (s) | Selection (s) | RF Fit (s) | Total (s) | Tree Nodes |
|---|---:|---:|---:|---:|---:|
| Baseline (42 / 194, Sparse CSR) | 0.34 ± 0.12 | 0.00 | 72.33 ± 7.48 | 72.67 ± 7.58 | 2.84M |
| MI-97 (42 / 97, Sparse CSR) | 0.34 ± 0.12 | 9.78 ± 2.98 | 70.60 ± 2.66 | 80.72 ± 5.65 | 2.64M |
| RF-MDI-97 (42 / 97, Sparse CSR) | 0.34 ± 0.12 | 72.37 ± 7.48 | 73.50 ± 6.94 | 146.21 ± 12.37 | 2.64M |
| Raw-RF-20 (20 / 28, Dense) | 0.07 ± 0.05 | 72.33 ± 7.48 | 8.58 ± 2.63 | 80.98 ± 7.87 | 2.35M |
| Raw-MI-10 (10 / 10, Dense) | 0.01 ± 0.00 | 6.75 ± 1.48 | 5.61 ± 1.80 | 12.37 ± 2.66 | 2.56M |
| **Raw-MI-5 (5 / 5, Dense)** | **0.01 ± 0.00** | **6.75 ± 1.48** | **3.15 ± 0.96** | **9.90 ± 2.00** | **1.29M** |

> **Sparse vs. Dense Baseline Control:** Forcing `Baseline-194` to dense (`sparse_output=False`, seed 42) produces bit-for-bit identical trees (`2.835M` nodes, `87.0913%` acc) while cutting RF Fit from `63.2 s` to `14.1 s`. Thus `Raw-MI-5`'s net fit speedup over an optimized dense baseline is **4.5×** (`1.4×` total including MI ranking), rather than `23×`.

### 3. Coupled Single-Call 30-Round Interleaved Inference Latency (`exp3b_coupled_latency_summary.csv`)

Inside every interleaved call, monotonic timestamps `t0 ≤ t1 ≤ t2` measure `Prep = t1 − t0`, `Pure = t2 − t1`, and `E2E ≡ Prep + Pure` (**0 inversions across 2,970 measurements**). Values below are **E2E / Pure mean ± SD in ms/record**:

| Model (Raw/Enc, Fmt) | B=1 (1 thr) | B=16 (1 thr) | B=64 (1 thr) | B=1024 (1 thr) | B=82,332 (12 thr) | Full-Batch Δ (Sp / Dn) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (42/194, CSR) | 15.65±0.45 / 11.81±0.28 | 1.085±0.104 / 0.825±0.063 | 0.339±0.018 / 0.268±0.014 | 0.0806±0.0044 / 0.0723±0.0037 | 0.00588±0.00074 / 0.00423±0.00051 | — / −10.7%* |
| Baseline (42/194, Dense) | 14.45±0.89 / 11.39±0.44 | 1.011±0.121 / 0.807±0.101 | 0.307±0.023 / 0.247±0.019 | 0.0634±0.0044 / 0.0565±0.0039 | 0.00658±0.00104 / 0.00529±0.00090 | +12.0%* / — |
| MI-97 (42/97, CSR) | 15.80±0.67 / 11.86±0.40 | 1.111±0.147 / 0.846±0.112 | 0.339±0.024 / 0.266±0.017 | 0.0780±0.0038 / 0.0695±0.0031 | 0.00615±0.00079 / 0.00438±0.00068 | +4.7% / −6.5% |
| MI-97 (42/97, Dense) | 14.57±1.34 / 11.53±0.99 | 0.988±0.089 / 0.785±0.070 | 0.306±0.029 / 0.246±0.023 | 0.0611±0.0047 / 0.0538±0.0032 | 0.00508±0.00053 / 0.00329±0.00041 | −13.5%* / −22.7%* |
| RF-MDI-97 (42/97, CSR) | 15.79±0.65 / 11.85±0.45 | 1.081±0.098 / 0.825±0.066 | 0.346±0.034 / 0.271±0.024 | 0.0783±0.0040 / 0.0697±0.0033 | 0.00603±0.00060 / 0.00427±0.00048 | +2.6% / −8.4%* |
| PostOHE-MI-5 (5/5, CSR) | 15.75±1.13 / 11.82±0.79 | 1.077±0.138 / 0.813±0.098 | 0.325±0.036 / 0.252±0.027 | 0.0642±0.0023 / 0.0560±0.0018 | 0.00405±0.00047 / 0.00237±0.00034 | −31.1%* / −38.5%* |
| Raw-RF-20 (20/28, Dense) | 13.44±0.29 / 11.27±0.15 | 0.922±0.083 / 0.778±0.070 | 0.305±0.047 / 0.259±0.038 | 0.0541±0.0029 / 0.0502±0.0025 | 0.00308±0.00042 / 0.00266±0.00039 | −47.6%* / −53.2%* |
| Raw-MI-10 (10/10, Dense) | 12.52±0.87 / 11.37±0.76 | 0.838±0.025 / 0.761±0.020 | 0.272±0.031 / 0.250±0.029 | 0.0578±0.0036 / 0.0558±0.0034 | 0.00245±0.00033 / 0.00239±0.00032 | −58.3%* / −62.8%* |
| **Raw-MI-5 (5/5, Dense)** | **12.29±0.35 / 11.21±0.24** | **0.823±0.084 / 0.753±0.071** | **0.258±0.035 / 0.237±0.032** | **0.0475±0.0026 / 0.0458±0.0025** | **0.00185±0.00027 / 0.00180±0.00027** | **−68.6%* / −71.9%*** |

*\*Paired t-test p < 0.001. At B = 1 with 12 threads, E2E latency rises to 44.5–49.9 ms/rec across all models.*

![Coupled Single-Call Latency Scaling](paper/figures/latency_batch_scaling.png)

### 4. Top Raw Predictors & Exact-Pattern Conflict Audit (`exp2c_*`, `exp4_*`)

![Top 15 Raw Predictors by Direct MI and Grouped RF-MDI](paper/figures/feature_importance.png)

| Model | Stratum | Records | Acc (%) | Attack F1 (%) | FPR (%) |
|---|---|---:|---:|---:|---:|
| Baseline / MI-97 / RF-MDI-97 | Seen-Consistent | 8,015 | 100.00 | 100.00 | 0.00 |
| Raw-MI-5 (5/5) | Seen-Consistent | 8,015 | 99.26 | 99.58 | 5.87 |
| Baseline / MI-97 | Seen-Conflicting | 526 | 9.51 | 2.86 | 91.42 |
| RF-MDI-97 | Seen-Conflicting | 526 | 9.13 | 2.85 | 91.82 |
| Raw-MI-5 (5/5) | Seen-Conflicting | 526 | 12.36 | 9.43 | 91.82 |
| Baseline (42/194) | Unseen | 73,791 | 86.24 | 88.12 | 26.88 |
| MI-97 (42/97) | Unseen | 73,791 | 86.30 | 88.16 | 26.64 |
| RF-MDI-97 (42/97) | Unseen | 73,791 | 86.36 | 88.20 | 26.54 |
| **Raw-MI-5 (5/5)** | **Unseen** | **73,791** | **87.23** | **88.66** | **22.46** |

> *These strata describe exact 42-feature vector overlap within UNSW-NB15 rather than cross-network generalization. Of the 526 conflicting test rows (279 patterns), 292 flip across train/test splits, 228 conflict within training, and 6 conflict within test, with 95.2% labeled Normal in test vs. 73.8% Attack in training.*

---

## Repository Structure

```text
UNSW-NB15-Research/
├── reproduce_all.py                             # Single-command runner (--mode verify / figures / full, or --step <name>)
├── REPRODUCIBILITY.md                           # Step-by-step reproducibility & judge demonstration guide
├── src/
│   └── effinids_utils.py                        # Shared data loader, OHE preprocessor, RF factory, metrics, McNemar & TOST
├── scripts/
│   ├── exp1_multiseed_mcnemar.py                # 5-seed Baseline / MI-97 / RF-MDI-97 + decomposed timing + McNemar/TOST
│   ├── exp2_k_sweep_raw_fields.py               # Track A post-OHE k-sweep (+ Random Control) & Track B pre-OHE r-sweep
│   ├── exp2e_top_raw_multiseed.py               # 5-seed replication & McNemar/TOST for Raw-MI-5, Raw-MI-10, Raw-RF-MDI-20
│   ├── exp3_latency_benchmark.py                # Initial 30-round interleaved latency benchmark (preserved for audit trail)
│   ├── exp3b_coupled_latency_benchmark.py       # Final coupled single-call (Prep + Pure = E2E, 0 inversions) 9-model × 11-regime benchmark
│   ├── exp4_conflict_and_compact_audit.py       # Root-cause breakdown of 526 conflicting rows & compact-model stratum audit
│   ├── exp5_train_cv_confirmatory.py            # Leakage-free nested 3-fold training CV + independent 5-seed test confirmation
│   ├── audit_fairness_and_cv.py                 # Independent sparse-vs.-dense fairness & preliminary training-CV audit
│   ├── generate_paper_figures.py                # Generates all vector PDF & 300-DPI PNG figures directly from CSV logs
│   └── verify_paper_numbers.py                  # Verifies every manuscript table & zero-inversion assertion from CSVs
├── notebooks/
│   ├── 01_dataset_inspection.ipynb              # Original exploratory notebook (seed-42 baseline & initial metrics)
│   └── 02_EffiNIDS_Reproducibility_Walkthrough.ipynb  # Interactive walkthrough displaying tables, figures & live reruns
├── results/
│   ├── metrics/*.csv                            # 7 original submission CSVs (preserved untouched)
│   ├── metrics/revision/*.csv                   # 23 revision, audit, CV, McNemar/TOST, and coupled latency CSVs
│   └── logs/                                    # Timestamped execution & verification logs from reproduce_all.py
├── paper/
│   ├── EffiNIDS.tex                             # Main IEEEtran A4 LaTeX source (6 pages exact)
│   ├── EffiNIDS_standalone.tex                  # Self-contained LaTeX source with inlined bibliography
│   ├── EffiNIDS.pdf                             # Compiled 6-page A4 camera-ready PDF (230.57 KiB, all fonts embedded)
│   ├── references.bib                           # 17 IEEE-abbreviated bibliography entries
│   ├── figures/                                 # Publication PDF & PNG figures (pipeline, k_sweep_frontier, latency_batch_scaling, feature_importance)
│   ├── EffiNIDS_IEEE_Paper_Package/             # Complete synced Overleaf / IEEE submission directory
│   ├── EffiNIDS_IEEE_Paper_Package.zip          # Ready-to-upload Overleaf bundle
│   ├── Response_to_Reviewers.md                 # Point-by-point response to ICEEICT 2027 Reviewers #1 and #4
│   ├── Research_Integrity_Audit_Report.md       # Independent 10-point research-integrity audit & full 55-row McNemar table
│   ├── Camera_Ready_Change_Log.md               # Final camera-ready change log & pre-submission checklist
│   └── Detailed_Revision_Evolution_Report.md    # End-to-end chronological evolution report (original vs. camera-ready)
├── abstract/
│   └── EffiNIDS_Symposium2026.pdf               # Original 2026 Symposium abstract
├── dataset/
│   ├── raw/                                     # Place UNSW_NB15_{training,testing}-set.xlsx here (git-ignored)
│   └── processed/                               # Auto-generated local pickle cache (git-ignored)
├── requirements.txt
└── LICENSE
```

---

## Reproducing the Experiments

All **30 experimental CSVs** (`7` original in `results/metrics/` + `23` revision/audit CSVs in `results/metrics/revision/`) are already committed in this repository, so you can inspect results or regenerate figures without retraining models.

### Prerequisites & Verified Environment

- **Tested Hardware:** Windows 11 (64-bit), AMD Ryzen 5 5600G (6 cores / 12 threads @ 3.90 GHz), 16 GB DDR4
- **Tested Software:** Python 3.14.6, `scikit-learn 1.9.1`, `scipy 1.18.1`, `pandas 3.1.0`, `numpy 2.5.4`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `openpyxl 3.1.5`, `joblib 1.6.0`
- **Dataset Files (for full re-execution):** Download the official UNSW-NB15 training and testing Excel files (`UNSW_NB15_training-set.xlsx` and `UNSW_NB15_testing-set.xlsx`) and place them in `dataset/raw/`. On first run, `src/effinids_utils.py` caches them to fast pickles in `dataset/processed/`.

### Setup

```powershell
# Clone and enter the repository
git clone https://github.com/sisayeedcse/EffiNIDS.git
cd EffiNIDS

# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the Experimental Suite (Single-Command Runner or Individual Scripts)

For a full walkthrough, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) or use [`reproduce_all.py`](reproduce_all.py) (saves timestamped logs into `results/logs/`):

```powershell
# Instant verification of every manuscript table & zero-inversion assertion (~3 sec, no dataset required)
python reproduce_all.py --mode verify

# Regenerate all 4 publication PDF/PNG figures from committed CSVs (~10 sec, no dataset required)
python reproduce_all.py --mode figures

# Run any individual experiment live (exp1, exp2, exp2e, exp3b, exp4, exp5, audit)
python reproduce_all.py --step exp4

# Run the complete suite + figures + verification end-to-end (~45-60 min)
python reproduce_all.py --mode full
```

To inspect interactively in JupyterLab (recommended walkthrough or original seed-42 notebook):

```powershell
jupyter lab notebooks/02_EffiNIDS_Reproducibility_Walkthrough.ipynb
# or legacy baseline notebook:
jupyter lab notebooks/01_dataset_inspection.ipynb
```

---

## Limitations & Scope

As explicitly disclosed in Section V of the manuscript and in [`paper/Research_Integrity_Audit_Report.md`](paper/Research_Integrity_Audit_Report.md):

- **Single dataset & classifier family:** Results cover binary Random Forest classification on UNSW-NB15 on one CPU in Python/scikit-learn and exclude packet capture / NetFlow export latency.
- **Default-threshold FPR:** Default `0.5` probability thresholding yields `23.0%–27.7%` FPR despite `0.9705–0.9793` ROC-AUC (reflecting train–test attack prior shift from 68.1% to 55.1%); threshold calibration is required before SOC deployment.
- **Benchmark-specific TOST margin:** The `±0.25 pp` margin is a study-defined accuracy bound anchored to UNSW-NB15's binomial SE, not a universal operational equivalence standard across recall, FPR, or AUC.
- **Exploratory vs. confirmatory distinction:** Compact Track B models (`Raw-MI-5`, `Raw-MI-10`, `Raw-RF-20`) reflect exploratory test-sweep frontiers (training CV favors `r = 30–42`), and `Raw-MI-5` trades `1.74 pp` recall and `0.0086` ROC-AUC for accuracy and speed.

---

## Governance, Audit Trail & AI Usage Disclosure

- **Full Revision & Audit Documentation:** See [`paper/Response_to_Reviewers.md`](paper/Response_to_Reviewers.md), [`paper/Research_Integrity_Audit_Report.md`](paper/Research_Integrity_Audit_Report.md), [`paper/Camera_Ready_Change_Log.md`](paper/Camera_Ready_Change_Log.md), and [`paper/Detailed_Revision_Evolution_Report.md`](paper/Detailed_Revision_Evolution_Report.md).
- **AI Usage Disclosure:** AI-assisted coding and research agents assisted with experimental protocol refinement, Python implementation of the multi-seed, CV, and latency scripts, statistical auditing, figure/table generation, and LaTeX drafting/editing. All code ran locally on official UNSW-NB15 data, all reported metrics were verified directly against committed CSV outputs, and the human authors accept full responsibility for the methodology, accuracy, and integrity of all results and claims.

---

## Citation

If you use this codebase, experimental logs, or manuscript in your research, please cite:

```bibtex
@inproceedings{saif2027effinids,
  author    = {Saif, Sayeed Ibne and Plabon, Nazia Sultana and Azmayen, Md. and Saqi, Nusrath},
  title     = {EffiNIDS: A Computation-Aware Evaluation of Feature Selection for Network Intrusion Detection},
  booktitle = {International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  year      = {2027},
  note      = {Paper ID 3073 (Preprint / Camera-Ready Manuscript)}
}
```

## License

This project is released under the [MIT License](LICENSE).
