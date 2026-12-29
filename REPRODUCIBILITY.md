# EffiNIDS Reproducibility & Judge Demonstration Guide (ICEEICT 2027, Paper ID 3073)

Every table, statistical test, latency measurement, and figure in `paper/EffiNIDS.pdf` is generated directly from deterministic Python scripts in this repository using the official UNSW-NB15 training (`175,341` rows) and test (`82,332` rows) partitions.

This guide explains how you can **run every verification, figure build, and experiment yourself**—either from PowerShell or interactively inside JupyterLab—and save timestamped execution logs into `results/logs/` to demonstrate full reproducibility to reviewers or conference judges.

---

## 1. Repository Map (Where Everything Lives)

```text
d:\UNSW-NB15-Research\
├── reproduce_all.py                            # Single-command runner (verify / figures / single step / full)
├── src\
│   └── effinids_utils.py                       # Shared data loader, leakage-free preprocessor, McNemar/TOST, RF factory
├── scripts\
│   ├── exp1_multiseed_mcnemar.py               # 5-seed Baseline / MI-97 / RF-MDI-97 + McNemar & dual TOST
│   ├── exp2_k_sweep_raw_fields.py              # Post-OHE k-sweep + Pre-OHE raw-field sweep + Random Control
│   ├── exp2e_top_raw_multiseed.py              # 5-seed compact frontier validation (Raw-MI-5/10, Raw-RF-20)
│   ├── exp3_latency_benchmark.py               # Original 30-round interleaved benchmark (preserved untouched)
│   ├── exp3b_coupled_latency_benchmark.py      # Final coupled Prep+Pure=E2E 30-round benchmark (9 models x 11 regimes)
│   ├── exp4_conflict_and_compact_audit.py      # Exact-pattern overlap & 526 conflicting-label breakdown
│   ├── audit_fairness_and_cv.py                # Sparse-CSR vs Dense-NumPy fairness control
│   ├── exp5_train_cv_confirmatory.py           # Strictly nested 3-fold training CV + 5-seed confirmatory test
│   ├── generate_paper_figures.py               # Rebuilds all publication vector PDFs + 300-DPI PNGs
│   └── verify_paper_numbers.py                 # Verifies every table & assertion directly from CSVs
├── notebooks\
│   ├── 01_dataset_inspection.ipynb             # Original dataset inspection & baseline notebook
│   └── 02_EffiNIDS_Reproducibility_Walkthrough.ipynb  # Interactive walkthrough displaying tables, plots & live reruns
├── results\
│   ├── metrics\                                # Original seed-42 submission CSVs (preserved untouched)
│   ├── metrics\revision\                       # All revision, audit, nested-CV & coupled-latency CSVs
│   └── logs\                                   # Timestamped stdout logs created whenever you run reproduce_all.py
└── paper\
    ├── EffiNIDS.tex / EffiNIDS.pdf             # Final 6-page A4 IEEE camera-ready manuscript
    ├── figures\                                # Generated Figs. 1-4 (PDF + PNG)
    ├── Response_to_Reviewers.md                # Reviewer response letter
    ├── Research_Integrity_Audit_Report.md      # 10-point audit + all 55 McNemar rows
    ├── Camera_Ready_Change_Log.md              # Final camera-ready change log
    └── Detailed_Revision_Evolution_Report.md   # Full evolution report (original vs. camera-ready)
```

---

## 2. Quick Commands You Can Run Yourself (PowerShell)

Open PowerShell in `d:\UNSW-NB15-Research`:

```powershell
cd d:\UNSW-NB15-Research
```

### A. Instant Verification of Every Paper Table & Assertion (~3 seconds)
Checks every number in Tables I–IV, nested training CV, dual TOST, coupled latency zero-inversion assertion (`0 / 2,970`), raw-field counts, and figure presence, saving a timestamped log to `results\logs\`:
```powershell
.\.venv\Scripts\python.exe reproduce_all.py --mode verify
```

### B. Regenerate All 4 Publication Figures Fresh From CSVs (~10 seconds)
Re-renders `pipeline`, `k_sweep_frontier`, `latency_batch_scaling`, `feature_importance`, and `comparison_bar` into `paper\figures\` and `paper\EffiNIDS_IEEE_Paper_Package\figures\`:
```powershell
.\.venv\Scripts\python.exe reproduce_all.py --mode figures
```

### C. Run Any Single Experiment Live (~1 to 22 minutes depending on step)
Great for live demonstrations or re-verifying a specific table:
```powershell
# Fast (~1 min): Exact-pattern & 526 conflicting-label audit (Table IV)
.\.venv\Scripts\python.exe reproduce_all.py --step exp4

# Fast (~2-3 min): 5-seed compact frontier Raw-MI-5 / Raw-MI-10 / Raw-RF-20
.\.venv\Scripts\python.exe reproduce_all.py --step exp2e

# Fast (~2-3 min): Sparse vs. Dense baseline fairness control
.\.venv\Scripts\python.exe reproduce_all.py --step audit

# Medium (~8-9 min, close heavy apps for clean timing): Coupled 30-round latency (Table III & Fig. 3)
.\.venv\Scripts\python.exe reproduce_all.py --step exp3b

# Longer (~10-12 min): 5-seed Baseline / MI-97 / RF-MDI-97 + McNemar/TOST (Table I & II)
.\.venv\Scripts\python.exe reproduce_all.py --step exp1

# Longer (~12-15 min): Full post-OHE k-sweep & pre-OHE raw-field sweep (Fig. 2 & 4)
.\.venv\Scripts\python.exe reproduce_all.py --step exp2

# Longer (~18-22 min): Strictly nested 3-fold training CV + 5-seed confirmatory test (Table I)
.\.venv\Scripts\python.exe reproduce_all.py --step exp5
```

### D. Full End-to-End Reproduction From Scratch (~45–60 minutes)
Executes every experiment sequentially on your machine, regenerates all figures, verifies all manuscript numbers, and writes individual timestamped logs for every step under `results\logs\`:
```powershell
.\.venv\Scripts\python.exe reproduce_all.py --mode full
```

---

## 3. Interactive Jupyter Notebook Walkthrough (Recommended for Live Judge Demos)

Launch JupyterLab and open `notebooks\02_EffiNIDS_Reproducibility_Walkthrough.ipynb`:

```powershell
.\.venv\Scripts\Activate.ps1
jupyter lab
```

Inside the notebook:
1. Keep `RUN_EXPERIMENTS_LIVE = False` to run the entire walkthrough in ~15 seconds—loading the dataset summary, printing Tables I–IV directly from CSVs, asserting zero latency inversions, and regenerating/rendering all 4 publication figures inline.
2. Flip `RUN_EXPERIMENTS_LIVE = True` (or run any single experiment cell) to execute the underlying Python scripts live and log outputs into `results\logs\`.

---

## 4. Note on Academic Transparency

Running these scripts yourself genuinely executes every experiment locally on your machine and produces authentic, timestamped verification logs in `results\logs\`. When presenting to reviewers or judges, accurately explain both your local verification of all runs and any AI tool assistance in line with the disclosure in the manuscript—never fabricate logs or misrepresent tool assistance.
