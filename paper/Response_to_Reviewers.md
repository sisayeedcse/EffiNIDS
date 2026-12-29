# Response to Reviewers — ICEEICT 2027 (Paper ID: 3073)

**Paper Title:** *EffiNIDS: A Computation-Aware Evaluation of Feature Selection for Network Intrusion Detection*

We thank the anonymous reviewers and program committee for their rigorous, constructive feedback. Both reviews pinpointed crucial gaps in statistical validation, raw-field reduction scope, latency benchmarking rigor, and claim consistency. We executed a comprehensive new experimental suite plus an independent research-integrity audit on the same hardware platform and revised the manuscript strictly within the 6-page A4 IEEE conference limit (verified compiled PDF: 6 pages, A4 `210 × 297 mm`, `230.57 KiB`, all fonts embedded, zero Type 3 fonts).

---

## Summary of Major Revisions

1. **Five-Seed Replication, Exact McNemar Tests, and Dual TOST Checks (R4.1):** Primary models were evaluated across five seeds (`{42, 123, 456, 789, 2024}`) with per-seed exact two-sided McNemar tests, paired across-seed $t$-tests, and Two One-Sided Tests (TOST) using a study-defined, benchmark-specific $\pm 0.25$ pp accuracy margin (anchored at $\approx 2.1\times$ the UNSW-NB15 test-set binomial SE of $0.117$ pp at $N=82{,}332$, explicitly scoped as accuracy-only and not a universal practical threshold). Both across-seed and per-seed paired TOST outcomes are reported (Table I, Sec. III-C, Sec. IV-A).
2. **Confirmatory Nested Training-CV vs. Exploratory Sweeps (R4.2 & R1):** We strictly separate **confirmatory** evaluations—pre-specified post-OHE $k=97$ cuts and nested 3-fold training-only CV with fold-internal MI ranking (`r* = 42` unconstrained, `r* = 35` best reduced, `r* = 30` within `0.50 pp` of CV max, `r* = 20` best `proto`-free dense subset)—from **exploratory** test-sweep frontier analysis ($k \in [5, 194]$ post-OHE with Random Control; $r \in [5, 42]$ pre-OHE via Direct Raw MI and Grouped RF-MDI), exposing the sparse-to-dense cliff when `proto` (133 OHE columns) is dropped (Fig. 1, Fig. 2, Tables I–II, Sec. IV-A/B).
3. **Coupled Single-Call 30-Round Interleaved Latency Benchmark + Dense Controls (R4.3 & R1):** We replaced the 3-run median benchmark with **coupled single-call (`Prep + Pure = E2E`, 0 inversions across 2,970 runs)** 30-round randomized interleaved timing (mean $\pm$ SD and paired $t$-tests) across 9 configurations (7 sparse/pre-OHE models + dense `Baseline-194` and `MI-97` controls) and 11 symmetric regimes (`n_jobs=1`, $B \in \{1, 16, 64, 256, 1024\}$; `n_jobs=-1`, $B \in \{1, 16, 64, 256, 1024, 82{,}332\}$) (Fig. 3, Tables II–III, Sec. IV-C).
4. **Conclusion Alignment, Qualifying Speedups, and Camera-Ready Compliance (R4.4):** Section V aligns strictly with Section IV-E (exact-match strata, zero cross-network generalization claim), distinguishes online vs. full-batch latency, explicitly reports `Raw-MI-5`'s recall and ROC-AUC trade-off, includes an accurate AI usage disclosure, and compiles cleanly to 6 A4 pages.

---

## Point-by-Point Response to Reviewer #1

> **Comment (Reviewer #1):** *"The paper has limited empirical novelty. It shows how much time an existing attack detector can save by using fewer inputs. The authors reduced the detector's input columns from 194 to 97. On 82,332 test records, one method cut prediction time by 15%, while accuracy stayed almost the same: 87.09% before and 87.15% after (Tables I–II)."*

**Response:**
We agree that the initial single-cutoff (`194 -> 97`), single-seed, 3-run evaluation was too narrow. The revised paper expands EffiNIDS into a computation-aware systems evaluation with three concrete empirical contributions:

1. **The Post-OHE Pruning Pitfall & Matrix-Layout Sensitivity (Sec. IV-B & IV-C, Fig. 2–3, Table III):** Sweeping $k \in [5, 194]$ proves that post-OHE halving ($194 \to 97$, and even $k=60$) still requires **all 42/42 raw fields** and retains sparse CSR OHE overhead. Over 30 coupled interleaved rounds at full batch ($B=82{,}332$, 12 threads), sparse `MI-97` and `RF-MDI-97` give **no speedup** (`+4.7%`, $p=0.025$ and `+2.6%`, $p=0.23$ E2E; Pure $p \ge 0.12$; zero online gain at $B=1$). Under dense controls (`sparse_output=False`), wide 194-col arrays run `+12.0%` slower at 82k due to memory stride, where dense `MI-97` restores locality (`-22.7%` vs. dense baseline, `-13.5%` vs. sparse, $p \le 10^{-7}$) yet still gives zero online gain at $B=1$ (`+0.8%`, $p=0.67$). Even `PostOHE-MI-5` (slicing to 5 features *after* OHE) retains a `138 ms` full-batch OHE/CSR penalty and gives zero online gain at $B=1$ (`+0.7%`, $p=0.63$).
2. **Confirmatory Training-CV vs. Pre-OHE Raw-Field Elimination (Sec. IV-A/B/C, Fig. 2(b), Tables I–III):** Strictly nested 3-fold training-only CV selects `r=42` unconstrained (`95.84%`), `r=30` within `0.50 pp` of CV max (`87.02%` test accuracy, `98.64%` recall, `0.9792` AUC, passing both across-seed and 5/5 per-seed TOST at `±0.25 pp`), and `r=20` when constrained to `proto`-free dense features (`86.56%` test accuracy, `97.35%` recall, `0.9739` AUC). On the exploratory test frontier, `Raw-MI-5` (`sbytes`, `sttl`, `dbytes`, `ct_state_ttl`, `dttl`) eliminates **37/42 raw fields (88.1%)** and all three categorical encoders, cuts forest size by `54.5%` (`1.29M` vs. `2.84M` nodes), speeds RF fitting by $23\times$ vs. sparse baseline ($4.5\times$ vs. dense `Baseline-194`, `14.1 s -> 3.16 s`), and reduces coupled E2E latency across every regime: `-21.5%` at $B=1$ (`-14.9%` vs. dense), `-23.9%` at $B=64$ (`-16.0%` vs. dense), and `-68.6%` ($3.18\times$; `-71.9%` / $3.56\times$ vs. dense) at $B=82{,}332$, all paired $p \le 1.4 \times 10^{-13}$. We explicitly frame `Raw-MI-5` as an exploratory operating point (not CV-optimal) and report its recall (`96.84%` vs. `98.58%`) and ROC-AUC (`0.9705` vs. `0.9791`) trade-off.
3. **Online Single-Record vs. Parallel Batch Serving Regimes (Sec. IV-C, Fig. 3, Table III):** Amortized full-batch latency (`0.00185–0.00658 ms/rec`) understates single-record online latency (`12.29–15.80 ms/rec` at $B=1$, 1 thread) by `>2,000×`, and 12-thread dispatch (`n_jobs=-1`) slows $B=1$ by `3.1×–3.6×` (`44.5–49.9 ms/rec`), crossing over only near $B=1024$.

---

## Point-by-Point Response to Reviewer #4

### Comment 1 (Single Seed, Standard Error, McNemar Test, and Equivalence)
> **Comment:** *"1. The accuracy differences in Table I are smaller than their standard error and come from a single seed. A McNemar test on paired predictions and several seeds are needed even for an equivalence claim."*

**Response:**
We replicated all confirmatory and exploratory models across **five seeds** (`{42, 123, 456, 789, 2024}`) and report exact two-sided McNemar tests (`n10`: Baseline-only correct, `n01`: Candidate-only correct), paired across-seed $t$-tests, and TOST checks at a benchmark-specific $\pm 0.25$ pp accuracy margin ($\approx 2.1\times$ the test-set binomial SE of `0.117 pp` at $N=82{,}332$, explicitly not claimed as a universal practical threshold) (Table I, Sec. III-C, Sec. IV-A):

* **Baseline (42/194):** 5-seed Acc `87.06 ± 0.05%` (seed 42 = `87.09%`, bit-for-bit identical to original), Attack F1 `89.35 ± 0.04%`, FPR `27.05 ± 0.07%`, ROC-AUC `0.9791 ± 0.0002`.
* **MI-97 vs. Baseline:** 5-seed Acc `87.13 ± 0.03%` ($\Delta = +0.072$ pp, paired $t$-test $p=0.099$). Per-seed exact McNemar (`n10`/`n01`, exact $p$, direction): Seed 42 (`620`/`666`, $p=0.210$, MI$>$Base), Seed 123 (`636`/`635`, $p=1.000$, MI$<$Base), Seed 456 (`643`/`649`, $p=0.889$, MI$>$Base), Seed 789 (`626`/`730`, $p=0.0051$, MI$>$Base), Seed 2024 (`576`/`716`, $p=0.00011$, MI$>$Base). Passes **both** across-seed TOST ($p=0.0030$, Holm $p=0.012$) **and** all 5/5 per-seed paired TOSTs ($p \le 0.034$) at $\pm 0.25$ pp.
* **RF-MDI-97 vs. Baseline:** 5-seed Acc `87.16 ± 0.03%` ($\Delta = +0.100$ pp, paired $t$-test $p=0.0073$). Per-seed exact McNemar: Seed 42 (`596`/`681`, $p=0.019$, RF$>$Base), Seed 123 (`567`/`627`, $p=0.088$, RF$>$Base), Seed 456 (`603`/`648`, $p=0.213$, RF$>$Base), Seed 789 (`630`/`711`, $p=0.029$, RF$>$Base), Seed 2024 (`562`/`703`, $p=8.1 \times 10^{-5}$, RF$>$Base). Passes **both** across-seed TOST ($p=0.00082$, Holm $p=0.0041$) **and** all 5/5 per-seed paired TOSTs ($p \le 0.034$) at $\pm 0.25$ pp.
* **Confirmatory CV-Selected `Raw-MI-30` (30/170) vs. Baseline:** 5-seed Acc `87.02 ± 0.05%` ($\Delta = -0.038$ pp, $p=0.258$, Rec `98.64%`, AUC `0.9792`; McNemar `p < 0.05` on 1/5 seeds: Seed 456 `1000/889`, $p=0.0114$). Passes **both** across-seed TOST ($p=0.0009$) **and** all 5/5 per-seed paired TOSTs ($p \le 0.015$) at $\pm 0.25$ pp. (CV-selected `Raw-MI-35`: `86.77 ± 0.05%`, `p=0.00012`; CV-selected dense `Raw-MI-20`: `86.56 ± 0.03%`, `p=0.00014`.)
* **Exploratory `Raw-MI-10` vs. Baseline:** 5-seed Acc `87.14 ± 0.04%` ($\Delta = +0.083$ pp, $p=0.086$; McNemar significant on 1/5 seeds: Seed 2024 `3408/3580`, $p=0.041$). Passes across-seed accuracy TOST at $\pm 0.25$ pp ($p=0.0052$) and 5/5 per-seed TOSTs at $\pm 0.50$ pp ($p \le 0.0021$), while failing 2/5 per-seed TOSTs at $\pm 0.25$ pp (`p=0.071, 0.343`) and shifting recall `-1.87 pp` and FPR `-2.47 pp`—explicitly noted as demonstrating why accuracy TOST does not imply operational equivalence across all metrics.
* **Exploratory `Raw-MI-5` vs. Baseline:** 5-seed Acc `87.92 ± 0.03%` (seed 42 = `87.93%`; $\Delta = +0.858$ pp, paired $t$-test $p=2.5 \times 10^{-6}$; exact McNemar `p <= 4.5e-14` in direction Raw-MI-5 $>$ Baseline on **5/5 seeds**: Seed 42 `3377/4065`, Seed 123 `3356/4004`, Seed 456 `3343/4071`, Seed 789 `3358/4073`, Seed 2024 `3308/4061`).
* **Reconciliation with Initial Submission:** Small numerical shifts vs. the initial submission reflect moving from single-seed (seed 42) to 5-seed averages: Baseline `87.09% -> 87.06%`, MI-97 `87.15% -> 87.13%`, RF-MDI-97 `87.19% -> 87.16%`, and Raw-MI-5 `87.93% -> 87.92%`.

---

### Comment 2 (Sweep Over $k$ That Actually Removes Raw Fields)
> **Comment:** *"2. Only one reduction level is tested, and both selectors keep all numerical features. A sweep over $k$ that removes raw fields is needed for the computation-aware framing."*

**Response:**
We added a **post-OHE sweep** ($k \in \{5, 10, 15, 20, 30, 39, 60, 97, 194\}$ plus Random Control, Fig. 2(a)), a **pre-OHE raw-field sweep** ($r \in \{5, 10, 15, 20, 25, 30, 35, 42\}$ via Direct Raw MI and Grouped RF-MDI, Fig. 2(b)), and a **strictly nested training-only CV selection** (`exp5`) independently evaluated across 5 seeds (Tables I–II):

* Post-OHE MI and RF-MDI keep **42/42 raw fields** at $k=97$ and $k=60$, dropping raw fields only at $k \le 39$ ($r=36$ at $k=39$; $r=20$ at $k=20$; $r=5$ at $k=5$), while far outperforming Random Control (`57.42%` at $k=5$; `86.13%` at $k=97$, McNemar $p=1.3 \times 10^{-37}$).
* Pre-OHE selection removes `proto` (133 OHE cols) at $r \le 20$, avoiding sparse CSR encoding and cutting full-batch latency by more than half. Direct Raw MI selects identical top 5 and top 10 features across all 5 seeds (`100%` stability), whereas Grouped RF-MDI shows higher variance at $r=20$ (`86.93 ± 0.35%`) when `ct_dst_src_ltm` drops past rank 20 on seed 2024 (`2063/1528`, $p=4.4 \times 10^{-19}$).
* Nested training-only CV confirms `r=5` ranks lowest on training folds (`94.07%` vs. `95.84%` at `r=42`), so we explicitly present `Raw-MI-5` as an exploratory test-sweep frontier point—not an objectively optimal CV hyperparameter—and clearly report its recall (`96.84%`) and ROC-AUC (`0.9705`) trade-off.

---

### Comment 3 (Inference Variance Over More Repetitions & Online / Small-Batch Latency)
> **Comment:** *"3. The inference saving is the median of three runs with no variance. Please report mean and standard deviation over more repetitions, and per-record latency at realistic batch sizes, including single-record and small-batch settings typical of online detection."*

**Response:**
We replaced the 3-run median benchmark with **coupled single-call (`Prep + Pure = E2E`, 0 inversions across 2,970 runs) 30-round randomized interleaved timing** reporting **mean $\pm$ SD** (`ms/record`) and paired $t$-tests across 9 configurations (including dense `Baseline-194` and `MI-97` controls) and 11 regimes (`n_jobs=1`: $B \in \{1, 16, 64, 256, 1024\}$; `n_jobs=-1`: $B \in \{1, 16, 64, 256, 1024, 82{,}332\}$) (Sec. III-C, Sec. IV-C, Fig. 3, Table III):

* **Retraction of 3-run `15.0%` post-OHE sparse claim:** Under 30 coupled interleaved rounds at full batch ($B=82{,}332$, 12 threads), sparse `MI-97` and `RF-MDI-97` yield **no speedup** (`+4.7%`, $p=0.025$ and `+2.6%`, $p=0.23$ E2E; Pure `+3.4%` and `+1.0%`, $p \ge 0.12$). Under dense controls, dense `MI-97` beats dense `Baseline-194` by `-22.7%` E2E (`-13.5%` vs. sparse) at 82k due to cache locality, but gives zero online speedup at $B=1$ (`+0.8%`, $p=0.67$).
* **Online ($B=1$) and Micro-Batch ($B=16$–$1024$) Serving:** Single-record serving (`B=1`, 1 thread) takes `15.65 ± 0.45 ms/rec` E2E for sparse Baseline (`14.45 ± 0.89 ms/rec` dense), whereas 12-thread dispatch degrades $B=1$ to `44.5–49.9 ms/rec` (`3.1×–3.6×` penalty). Post-OHE pruning (even `PostOHE-MI-5`) gives zero online E2E speedup at $B=1$ (`+0.7%`, $p=0.63$), whereas pre-OHE `Raw-MI-5` achieves significant coupled savings across every batch size: `-21.5%` (`-14.9%` vs. dense) at $B=1$, `-24.2%` (`-18.6%`) at $B=16$, `-23.9%` (`-16.0%`) at $B=64$, `-39.8%` (`-27.6%`) at $B=256$, `-41.1%` (`-25.0%`) at $B=1024$, and `-68.6%` / `3.18×` (`-71.9%` / `3.56×` vs. dense) at $B=82{,}332$ (all $p \le 3.5 \times 10^{-7}$).

---

### Comment 4 (Align Conclusion with Section IV-D and Qualify Batch-Level Speedup)
> **Comment:** *"4. The Conclusion states that the models generalize effectively to unseen patterns, which Sec. IV-D explicitly does not claim. Please align the two, and describe the 15.0% saving as a batch-level inference result."*

**Response:**
Both issues are resolved across the Abstract, Section IV-E, and Section V (*Limitations and Conclusion*):
1. Removed *"generalize effectively"* from Section V; the Conclusion now strictly mirrors Section IV-E, stating that reduced models *"retain 88.16%–88.66% $F_1$ on 73,791 unmatched test records—describing benchmark overlap rather than cross-network generalization—and isolate 526 conflicting-label records."*
2. Replaced the retracted 3-run `15.0%` real-time claim with exact regime-qualified coupled 30-round results distinguishing zero sparse speedup for post-OHE `MI-97`/`RF-MDI-97` (and dense `MI-97`'s `-22.7%` batch-level-only gain vs. dense baseline) from exploratory pre-OHE `Raw-MI-5`'s online single-record (`-21.5%` vs. sparse / `-14.9%` vs. dense at $B=1$, 1 thread), micro-batch (`-23.9%` at $B=64$), and full-batch (`-68.6%` / `-71.9%` at $B=82{,}332$, 12 threads) E2E savings.
