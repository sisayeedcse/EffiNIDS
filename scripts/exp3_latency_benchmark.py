"""Experiment 3: Randomized Interleaved 30-Repetition Multi-Batch Inference Latency Benchmark.

Addresses Reviewer #4 Point 3 with rigorous systems methodology:
- 30 post-warmup repetitions in RANDOMIZED INTERLEAVED rounds across all models
  (eliminates OS scheduling / thermal drift bias and enables paired speedup tests)
- Realistic batch sizes: B = 1 (single-record online), 16, 64, 256, 1024, and 82,332 (full batch)
- Both n_jobs=1 (single-threaded online serving) and n_jobs=-1 (12-thread batch serving)
- Transparent decomposition: pure classifier .predict() vs. end-to-end transform + slice + predict
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy import sparse, stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.effinids_utils import (
    PROCESSED_DIR,
    RESULTS_DIR,
    REVISION_DIR,
    TARGET_COLUMN,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
    total_tree_nodes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    n_reps = args.reps

    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()
    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    n_total = len(X_test)
    seed = 42

    print("Loading saved seed-42 models and training compact models...")
    base_pipe = joblib.load(RESULTS_DIR / "baseline_random_forest.joblib")
    prep = base_pipe.named_steps["preprocessor"]
    rf_base = base_pipe.named_steps["classifier"]
    X_tr_enc = prep.transform(X_train)
    X_te_enc = prep.transform(X_test)

    mi_art = joblib.load(RESULTS_DIR / "mutual_information_random_forest.joblib")
    rf_mi_97 = mi_art["classifier"]
    mi_idx_97 = mi_art["selected_indices"]
    mi_prep = mi_art["preprocessor"]

    rf_art = joblib.load(RESULTS_DIR / "random_forest_importance_model.joblib")
    rf_mdi_97 = rf_art["classifier"]
    rf_idx_97 = rf_art["selected_indices"]
    rf_prep = rf_art["preprocessor"]

    seed_cache = np.load(PROCESSED_DIR / "exp1_seed_cache.npz")
    mi_scores = seed_cache["mi_scores_42"]
    raw_ranks = pd.read_csv(REVISION_DIR / "exp2c_raw_rankings.csv")
    raw_mi_ord = raw_ranks.sort_values("Rank_Raw_MI")["Raw_Feature"].tolist()
    raw_rf_ord = raw_ranks.sort_values("Rank_Grouped_RF_MDI")["Raw_Feature"].tolist()

    mi_idx_5 = np.argsort(-mi_scores, kind="stable")[:5]
    rf_mi_5_post = make_rf(random_state=seed, n_jobs=-1)
    rf_mi_5_post.fit(X_tr_enc[:, mi_idx_5], y_train)

    models = [
        {
            "name": "Baseline_194",
            "clf": rf_base,
            "prep": prep,
            "X_raw": X_test,
            "X_ready": X_te_enc.tocsr() if sparse.issparse(X_te_enc) else np.ascontiguousarray(X_te_enc),
            "idx": None,
            "raw_f": 42,
            "enc_f": 194,
        },
        {
            "name": "MI_97",
            "clf": rf_mi_97,
            "prep": mi_prep,
            "X_raw": X_test,
            "X_ready": mi_prep.transform(X_test)[:, mi_idx_97].tocsr(),
            "idx": mi_idx_97,
            "raw_f": 42,
            "enc_f": 97,
        },
        {
            "name": "RF_MDI_97",
            "clf": rf_mdi_97,
            "prep": rf_prep,
            "X_raw": X_test,
            "X_ready": rf_prep.transform(X_test)[:, rf_idx_97].tocsr(),
            "idx": rf_idx_97,
            "raw_f": 42,
            "enc_f": 97,
        },
        {
            "name": "PostOHE_MI_5",
            "clf": rf_mi_5_post,
            "prep": prep,
            "X_raw": X_test,
            "X_ready": X_te_enc[:, mi_idx_5].tocsr(),
            "idx": mi_idx_5,
            "raw_f": 5,
            "enc_f": 5,
        },
    ]

    for tag, ord_list, r_val in [
        ("Raw_MI_5", raw_mi_ord, 5),
        ("Raw_MI_10", raw_mi_ord, 10),
        ("Raw_RF_MDI_20", raw_rf_ord, 20),
    ]:
        kept = ord_list[:r_val]
        k_cat = [c for c in cat_cols if c in kept]
        k_num = [c for c in num_cols if c in kept]
        sp = make_preprocessor(k_cat, k_num)
        Xtr_s = sp.fit_transform(X_train[kept])
        Xte_s = sp.transform(X_test[kept])
        clf_s = make_rf(random_state=seed, n_jobs=-1)
        clf_s.fit(Xtr_s, y_train)
        models.append({
            "name": tag,
            "clf": clf_s,
            "prep": sp,
            "X_raw": X_test[kept],
            "X_ready": Xte_s.tocsr() if sparse.issparse(Xte_s) else np.ascontiguousarray(Xte_s),
            "idx": None,
            "raw_f": r_val,
            "enc_f": int(Xtr_s.shape[1]),
        })

    for m in models:
        m["nodes"] = total_tree_nodes(m["clf"])
        m["fmt"] = "sparse_csr" if sparse.issparse(m["X_ready"]) else f"dense_{m['X_ready'].dtype}"
        print(f"  Prepared {m['name']:14s}: raw={m['raw_f']:2d}/42, enc={m['enc_f']:3d}, fmt={m['fmt']}, nodes={m['nodes']}")

    # Benchmark regimes: (n_jobs, B, n_inner)
    regimes = [
        # Realistic online single-threaded serving (B = 1 to 1024)
        (1, 1, 5),
        (1, 16, 5),
        (1, 64, 5),
        (1, 256, 4),
        (1, 1024, 3),
        # Multi-threaded (12 threads) across small-to-full batches (shows thread-dispatch overhead vs parallel scaling)
        (-1, 1, 3),
        (-1, 64, 3),
        (-1, 256, 3),
        (-1, 1024, 3),
        (-1, n_total, 1),
    ]

    raw_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    rng_order = np.random.default_rng(202701)

    print("\n" + "=" * 84)
    print(f"RUNNING RANDOMIZED INTERLEAVED BENCHMARK ({n_reps} rounds x {len(models)} models)")
    print("=" * 84)

    for n_jobs, B, n_inner in regimes:
        gc.collect()
        # Deterministic identical batch start positions across all models for fair pairing
        if B == n_total:
            starts = [0]
        else:
            rng_s = np.random.default_rng(2027 + B)
            starts = rng_s.integers(0, n_total - B, size=n_inner).tolist()

        # Pre-slice batches per model
        for m in models:
            m["clf"].n_jobs = n_jobs
            if B == n_total:
                m["ready_b"] = [m["X_ready"]]
                m["raw_b"] = [m["X_raw"]]
            else:
                m["ready_b"] = [m["X_ready"][s : s + B] for s in starts]
                m["raw_b"] = [m["X_raw"].iloc[s : s + B] for s in starts]

        for stage in ("pure_predict", "end_to_end"):
            # Warm up all models
            for m in models:
                if stage == "pure_predict":
                    _ = m["clf"].predict(m["ready_b"][0])
                else:
                    xt = m["prep"].transform(m["raw_b"][0])
                    if m["idx"] is not None:
                        xt = xt[:, m["idx"]]
                    _ = m["clf"].predict(xt)

            # Collect timings in randomized interleaved rounds
            per_rec_ms = {m["name"]: np.empty(n_reps, dtype=float) for m in models}
            batch_s = {m["name"]: np.empty(n_reps, dtype=float) for m in models}

            for rep in range(n_reps):
                order = rng_order.permutation(len(models))
                for mi in order:
                    m = models[int(mi)]
                    if stage == "pure_predict":
                        t0 = time.perf_counter()
                        for xb in m["ready_b"]:
                            _ = m["clf"].predict(xb)
                        elapsed = time.perf_counter() - t0
                    else:
                        t0 = time.perf_counter()
                        for xb in m["raw_b"]:
                            xt = m["prep"].transform(xb)
                            if m["idx"] is not None:
                                xt = xt[:, m["idx"]]
                            _ = m["clf"].predict(xt)
                        elapsed = time.perf_counter() - t0

                    avg_b_s = elapsed / n_inner
                    ms_rec = (avg_b_s / B) * 1000.0
                    batch_s[m["name"]][rep] = avg_b_s
                    per_rec_ms[m["name"]][rep] = ms_rec
                    raw_rows.append({
                        "Model": m["name"],
                        "Stage": stage,
                        "n_jobs": n_jobs,
                        "Batch_Size": B,
                        "Round": rep + 1,
                        "Batch_s": avg_b_s,
                        "ms_per_rec": ms_rec,
                    })

            base_arr = per_rec_ms["Baseline_194"]
            base_mean = float(base_arr.mean())
            print(f"\n[n_jobs={n_jobs:2d} | B={B:5d} | {stage}]")
            for m in models:
                arr = per_rec_ms[m["name"]]
                barr = batch_s[m["name"]]
                delta_pct = ((arr.mean() / base_mean) - 1.0) * 100.0
                if m["name"] == "Baseline_194":
                    p_paired = 1.0
                else:
                    _, p_paired = stats.ttest_rel(arr, base_arr)
                    p_paired = float(p_paired)

                summary_rows.append({
                    "Model": m["name"],
                    "Stage": stage,
                    "Input_Format": m["fmt"],
                    "Raw_Features": m["raw_f"],
                    "Encoded_Features": m["enc_f"],
                    "Tree_Nodes": m["nodes"],
                    "n_jobs": n_jobs,
                    "Batch_Size": B,
                    "Reps": n_reps,
                    "Inner_Batches": n_inner,
                    "ms_per_rec_mean": float(arr.mean()),
                    "ms_per_rec_std": float(arr.std(ddof=1)),
                    "ms_per_rec_median": float(np.median(arr)),
                    "ms_per_rec_p95": float(np.percentile(arr, 95)),
                    "ms_per_rec_iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                    "batch_s_mean": float(barr.mean()),
                    "batch_s_std": float(barr.std(ddof=1)),
                    "batch_s_median": float(np.median(barr)),
                    "throughput_rec_per_s": float(1000.0 / arr.mean()),
                    "Delta_vs_Baseline_pct": float(delta_pct),
                    "Paired_t_p_vs_Baseline": p_paired,
                })
                print(
                    f"  {m['name']:14s}: {arr.mean():.5f} ± {arr.std(ddof=1):.5f} ms/rec "
                    f"(med={np.median(arr):.5f}, batch={barr.mean()*1000:.2f} ms, "
                    f"delta={delta_pct:+6.1f}%, p={p_paired:.2g})"
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(REVISION_DIR / "exp3_latency_summary.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(REVISION_DIR / "exp3_latency_raw_runs.csv", index=False)
    print("\nSaved interleaved Experiment 3 CSVs to:", REVISION_DIR)


if __name__ == "__main__":
    main()
