"""Experiment 3B: Coupled Single-Call (Prep + Pure = E2E) Interleaved 30-Round Latency Benchmark.

Addresses Camera-Ready Issue 2 (Latency):
- Preserves original exp3_latency_summary.csv and exp3_latency_raw_runs.csv completely untouched.
- Measures Prep (transform + optional column slice), Pure (RF.predict), and E2E (= Prep + Pure)
  INSIDE THE SAME CALL via monotonic timestamps t0 <= t1 <= t2, guaranteeing E2E >= Pure identically
  on 100% of runs (zero stage-block inversion possible).
- Benchmarks 9 models in randomized interleaved 30-round sweeps:
    Sparse CSR models : Baseline_194, MI_97, RF_MDI_97, PostOHE_MI_5
    Dense fairness    : Baseline_194_Dense, MI_97_Dense
    Pre-OHE compact   : Raw_RF_MDI_20, Raw_MI_10, Raw_MI_5
- Covers symmetric online single-threaded (n_jobs=1, B in {1, 16, 64, 256, 1024})
  and 12-thread batch (n_jobs=-1, B in {1, 16, 64, 256, 1024, 82332}) regimes.
- Computes paired t-tests against BOTH default sparse Baseline_194 AND dense Baseline_194_Dense.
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
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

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

    print("Loading saved seed-42 models and building dense fairness + compact models...")
    base_pipe = joblib.load(RESULTS_DIR / "baseline_random_forest.joblib")
    prep = base_pipe.named_steps["preprocessor"]
    rf_base = base_pipe.named_steps["classifier"]
    X_tr_enc = prep.transform(X_train)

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

    # Post-OHE MI k=5 (sparse)
    mi_idx_5 = np.argsort(-mi_scores, kind="stable")[:5]
    rf_mi_5_post = make_rf(random_state=seed, n_jobs=-1)
    rf_mi_5_post.fit(X_tr_enc[:, mi_idx_5], y_train)

    # Dense fairness controls (Baseline_194_Dense & MI_97_Dense)
    prep_dense = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("numerical", "passthrough", num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    X_tr_dense = prep_dense.fit_transform(X_train)
    rf_base_dense = make_rf(random_state=seed, n_jobs=-1)
    rf_base_dense.fit(X_tr_dense, y_train)

    rf_mi97_dense = make_rf(random_state=seed, n_jobs=-1)
    rf_mi97_dense.fit(X_tr_dense[:, mi_idx_97], y_train)

    models: List[Dict] = [
        {
            "name": "Baseline_194",
            "clf": rf_base,
            "prep": prep,
            "X_raw": X_test,
            "idx": None,
            "raw_f": 42,
            "enc_f": 194,
            "fmt": "sparse_csr",
        },
        {
            "name": "Baseline_194_Dense",
            "clf": rf_base_dense,
            "prep": prep_dense,
            "X_raw": X_test,
            "idx": None,
            "raw_f": 42,
            "enc_f": 194,
            "fmt": "dense_float64",
        },
        {
            "name": "MI_97",
            "clf": rf_mi_97,
            "prep": mi_prep,
            "X_raw": X_test,
            "idx": mi_idx_97,
            "raw_f": 42,
            "enc_f": 97,
            "fmt": "sparse_csr",
        },
        {
            "name": "MI_97_Dense",
            "clf": rf_mi97_dense,
            "prep": prep_dense,
            "X_raw": X_test,
            "idx": mi_idx_97,
            "raw_f": 42,
            "enc_f": 97,
            "fmt": "dense_float64",
        },
        {
            "name": "RF_MDI_97",
            "clf": rf_mdi_97,
            "prep": rf_prep,
            "X_raw": X_test,
            "idx": rf_idx_97,
            "raw_f": 42,
            "enc_f": 97,
            "fmt": "sparse_csr",
        },
        {
            "name": "PostOHE_MI_5",
            "clf": rf_mi_5_post,
            "prep": prep,
            "X_raw": X_test,
            "idx": mi_idx_5,
            "raw_f": 5,
            "enc_f": 5,
            "fmt": "sparse_csr",
        },
    ]

    for tag, ord_list, r_val in [
        ("Raw_RF_MDI_20", raw_rf_ord, 20),
        ("Raw_MI_10", raw_mi_ord, 10),
        ("Raw_MI_5", raw_mi_ord, 5),
    ]:
        kept_set = set(ord_list[:r_val])
        kept = [c for c in feat_cols if c in kept_set]  # Exact dataset order matching exp2b/exp2e/exp3
        k_cat = [c for c in cat_cols if c in kept_set]
        k_num = [c for c in num_cols if c in kept_set]
        sp = make_preprocessor(k_cat, k_num)
        Xtr_s = sp.fit_transform(X_train[kept])
        clf_s = make_rf(random_state=seed, n_jobs=-1)
        clf_s.fit(Xtr_s, y_train)
        fmt = "sparse_csr" if sparse.issparse(Xtr_s) else f"dense_{Xtr_s.dtype}"
        models.append({
            "name": tag,
            "clf": clf_s,
            "prep": sp,
            "X_raw": X_test[kept],
            "idx": None,
            "raw_f": r_val,
            "enc_f": int(Xtr_s.shape[1]),
            "fmt": fmt,
        })

    for m in models:
        m["nodes"] = total_tree_nodes(m["clf"])
        print(f"  Prepared {m['name']:18s}: raw={m['raw_f']:2d}/42, enc={m['enc_f']:3d}, fmt={m['fmt']}, nodes={m['nodes']}")

    # Symmetric regimes: (n_jobs, B, n_inner)
    regimes = [
        # Single-threaded online & micro-batch serving
        (1, 1, 5),
        (1, 16, 5),
        (1, 64, 5),
        (1, 256, 4),
        (1, 1024, 3),
        # Multi-threaded (12 threads) across exact same batch sizes + full batch
        (-1, 1, 3),
        (-1, 16, 3),
        (-1, 64, 3),
        (-1, 256, 3),
        (-1, 1024, 3),
        (-1, n_total, 1),
    ]

    raw_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    rng_order = np.random.default_rng(202702)

    print("\n" + "=" * 92)
    print(f"RUNNING COUPLED (Prep + Pure = E2E) INTERLEAVED BENCHMARK ({n_reps} rounds x {len(models)} models)")
    print("=" * 92)

    for n_jobs, B, n_inner in regimes:
        gc.collect()
        if B == n_total:
            starts = [0]
        else:
            rng_s = np.random.default_rng(2027 + B)
            starts = rng_s.integers(0, n_total - B, size=n_inner).tolist()

        for m in models:
            m["clf"].n_jobs = n_jobs
            if B == n_total:
                m["raw_b"] = [m["X_raw"]]
            else:
                m["raw_b"] = [m["X_raw"].iloc[s : s + B] for s in starts]

        # Warm up all models with coupled transform -> predict
        for m in models:
            xt = m["prep"].transform(m["raw_b"][0])
            if m["idx"] is not None:
                xt = xt[:, m["idx"]]
            _ = m["clf"].predict(xt)

        prep_ms = {m["name"]: np.empty(n_reps, dtype=float) for m in models}
        pure_ms = {m["name"]: np.empty(n_reps, dtype=float) for m in models}
        e2e_ms = {m["name"]: np.empty(n_reps, dtype=float) for m in models}
        e2e_batch_s = {m["name"]: np.empty(n_reps, dtype=float) for m in models}

        for rep in range(n_reps):
            order = rng_order.permutation(len(models))
            for mi in order:
                m = models[int(mi)]
                t_prep_acc = 0.0
                t_pure_acc = 0.0
                for xb in m["raw_b"]:
                    t0 = time.perf_counter()
                    xt = m["prep"].transform(xb)
                    if m["idx"] is not None:
                        xt = xt[:, m["idx"]]
                    t1 = time.perf_counter()
                    _ = m["clf"].predict(xt)
                    t2 = time.perf_counter()
                    t_prep_acc += t1 - t0
                    t_pure_acc += t2 - t1

                avg_prep_s = t_prep_acc / n_inner
                avg_pure_s = t_pure_acc / n_inner
                avg_e2e_s = avg_prep_s + avg_pure_s

                p_ms = (avg_prep_s / B) * 1000.0
                u_ms = (avg_pure_s / B) * 1000.0
                e_ms = (avg_e2e_s / B) * 1000.0

                prep_ms[m["name"]][rep] = p_ms
                pure_ms[m["name"]][rep] = u_ms
                e2e_ms[m["name"]][rep] = e_ms
                e2e_batch_s[m["name"]][rep] = avg_e2e_s

                raw_rows.append({
                    "Model": m["name"],
                    "n_jobs": n_jobs,
                    "Batch_Size": B,
                    "Round": rep + 1,
                    "Prep_ms_per_rec": p_ms,
                    "Pure_ms_per_rec": u_ms,
                    "E2E_ms_per_rec": e_ms,
                    "E2E_Batch_s": avg_e2e_s,
                })

        print(f"\n[n_jobs={n_jobs:2d} | B={B:5d}] (Coupled single-call: E2E = Prep + Pure)")
        for stage_label, store in [("prep", prep_ms), ("pure_predict", pure_ms), ("end_to_end", e2e_ms)]:
            base_sp = store["Baseline_194"]
            base_dn = store["Baseline_194_Dense"]
            base_sp_mean = float(base_sp.mean())
            base_dn_mean = float(base_dn.mean())

            for m in models:
                arr = store[m["name"]]
                delta_sp = ((arr.mean() / base_sp_mean) - 1.0) * 100.0 if base_sp_mean > 0 else 0.0
                delta_dn = ((arr.mean() / base_dn_mean) - 1.0) * 100.0 if base_dn_mean > 0 else 0.0
                p_sp = 1.0 if m["name"] == "Baseline_194" else float(stats.ttest_rel(arr, base_sp)[1])
                p_dn = 1.0 if m["name"] == "Baseline_194_Dense" else float(stats.ttest_rel(arr, base_dn)[1])

                summary_rows.append({
                    "Model": m["name"],
                    "Stage": stage_label,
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
                    "batch_ms_mean": float(arr.mean() * B),
                    "throughput_rec_per_s": float(1000.0 / arr.mean()) if arr.mean() > 0 else np.inf,
                    "Delta_vs_SparseBase_pct": float(delta_sp),
                    "Paired_t_p_vs_SparseBase": p_sp,
                    "Delta_vs_DenseBase_pct": float(delta_dn),
                    "Paired_t_p_vs_DenseBase": p_dn,
                })

        # Compact console readout for this regime
        for m in models:
            nm = m["name"]
            ep = prep_ms[nm].mean()
            eu = pure_ms[nm].mean()
            ee = e2e_ms[nm].mean()
            esd = e2e_ms[nm].std(ddof=1)
            dsp = ((ee / e2e_ms["Baseline_194"].mean()) - 1.0) * 100.0
            ddn = ((ee / e2e_ms["Baseline_194_Dense"].mean()) - 1.0) * 100.0
            print(
                f"  {nm:18s}: Prep={ep:.5f} + Pure={eu:.5f} = E2E={ee:.5f}±{esd:.5f} ms/rec "
                f"(vs SpBase: {dsp:+6.1f}%, vs DnBase: {ddn:+6.1f}%)"
            )

    # Sanity assertion: verify 0 E2E < Pure inversions across entire raw table
    raw_df = pd.DataFrame(raw_rows)
    inversions = int((raw_df["E2E_ms_per_rec"] < raw_df["Pure_ms_per_rec"]).sum())
    assert inversions == 0, f"Unexpected E2E < Pure inversions: {inversions}"
    print(f"\nVerified monotonic E2E >= Pure on all {len(raw_df)} measurements (inversions = {inversions}).")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(REVISION_DIR / "exp3b_coupled_latency_summary.csv", index=False)
    raw_df.to_csv(REVISION_DIR / "exp3b_coupled_latency_raw_runs.csv", index=False)
    print("Saved coupled Experiment 3B CSVs to:", REVISION_DIR)


if __name__ == "__main__":
    main()
