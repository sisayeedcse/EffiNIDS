"""Experiment 5: Strictly Leakage-Free Nested Training-CV Selection & Independent 5-Seed Evaluation.

Addresses Camera-Ready Issue 1 (Raw-MI-5 selection bias):
1. Performs 3-fold stratified cross-validation STRICTLY inside X_train (175,341 rows),
   re-estimating Direct Raw Mutual Information INSIDE each training fold so zero
   validation-fold or test-set information influences feature ranking.
2. Sweeps r in {5, 10, 15, 20, 25, 30, 35, 42} on training-CV only, measuring CV
   accuracy, recall, attack F1, FPR, ROC-AUC, and validation E2E latency.
3. Applies pre-specified training-only selection rules BEFORE touching X_test:
   - Unconstrained CV-Accuracy optimal r* (among all r <= 42)
   - Best strictly reduced subset r* (among r < 42)
   - Best dense/proto-free subset r* (among r <= 20, avoiding 133-col sparse OHE)
4. Independently evaluates the training-CV-selected reduced model(s) across all 5 seeds
   ({42, 123, 456, 789, 2024}) on the held-out UNSW-NB15 test set with full exact
   McNemar (n10, n01, p_exact, direction) and TOST equivalence tests against Baseline.

Preserves all existing CSVs untouched; writes new exp5_* files under results/metrics/revision/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.effinids_utils import (
    DEFAULT_SEEDS,
    REVISION_DIR,
    TARGET_COLUMN,
    evaluate_predictions,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
    mcnemar_paired_analysis,
    total_tree_nodes,
)


def rank_raw_mi_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    feat_cols: List[str],
    cat_cols: List[str],
    seed: int = 42,
) -> List[str]:
    """Compute Direct Raw MI ranking strictly on the provided training fold."""
    X_mi = X_tr.copy()
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_mi[cat_cols] = ord_enc.fit_transform(X_mi[cat_cols])
    discrete_mask = np.array([c in cat_cols for c in feat_cols], dtype=bool)
    mi_scores = mutual_info_classif(
        X_mi[feat_cols].to_numpy(dtype=float),
        y_tr,
        discrete_features=discrete_mask,
        n_neighbors=3,
        random_state=seed,
    )
    order = np.argsort(-mi_scores, kind="stable")
    return [feat_cols[int(i)] for i in order]


def main() -> None:
    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()
    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    r_grid = [5, 10, 15, 20, 25, 30, 35, 42]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(skf.split(X_train, y_train))

    print("=" * 84)
    print("STAGE 1: STRICTLY NESTED 3-FOLD STRATIFIED CV INSIDE X_TRAIN ONLY")
    print("=" * 84)

    fold_rankings: List[List[str]] = []
    for f_idx, (tr_i, _) in enumerate(splits):
        t0 = time.perf_counter()
        ranked = rank_raw_mi_fold(X_train.iloc[tr_i], y_train[tr_i], feat_cols, cat_cols, seed=42 + f_idx)
        dt = time.perf_counter() - t0
        fold_rankings.append(ranked)
        print(f"  Fold {f_idx + 1} Direct Raw MI computed in {dt:.2f}s | Top-5: {ranked[:5]}")

    cv_fold_rows: List[Dict] = []
    cv_summary_rows: List[Dict] = []

    for r in r_grid:
        f_metrics = []
        for f_idx, (tr_i, va_i) in enumerate(splits):
            kept_set = set(fold_rankings[f_idx][:r])
            kept_cols = [c for c in feat_cols if c in kept_set]
            k_cat = [c for c in cat_cols if c in kept_set]
            k_num = [c for c in num_cols if c in kept_set]

            # Use dense OHE inside CV for fast, uniform training across all r
            transformers = []
            if k_cat:
                transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), k_cat))
            if k_num:
                transformers.append(("num", "passthrough", k_num))
            pr = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)

            Xtr_f = pr.fit_transform(X_train.iloc[tr_i][kept_cols])
            ytr_f = y_train[tr_i]
            Xva_raw = X_train.iloc[va_i][kept_cols]
            yva_f = y_train[va_i]

            t0 = time.perf_counter()
            clf = make_rf(random_state=42, n_jobs=-1)
            clf.fit(Xtr_f, ytr_f)
            fit_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            Xva_t = pr.transform(Xva_raw)
            y_pred = clf.predict(Xva_t)
            e2e_s = time.perf_counter() - t1
            y_prob = clf.predict_proba(Xva_t)[:, 1]

            m = evaluate_predictions(yva_f, y_pred, y_prob)
            has_proto = "proto" in k_cat
            row = {
                "r_raw": r,
                "Fold": f_idx + 1,
                "Has_Proto": has_proto,
                "Encoded_Cols": int(Xtr_f.shape[1]),
                "Fit_s": fit_s,
                "Val_E2E_s": e2e_s,
                **m,
            }
            cv_fold_rows.append(row)
            f_metrics.append(row)

        df_r = pd.DataFrame(f_metrics)
        srow = {
            "r_raw": r,
            "Has_Proto_AnyFold": bool(df_r["Has_Proto"].any()),
            "Encoded_Cols_mean": float(df_r["Encoded_Cols"].mean()),
            "CV_Acc_mean": float(df_r["Accuracy"].mean()),
            "CV_Acc_std": float(df_r["Accuracy"].std(ddof=1)),
            "CV_Rec_mean": float(df_r["Attack_Recall"].mean()),
            "CV_Rec_std": float(df_r["Attack_Recall"].std(ddof=1)),
            "CV_F1_mean": float(df_r["Attack_F1"].mean()),
            "CV_F1_std": float(df_r["Attack_F1"].std(ddof=1)),
            "CV_FPR_mean": float(df_r["FPR"].mean()),
            "CV_FPR_std": float(df_r["FPR"].std(ddof=1)),
            "CV_AUC_mean": float(df_r["ROC_AUC"].mean()),
            "CV_AUC_std": float(df_r["ROC_AUC"].std(ddof=1)),
            "CV_Fit_s_mean": float(df_r["Fit_s"].mean()),
            "CV_Val_E2E_s_mean": float(df_r["Val_E2E_s"].mean()),
        }
        cv_summary_rows.append(srow)
        print(
            f"  Nested CV r={r:2d} (proto={str(srow['Has_Proto_AnyFold']):5s}, enc={srow['Encoded_Cols_mean']:5.1f}): "
            f"Acc={srow['CV_Acc_mean']*100:.2f}±{srow['CV_Acc_std']*100:.2f}%, "
            f"Rec={srow['CV_Rec_mean']*100:.2f}%, F1={srow['CV_F1_mean']*100:.2f}%, "
            f"FPR={srow['CV_FPR_mean']*100:.2f}%, AUC={srow['CV_AUC_mean']:.4f}, "
            f"ValE2E={srow['CV_Val_E2E_s_mean']*1000:.1f}ms"
        )

    cv_fold_df = pd.DataFrame(cv_fold_rows)
    cv_sum_df = pd.DataFrame(cv_summary_rows)
    cv_fold_df.to_csv(REVISION_DIR / "exp5_nested_train_cv_folds.csv", index=False)
    cv_sum_df.to_csv(REVISION_DIR / "exp5_nested_train_cv_summary.csv", index=False)

    # Identify pre-specified training-CV winners BEFORE looking at X_test
    best_all = int(cv_sum_df.loc[cv_sum_df["CV_Acc_mean"].idxmax(), "r_raw"])
    sub_red = cv_sum_df[cv_sum_df["r_raw"] < 42]
    best_reduced = int(sub_red.loc[sub_red["CV_Acc_mean"].idxmax(), "r_raw"])
    sub_dense = cv_sum_df[~cv_sum_df["Has_Proto_AnyFold"]]
    best_dense = int(sub_dense.loc[sub_dense["CV_Acc_mean"].idxmax(), "r_raw"])

    # Also check 1-SE / 0.5-pp compact rule (smallest r within 0.5 pp of CV max)
    max_cv_acc = float(cv_sum_df["CV_Acc_mean"].max())
    within_05pp = cv_sum_df[cv_sum_df["CV_Acc_mean"] >= max_cv_acc - 0.005]
    best_within_05pp = int(within_05pp["r_raw"].min())

    print("\nTraining-Only Nested CV Selections:")
    print(f"  1) Unconstrained CV-Acc optimal r*       : r = {best_all}")
    print(f"  2) Best strictly reduced (r < 42) r*     : r = {best_reduced}")
    print(f"  3) Smallest r within 0.50 pp of CV max   : r = {best_within_05pp}")
    print(f"  4) Best dense (proto-free) subset r*     : r = {best_dense}")

    # Evaluate unique CV-selected reduced r values independently across all 5 seeds on X_test
    eval_r_list = sorted({r for r in [best_reduced, best_within_05pp, best_dense] if r < 42})
    print(f"\n" + "=" * 84)
    print(f"STAGE 2: INDEPENDENT 5-SEED CONFIRMATORY TEST EVALUATION FOR CV-SELECTED r={eval_r_list}")
    print("=" * 84)

    # Recompute/load Baseline 5-seed predictions cleanly so paired McNemar is exact per seed
    per_seed_rows: List[Dict] = []
    mcnemar_rows: List[Dict] = []

    base_prep = make_preprocessor(cat_cols, num_cols)
    Xtr_base = base_prep.fit_transform(X_train)
    Xte_base = base_prep.transform(X_test)

    for seed in DEFAULT_SEEDS:
        # Rank raw MI strictly on full X_train for this seed (for deterministic tie-breaking/knn jitter)
        t_sel0 = time.perf_counter()
        ranked_tr = rank_raw_mi_fold(X_train, y_train, feat_cols, cat_cols, seed=seed)
        sel_s = time.perf_counter() - t_sel0

        # Baseline RF for this exact seed (exact match to exp1)
        rf_b = make_rf(random_state=seed, n_jobs=-1)
        rf_b.fit(Xtr_base, y_train)
        pred_b = rf_b.predict(Xte_base)

        for r in eval_r_list:
            kept_set = set(ranked_tr[:r])
            kept_cols = [c for c in feat_cols if c in kept_set]
            k_cat = [c for c in cat_cols if c in kept_set]
            k_num = [c for c in num_cols if c in kept_set]

            t_p0 = time.perf_counter()
            pr_r = make_preprocessor(k_cat, k_num)
            Xtr_r = pr_r.fit_transform(X_train[kept_cols])
            Xte_r = pr_r.transform(X_test[kept_cols])
            prep_s = time.perf_counter() - t_p0

            t_f0 = time.perf_counter()
            rf_r = make_rf(random_state=seed, n_jobs=-1)
            rf_r.fit(Xtr_r, y_train)
            fit_s = time.perf_counter() - t_f0

            pred_r = rf_r.predict(Xte_r)
            prob_r = rf_r.predict_proba(Xte_r)[:, 1]
            m_r = evaluate_predictions(y_test, pred_r, prob_r)
            mc = mcnemar_paired_analysis(y_test, pred_b, pred_r)

            rule_tags = []
            if r == best_reduced:
                rule_tags.append("CV_Best_Reduced")
            if r == best_within_05pp:
                rule_tags.append("CV_Within_0p5pp")
            if r == best_dense:
                rule_tags.append("CV_Best_Dense")
            rule_str = "+".join(rule_tags)

            per_seed_rows.append({
                "Seed": seed,
                "Model": f"Raw_MI_{r}_CV",
                "Selection_Rule": rule_str,
                "r_raw": r,
                "Encoded_Cols": int(Xtr_r.shape[1]),
                "Kept_Cats": ",".join(k_cat),
                "Prep_s": prep_s,
                "Sel_s": sel_s,
                "Fit_s": fit_s,
                "Total_s": prep_s + sel_s + fit_s,
                "Tree_Nodes": total_tree_nodes(rf_r),
                **m_r,
            })
            mcnemar_rows.append({
                "Seed": seed,
                "Comparison": f"Raw_MI_{r}_CV_vs_Baseline",
                "Selection_Rule": rule_str,
                **mc,
            })
            print(
                f"  Seed {seed:4d} | Raw_MI_{r:2d} ({rule_str:16s}, enc={Xtr_r.shape[1]:3d}): "
                f"Acc={m_r['Accuracy']*100:.2f}%, Rec={m_r['Attack_Recall']*100:.2f}%, "
                f"F1={m_r['Attack_F1']*100:.2f}%, FPR={m_r['FPR']*100:.2f}%, AUC={m_r['ROC_AUC']:.4f} | "
                f"n10={mc['n10_base_only']}, n01={mc['n01_cand_only']}, p_exact={mc['mcnemar_p_exact']:.3g}"
            )

    ps_df = pd.DataFrame(per_seed_rows)
    mc_df = pd.DataFrame(mcnemar_rows)
    ps_df.to_csv(REVISION_DIR / "exp5_cv_selected_multiseed.csv", index=False)
    mc_df.to_csv(REVISION_DIR / "exp5_cv_selected_mcnemar.csv", index=False)

    # Print across-seed summary + across-seed TOST
    print("\n--- 5-Seed Summary of Training-CV-Selected Models ---")
    summary_rows = []
    for r in eval_r_list:
        tag = f"Raw_MI_{r}_CV"
        sub = ps_df[ps_df["Model"] == tag]
        smc = mc_df[mc_df["Comparison"] == f"{tag}_vs_Baseline"]
        diffs = smc["acc_diff_cand_minus_base"].to_numpy()
        d_mean = float(diffs.mean())
        d_sd = float(diffs.std(ddof=1))
        d_se = d_sd / np.sqrt(len(diffs))
        t_stat, p_two = stats.ttest_1samp(diffs, 0.0)
        p_tost_025 = float(max(
            stats.t.sf((d_mean + 0.0025) / d_se, df=len(diffs) - 1),
            stats.t.sf((0.0025 - d_mean) / d_se, df=len(diffs) - 1),
        )) if d_se > 0 else (0.0 if abs(d_mean) < 0.0025 else 1.0)
        row = {
            "Model": tag,
            "Selection_Rule": sub["Selection_Rule"].iloc[0],
            "r_raw": r,
            "Encoded_Cols": int(sub["Encoded_Cols"].iloc[0]),
            "Acc_mean": float(sub["Accuracy"].mean()),
            "Acc_std": float(sub["Accuracy"].std(ddof=1)),
            "Rec_mean": float(sub["Attack_Recall"].mean()),
            "Rec_std": float(sub["Attack_Recall"].std(ddof=1)),
            "F1_mean": float(sub["Attack_F1"].mean()),
            "F1_std": float(sub["Attack_F1"].std(ddof=1)),
            "FPR_mean": float(sub["FPR"].mean()),
            "FPR_std": float(sub["FPR"].std(ddof=1)),
            "AUC_mean": float(sub["ROC_AUC"].mean()),
            "AUC_std": float(sub["ROC_AUC"].std(ddof=1)),
            "Fit_s_mean": float(sub["Fit_s"].mean()),
            "Nodes_mean": float(sub["Tree_Nodes"].mean()),
            "Diff_vs_Base_mean": d_mean,
            "Diff_vs_Base_std": d_sd,
            "Paired_t_p": float(p_two),
            "AcrossSeed_TOST_0p25": p_tost_025,
            "PerSeed_McNemar_sig_cnt": int((smc["mcnemar_p_exact"] < 0.05).sum()),
            "PerSeed_TOST_0p25_pass_cnt": int((smc["tost_p_0p25pct"] < 0.05).sum()),
        }
        summary_rows.append(row)
        print(
            f"  {tag:12s} ({row['Selection_Rule']}): Acc={row['Acc_mean']*100:.2f}±{row['Acc_std']*100:.2f}%, "
            f"Rec={row['Rec_mean']*100:.2f}%, F1={row['F1_mean']*100:.2f}±{row['F1_std']*100:.2f}%, "
            f"FPR={row['FPR_mean']*100:.2f}±{row['FPR_std']*100:.2f}%, AUC={row['AUC_mean']:.4f}, "
            f"dAcc={d_mean*100:+.3f}pp (p={p_two:.3g}), TOST_seed={p_tost_025:.4f}, "
            f"McN_sig={row['PerSeed_McNemar_sig_cnt']}/5, PerSeed_TOST={row['PerSeed_TOST_0p25_pass_cnt']}/5"
        )
    pd.DataFrame(summary_rows).to_csv(REVISION_DIR / "exp5_cv_selected_summary.csv", index=False)
    print("\nSaved Experiment 5 CSVs to:", REVISION_DIR)


if __name__ == "__main__":
    main()
