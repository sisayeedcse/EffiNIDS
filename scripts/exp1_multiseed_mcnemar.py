"""Experiment 1: Multi-seed evaluation, decomposed training costs, and paired McNemar/TOST tests.

Addresses Reviewer #4 Point 1 (single-seed / standard error / McNemar / equivalence)
and separates preprocessing, selection, and final model fitting times.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.effinids_utils import (
    DEFAULT_SEEDS,
    PROCESSED_DIR,
    REVISION_DIR,
    TARGET_COLUMN,
    count_active_raw_features,
    evaluate_predictions,
    get_clean_encoded_feature_names,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
    mcnemar_paired_analysis,
    total_tree_nodes,
)


def main() -> None:
    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()

    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    k_selected = 97
    per_seed_rows = []
    mcnemar_rows = []
    seed_cache: dict[str, np.ndarray] = {}

    print(f"Running Experiment 1 across {len(DEFAULT_SEEDS)} seeds: {DEFAULT_SEEDS}")
    print("=" * 72)

    for seed in DEFAULT_SEEDS:
        print(f"\n--- Seed {seed} ---")
        # Fit preprocessor once per seed (identical deterministic mapping on training data)
        prep = make_preprocessor(cat_cols, num_cols)
        t0 = time.perf_counter()
        X_tr_enc = prep.fit_transform(X_train)
        prep_time = time.perf_counter() - t0
        X_te_enc = prep.transform(X_test)
        enc_names, discrete_mask = get_clean_encoded_feature_names(prep, cat_cols, num_cols)
        assert X_tr_enc.shape[1] == 194

        # 1. Baseline RF (194 encoded features)
        t_fit0 = time.perf_counter()
        rf_base = make_rf(random_state=seed, n_jobs=-1)
        rf_base.fit(X_tr_enc, y_train)
        base_fit_time = time.perf_counter() - t_fit0

        p_base = rf_base.predict(X_te_enc)
        prob_base = rf_base.predict_proba(X_te_enc)[:, 1]
        seed_cache[f"p_base_{seed}"] = p_base
        seed_cache[f"rf_imp_{seed}"] = rf_base.feature_importances_
        seed_cache[f"base_fit_s_{seed}"] = np.array([base_fit_time])
        seed_cache[f"base_nodes_{seed}"] = np.array([total_tree_nodes(rf_base)])
        m_base = evaluate_predictions(y_test, p_base, prob_base)
        raw_base = count_active_raw_features(enc_names, np.arange(194), cat_cols, num_cols)
        per_seed_rows.append({
            "Seed": seed,
            "Model": "Baseline_RF_194",
            "Encoded_Features": 194,
            **{k: v for k, v in raw_base.items() if k != "dropped_raw_names"},
            **m_base,
            "Prep_Time_s": prep_time,
            "Select_Time_s": 0.0,
            "Final_Fit_Time_s": base_fit_time,
            "Total_Train_Sel_Time_s": prep_time + base_fit_time,
            "Tree_Nodes": total_tree_nodes(rf_base),
        })
        print(
            f"  Baseline_194 : Acc={m_base['Accuracy']*100:.2f}%, F1={m_base['Attack_F1']*100:.2f}%, "
            f"FPR={m_base['FPR']*100:.2f}%, AUC={m_base['ROC_AUC']:.4f}, fit={base_fit_time:.2f}s"
        )

        # 2. MI Selection (top 97 encoded features)
        t_sel0 = time.perf_counter()
        X_tr_dense = X_tr_enc.toarray() if hasattr(X_tr_enc, "toarray") else np.asarray(X_tr_enc)
        mi_scores = mutual_info_classif(
            X_tr_dense,
            y_train,
            discrete_features=discrete_mask,
            random_state=seed,
            n_neighbors=3,
            n_jobs=-1,
        )
        del X_tr_dense
        seed_cache[f"mi_scores_{seed}"] = mi_scores
        mi_idx = np.argsort(-mi_scores, kind="stable")[:k_selected]
        mi_sel_time = time.perf_counter() - t_sel0

        t_fit0 = time.perf_counter()
        rf_mi = make_rf(random_state=seed, n_jobs=-1)
        rf_mi.fit(X_tr_enc[:, mi_idx], y_train)
        mi_fit_time = time.perf_counter() - t_fit0

        p_mi = rf_mi.predict(X_te_enc[:, mi_idx])
        prob_mi = rf_mi.predict_proba(X_te_enc[:, mi_idx])[:, 1]
        m_mi = evaluate_predictions(y_test, p_mi, prob_mi)
        raw_mi = count_active_raw_features(enc_names, mi_idx, cat_cols, num_cols)
        per_seed_rows.append({
            "Seed": seed,
            "Model": "MI_RF_97",
            "Encoded_Features": k_selected,
            **{k: v for k, v in raw_mi.items() if k != "dropped_raw_names"},
            **m_mi,
            "Prep_Time_s": prep_time,
            "Select_Time_s": mi_sel_time,
            "Final_Fit_Time_s": mi_fit_time,
            "Total_Train_Sel_Time_s": prep_time + mi_sel_time + mi_fit_time,
            "Tree_Nodes": total_tree_nodes(rf_mi),
        })
        print(
            f"  MI_97        : Acc={m_mi['Accuracy']*100:.2f}%, F1={m_mi['Attack_F1']*100:.2f}%, "
            f"FPR={m_mi['FPR']*100:.2f}%, AUC={m_mi['ROC_AUC']:.4f}, sel={mi_sel_time:.2f}s, fit={mi_fit_time:.2f}s"
        )

        # 3. RF-MDI Selection (top 97 encoded features)
        # Note: initial ranking RF has identical architecture and seed to Baseline_RF_194,
        # so its fit time equals base_fit_time; we extract its MDI importances cleanly.
        t_rank0 = time.perf_counter()
        rf_importances = rf_base.feature_importances_
        rf_idx = np.argsort(-rf_importances, kind="stable")[:k_selected]
        rf_sel_time = base_fit_time + (time.perf_counter() - t_rank0)

        t_fit0 = time.perf_counter()
        rf_mdi = make_rf(random_state=seed, n_jobs=-1)
        rf_mdi.fit(X_tr_enc[:, rf_idx], y_train)
        rf_mdi_fit_time = time.perf_counter() - t_fit0

        p_rf = rf_mdi.predict(X_te_enc[:, rf_idx])
        prob_rf = rf_mdi.predict_proba(X_te_enc[:, rf_idx])[:, 1]
        m_rf = evaluate_predictions(y_test, p_rf, prob_rf)
        raw_rf = count_active_raw_features(enc_names, rf_idx, cat_cols, num_cols)
        per_seed_rows.append({
            "Seed": seed,
            "Model": "RF_MDI_97",
            "Encoded_Features": k_selected,
            **{k: v for k, v in raw_rf.items() if k != "dropped_raw_names"},
            **m_rf,
            "Prep_Time_s": prep_time,
            "Select_Time_s": rf_sel_time,
            "Final_Fit_Time_s": rf_mdi_fit_time,
            "Total_Train_Sel_Time_s": prep_time + rf_sel_time + rf_mdi_fit_time,
            "Tree_Nodes": total_tree_nodes(rf_mdi),
        })
        print(
            f"  RF_MDI_97    : Acc={m_rf['Accuracy']*100:.2f}%, F1={m_rf['Attack_F1']*100:.2f}%, "
            f"FPR={m_rf['FPR']*100:.2f}%, AUC={m_rf['ROC_AUC']:.4f}, sel={rf_sel_time:.2f}s, fit={rf_mdi_fit_time:.2f}s"
        )

        # Paired McNemar & TOST comparisons for this seed
        for comp_name, pa, pb in [
            ("MI_97_vs_Baseline", p_base, p_mi),
            ("RF_MDI_97_vs_Baseline", p_base, p_rf),
            ("RF_MDI_97_vs_MI_97", p_mi, p_rf),
        ]:
            mc = mcnemar_paired_analysis(y_test, pa, pb)
            mcnemar_rows.append({"Seed": seed, "Comparison": comp_name, **mc})
            print(
                f"    McNemar {comp_name:22s}: diff={mc['acc_diff_cand_minus_base']*100:+.4f}%, "
                f"n10={mc['n10_base_only']}, n01={mc['n01_cand_only']}, "
                f"p_exact={mc['mcnemar_p_exact']:.4g}, TOST(0.25%)={mc['tost_p_0p25pct']:.4g}"
            )

    per_seed_df = pd.DataFrame(per_seed_rows)
    mcnemar_df = pd.DataFrame(mcnemar_rows)

    # Aggregate multi-seed summary (mean, std, 95% t-CI)
    metric_cols = [
        "Accuracy",
        "Precision",
        "Attack_Recall",
        "Attack_F1",
        "Macro_F1",
        "FPR",
        "ROC_AUC",
        "PR_AUC",
        "Prep_Time_s",
        "Select_Time_s",
        "Final_Fit_Time_s",
        "Total_Train_Sel_Time_s",
        "Tree_Nodes",
    ]
    summary_rows = []
    n_seeds = len(DEFAULT_SEEDS)
    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))
    for model_name, grp in per_seed_df.groupby("Model", sort=False):
        row = {
            "Model": model_name,
            "Seeds": n_seeds,
            "Encoded_Features": int(grp["Encoded_Features"].iloc[0]),
            "raw_total_kept": int(grp["raw_total_kept"].iloc[0]),
        }
        for col in metric_cols:
            mean_val = float(grp[col].mean())
            std_val = float(grp[col].std(ddof=1))
            ci_half = t_crit * std_val / np.sqrt(n_seeds)
            row[f"{col}_mean"] = mean_val
            row[f"{col}_std"] = std_val
            row[f"{col}_ci95"] = ci_half
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    # Paired across-seed t-test and TOST equivalence test (margins: 0.10%, 0.25%, 0.50%)
    paired_seed_rows = []
    piv_acc = per_seed_df.pivot(index="Seed", columns="Model", values="Accuracy")
    piv_f1 = per_seed_df.pivot(index="Seed", columns="Model", values="Attack_F1")
    for comp_name, base_m, cand_m in [
        ("MI_97_vs_Baseline", "Baseline_RF_194", "MI_RF_97"),
        ("RF_MDI_97_vs_Baseline", "Baseline_RF_194", "RF_MDI_97"),
        ("RF_MDI_97_vs_MI_97", "MI_RF_97", "RF_MDI_97"),
    ]:
        for metric_label, piv in [("Accuracy", piv_acc), ("Attack_F1", piv_f1)]:
            diffs = (piv[cand_m] - piv[base_m]).to_numpy()
            mean_d = float(np.mean(diffs))
            std_d = float(np.std(diffs, ddof=1))
            se_d = std_d / np.sqrt(n_seeds)
            t_stat, p_two = stats.ttest_rel(piv[cand_m], piv[base_m])
            ci_low = mean_d - t_crit * se_d
            ci_high = mean_d + t_crit * se_d
            rec = {
                "Comparison": comp_name,
                "Metric": metric_label,
                "Mean_Diff": mean_d,
                "Std_Diff": std_d,
                "SE_Diff": se_d,
                "CI95_Low": ci_low,
                "CI95_High": ci_high,
                "Paired_t_stat": float(t_stat),
                "Paired_p_two_sided": float(p_two),
            }
            for delta in (0.001, 0.0025, 0.005):
                lbl = f"{delta*100:.2f}pct".replace(".", "p")
                if se_d > 0:
                    t_low = (mean_d + delta) / se_d
                    t_up = (delta - mean_d) / se_d
                    p_tost = float(max(stats.t.sf(t_low, df=n_seeds - 1), stats.t.sf(t_up, df=n_seeds - 1)))
                else:
                    p_tost = 0.0 if abs(mean_d) < delta else 1.0
                rec[f"Seed_TOST_p_{lbl}"] = p_tost
            paired_seed_rows.append(rec)
    paired_seed_df = pd.DataFrame(paired_seed_rows)

    per_seed_df.to_csv(REVISION_DIR / "exp1_multiseed_per_seed.csv", index=False)
    summary_df.to_csv(REVISION_DIR / "exp1_multiseed_summary.csv", index=False)
    mcnemar_df.to_csv(REVISION_DIR / "exp1_mcnemar_per_seed.csv", index=False)
    paired_seed_df.to_csv(REVISION_DIR / "exp1_seed_paired_summary.csv", index=False)
    np.savez_compressed(PROCESSED_DIR / "exp1_seed_cache.npz", **seed_cache)

    print("\n" + "=" * 72)
    print("EXPERIMENT 1 MULTI-SEED SUMMARY")
    print("=" * 72)
    for _, r in summary_df.iterrows():
        print(
            f"{r['Model']:16s} | Acc={r['Accuracy_mean']*100:.2f}±{r['Accuracy_std']*100:.2f}% | "
            f"F1={r['Attack_F1_mean']*100:.2f}±{r['Attack_F1_std']*100:.2f}% | "
            f"FPR={r['FPR_mean']*100:.2f}±{r['FPR_std']*100:.2f}% | "
            f"AUC={r['ROC_AUC_mean']:.4f}±{r['ROC_AUC_std']:.4f} | "
            f"Train+Sel={r['Total_Train_Sel_Time_s_mean']:.2f}±{r['Total_Train_Sel_Time_s_std']:.2f}s"
        )
    print("\nSaved Experiment 1 CSVs to:", REVISION_DIR)


if __name__ == "__main__":
    main()
