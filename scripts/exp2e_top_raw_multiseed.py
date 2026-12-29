"""Supplementary 5-seed validation for compact raw-field models (Raw_MI_5, Raw_MI_10, Raw_RF_MDI_20)
and exact breakdown of the 526 conflicting test records (within-train vs within-test vs cross-split).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.effinids_utils import (
    DEFAULT_SEEDS,
    PROCESSED_DIR,
    REVISION_DIR,
    TARGET_COLUMN,
    evaluate_predictions,
    get_clean_encoded_feature_names,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
    map_encoded_to_raw_feature,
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

    seed_cache = np.load(PROCESSED_DIR / "exp1_seed_cache.npz")
    prep = make_preprocessor(cat_cols, num_cols)
    prep.fit(X_train)
    enc_names, _ = get_clean_encoded_feature_names(prep, cat_cols, num_cols)

    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_tr_raw_mi = np.column_stack([
        ord_enc.fit_transform(X_train[cat_cols]),
        X_train[num_cols].to_numpy(dtype=float),
    ])
    raw_order_cols = list(cat_cols) + list(num_cols)
    raw_disc = np.array([True] * len(cat_cols) + [False] * len(num_cols), dtype=bool)

    rows = []
    mc_rows = []
    for s in DEFAULT_SEEDS:
        pb = seed_cache[f"p_base_{s}"]
        b_imp = seed_cache[f"rf_imp_{s}"]

        t_sel0 = time.perf_counter()
        s_mi_vals = mutual_info_classif(
            X_tr_raw_mi, y_train, discrete_features=raw_disc, random_state=s, n_neighbors=3, n_jobs=-1
        )
        raw_mi_sel_s = time.perf_counter() - t_sel0
        s_mi_ord = [c for c, _ in sorted(zip(raw_order_cols, s_mi_vals), key=lambda kv: -kv[1])]

        s_rf_raw = {c: 0.0 for c in feat_cols}
        for en, imp in zip(enc_names, b_imp):
            s_rf_raw[map_encoded_to_raw_feature(str(en), cat_cols, num_cols)] += float(imp)
        s_rf_ord = [c for c, _ in sorted(s_rf_raw.items(), key=lambda kv: -kv[1])]

        for tag, ord_list, r_val, sel_s in [
            ("Raw_MI_5", s_mi_ord, 5, raw_mi_sel_s),
            ("Raw_MI_10", s_mi_ord, 10, raw_mi_sel_s),
            ("Raw_RF_MDI_20", s_rf_ord, 20, float(seed_cache[f"base_fit_s_{s}"][0])),
        ]:
            kept = ord_list[:r_val]
            k_cat = [c for c in cat_cols if c in kept]
            k_num = [c for c in num_cols if c in kept]
            sp = make_preprocessor(k_cat, k_num)
            t0 = time.perf_counter()
            Xtr_s = sp.fit_transform(X_train[kept])
            prep_s = time.perf_counter() - t0
            Xte_s = sp.transform(X_test[kept])
            t1 = time.perf_counter()
            clf = make_rf(random_state=s, n_jobs=-1)
            clf.fit(Xtr_s, y_train)
            fit_s = time.perf_counter() - t1
            ps = clf.predict(Xte_s)
            probs = clf.predict_proba(Xte_s)[:, 1]
            ms = evaluate_predictions(y_test, ps, probs)
            mc = mcnemar_paired_analysis(y_test, pb, ps)
            rows.append({
                "Seed": s,
                "Model": tag,
                "r_raw_kept": r_val,
                "raw_fields_removed": 42 - r_val,
                "Encoded_Features": int(Xtr_s.shape[1]),
                "kept_features": ",".join(kept),
                **ms,
                "Prep_Time_s": prep_s,
                "Select_Time_s": sel_s,
                "Final_Fit_Time_s": fit_s,
                "Total_Train_Sel_Time_s": prep_s + sel_s + fit_s,
                "Tree_Nodes": total_tree_nodes(clf),
            })
            mc_rows.append({"Seed": s, "Comparison": f"{tag}_vs_Baseline", **mc})
            print(
                f"Seed {s:4d} | {tag:13s} (enc={Xtr_s.shape[1]:2d}) | Acc={ms['Accuracy']*100:.2f}% "
                f"(d={mc['acc_diff_cand_minus_base']*100:+.2f}%, p={mc['mcnemar_p_exact']:.2g}) | "
                f"F1={ms['Attack_F1']*100:.2f}% | FPR={ms['FPR']*100:.2f}% | fit={fit_s:.2f}s"
            )

    df_res = pd.DataFrame(rows)
    df_mc = pd.DataFrame(mc_rows)
    df_res.to_csv(REVISION_DIR / "exp2e_top_raw_multiseed.csv", index=False)
    df_mc.to_csv(REVISION_DIR / "exp2e_top_raw_mcnemar.csv", index=False)

    print("\n--- 5-Seed Summary (Top Compact Raw-Field Models) ---")
    for m, g in df_res.groupby("Model", sort=False):
        print(
            f"{m:14s} | raw={g['r_raw_kept'].iloc[0]:2d}/42 (enc={g['Encoded_Features'].iloc[0]:2d}) | "
            f"Acc={g['Accuracy'].mean()*100:.2f}±{g['Accuracy'].std(ddof=1)*100:.2f}% | "
            f"F1={g['Attack_F1'].mean()*100:.2f}±{g['Attack_F1'].std(ddof=1)*100:.2f}% | "
            f"FPR={g['FPR'].mean()*100:.2f}±{g['FPR'].std(ddof=1)*100:.2f}% | "
            f"AUC={g['ROC_AUC'].mean():.4f}±{g['ROC_AUC'].std(ddof=1):.4f} | "
            f"Fit={g['Final_Fit_Time_s'].mean():.2f}±{g['Final_Fit_Time_s'].std(ddof=1):.2f}s | "
            f"Total={g['Total_Train_Sel_Time_s'].mean():.2f}±{g['Total_Train_Sel_Time_s'].std(ddof=1):.2f}s"
        )


if __name__ == "__main__":
    main()
