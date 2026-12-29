"""Experiment 2: Encoded-column k-sweep AND Pre-OHE Raw-Field Selection Sweep.

Addresses Reviewer #4 Point 2 (sweep over k that actually removes raw fields)
and Reviewer #1 (deeper computation-aware empirical insight).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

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
    count_active_raw_features,
    evaluate_predictions,
    get_clean_encoded_feature_names,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
    map_encoded_to_raw_feature,
    mcnemar_paired_analysis,
    total_tree_nodes,
)


def time_predict_batch(model, X_ready, n_reps: int = 15) -> Dict[str, float]:
    """Measure pure classifier batch prediction mean +/- std over n_reps runs."""
    _ = model.predict(X_ready[:100])
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        _ = model.predict(X_ready)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times, dtype=float)
    return {
        "Pure_Inf_Mean_s": float(arr.mean()),
        "Pure_Inf_Std_s": float(arr.std(ddof=1)),
        "Pure_Inf_Median_s": float(np.median(arr)),
    }


def time_e2e_batch(preprocessor, model, X_raw, selected_idx=None, n_reps: int = 15) -> Dict[str, float]:
    """Measure end-to-end transform + optional slice + predict mean +/- std over n_reps runs."""
    Xw = preprocessor.transform(X_raw.iloc[:100])
    if selected_idx is not None:
        Xw = Xw[:, selected_idx]
    _ = model.predict(Xw)
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        Xt = preprocessor.transform(X_raw)
        if selected_idx is not None:
            Xt = Xt[:, selected_idx]
        _ = model.predict(Xt)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times, dtype=float)
    return {
        "E2E_Inf_Mean_s": float(arr.mean()),
        "E2E_Inf_Std_s": float(arr.std(ddof=1)),
        "E2E_Inf_Median_s": float(np.median(arr)),
    }


def main() -> None:
    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()

    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    seed = 42
    prep = make_preprocessor(cat_cols, num_cols)
    X_tr_enc = prep.fit_transform(X_train)
    X_te_enc = prep.transform(X_test)
    enc_names, discrete_mask = get_clean_encoded_feature_names(prep, cat_cols, num_cols)
    n_enc = X_tr_enc.shape[1]
    assert n_enc == 194

    # ------------------------------------------------------------------
    # Fit baseline (194) and obtain rankings (seed=42)
    # ------------------------------------------------------------------
    print("Fitting Baseline (194) and computing MI & RF-MDI rankings (seed=42)...")
    t0 = time.perf_counter()
    rf_base = make_rf(random_state=seed, n_jobs=-1)
    rf_base.fit(X_tr_enc, y_train)
    base_fit_s = time.perf_counter() - t0
    p_base = rf_base.predict(X_te_enc)
    prob_base = rf_base.predict_proba(X_te_enc)[:, 1]
    base_pure = time_predict_batch(rf_base, X_te_enc, n_reps=15)
    base_e2e = time_e2e_batch(prep, rf_base, X_test, selected_idx=None, n_reps=15)
    m_base = evaluate_predictions(y_test, p_base, prob_base)
    print(
        f"Baseline_194: Acc={m_base['Accuracy']*100:.2f}%, F1={m_base['Attack_F1']*100:.2f}%, "
        f"PureInf={base_pure['Pure_Inf_Mean_s']:.4f}±{base_pure['Pure_Inf_Std_s']:.4f}s, "
        f"E2EInf={base_e2e['E2E_Inf_Mean_s']:.4f}±{base_e2e['E2E_Inf_Std_s']:.4f}s"
    )

    rf_imp = rf_base.feature_importances_
    rf_rank_idx = np.argsort(-rf_imp, kind="stable")

    # Compute encoded MI scores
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
    mi_rank_idx = np.argsort(-mi_scores, kind="stable")

    # ------------------------------------------------------------------
    # PART A: Post-OHE Encoded Feature Sweep (k out of 194)
    # ------------------------------------------------------------------
    k_grid = [5, 10, 15, 20, 30, 39, 60, 97, 194]
    rng = np.random.default_rng(seed)
    rand_perm = rng.permutation(n_enc)

    sweep_a_rows = []
    print("\n" + "=" * 72)
    print("PART A: POST-OHE ENCODED FEATURE SWEEP (k in 5..194)")
    print("=" * 72)

    for method_name, ranking in [
        ("MI", mi_rank_idx),
        ("RF_MDI", rf_rank_idx),
        ("Random_Control", rand_perm),
    ]:
        for k in k_grid:
            if k == 194:
                # Identical to Baseline_194
                raw_info = count_active_raw_features(enc_names, np.arange(n_enc), cat_cols, num_cols)
                mc = mcnemar_paired_analysis(y_test, p_base, p_base)
                sweep_a_rows.append({
                    "Method": method_name,
                    "k_encoded": 194,
                    **raw_info,
                    **m_base,
                    "Fit_Time_s": base_fit_s,
                    **base_pure,
                    **base_e2e,
                    "Tree_Nodes": total_tree_nodes(rf_base),
                    "Acc_Diff_vs_Base": 0.0,
                    "McNemar_p_exact": 1.0,
                    "TOST_p_0p25pct": 0.0,
                })
                continue

            idx = ranking[:k]
            raw_info = count_active_raw_features(enc_names, idx, cat_cols, num_cols)
            t0 = time.perf_counter()
            clf = make_rf(random_state=seed, n_jobs=-1)
            clf.fit(X_tr_enc[:, idx], y_train)
            fit_s = time.perf_counter() - t0

            preds = clf.predict(X_te_enc[:, idx])
            probs = clf.predict_proba(X_te_enc[:, idx])[:, 1]
            metrics = evaluate_predictions(y_test, preds, probs)
            pure_t = time_predict_batch(clf, X_te_enc[:, idx], n_reps=15)
            e2e_t = time_e2e_batch(prep, clf, X_test, selected_idx=idx, n_reps=15)
            mc = mcnemar_paired_analysis(y_test, p_base, preds)

            sweep_a_rows.append({
                "Method": method_name,
                "k_encoded": k,
                **raw_info,
                **metrics,
                "Fit_Time_s": fit_s,
                **pure_t,
                **e2e_t,
                "Tree_Nodes": total_tree_nodes(clf),
                "Acc_Diff_vs_Base": mc["acc_diff_cand_minus_base"],
                "McNemar_p_exact": mc["mcnemar_p_exact"],
                "TOST_p_0p25pct": mc["tost_p_0p25pct"],
            })
            print(
                f"  {method_name:14s} k={k:3d} | raw={raw_info['raw_total_kept']:2d}/42 "
                f"(num={raw_info['raw_num_kept']:2d}, cat={raw_info['raw_cat_kept']}) | "
                f"Acc={metrics['Accuracy']*100:.2f}% (d={mc['acc_diff_cand_minus_base']*100:+.2f}%, p={mc['mcnemar_p_exact']:.2g}) | "
                f"F1={metrics['Attack_F1']*100:.2f}% | FPR={metrics['FPR']*100:.2f}% | "
                f"PureInf={pure_t['Pure_Inf_Mean_s']:.3f}s | E2EInf={e2e_t['E2E_Inf_Mean_s']:.3f}s"
            )

    sweep_a_df = pd.DataFrame(sweep_a_rows)
    sweep_a_df.to_csv(REVISION_DIR / "exp2a_encoded_k_sweep.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: Pre-OHE Raw-Field Grouped Selection Sweep (r out of 42)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PART B: PRE-OHE RAW-FIELD SELECTION SWEEP (r in 5..42 raw fields)")
    print("=" * 72)

    # 1. Grouped RF-MDI importance per raw field (sum over encoded columns of each raw field)
    raw_rf_scores: Dict[str, float] = {c: 0.0 for c in feat_cols}
    for enc_name, score in zip(enc_names, rf_imp):
        raw_name = map_encoded_to_raw_feature(str(enc_name), cat_cols, num_cols)
        raw_rf_scores[raw_name] += float(score)

    # 2. Direct Raw-Field MI (fit OrdinalEncoder on training categoricals, mark them discrete)
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_tr_raw_mi = np.column_stack([
        ord_enc.fit_transform(X_train[cat_cols]),
        X_train[num_cols].to_numpy(dtype=float),
    ])
    raw_order_cols = list(cat_cols) + list(num_cols)
    raw_discrete_mask = np.array([True] * len(cat_cols) + [False] * len(num_cols), dtype=bool)
    raw_mi_vals = mutual_info_classif(
        X_tr_raw_mi,
        y_train,
        discrete_features=raw_discrete_mask,
        random_state=seed,
        n_neighbors=3,
        n_jobs=-1,
    )
    raw_mi_scores: Dict[str, float] = {c: float(v) for c, v in zip(raw_order_cols, raw_mi_vals)}

    # Save raw feature rankings table
    raw_rank_df = pd.DataFrame([
        {
            "Raw_Feature": c,
            "Type": "categorical" if c in cat_cols else "numerical",
            "Raw_MI_Score": raw_mi_scores[c],
            "Grouped_RF_MDI": raw_rf_scores[c],
        }
        for c in feat_cols
    ])
    raw_rank_df["Rank_Raw_MI"] = raw_rank_df["Raw_MI_Score"].rank(ascending=False, method="min").astype(int)
    raw_rank_df["Rank_Grouped_RF_MDI"] = raw_rank_df["Grouped_RF_MDI"].rank(ascending=False, method="min").astype(int)
    raw_rank_df = raw_rank_df.sort_values("Rank_Grouped_RF_MDI").reset_index(drop=True)
    raw_rank_df.to_csv(REVISION_DIR / "exp2c_raw_rankings.csv", index=False)
    print("\nTop 15 Raw Predictors (Grouped RF-MDI vs. Direct Raw MI):")
    print(raw_rank_df.head(15).to_string(index=False))

    raw_mi_ordered = [c for c, _ in sorted(raw_mi_scores.items(), key=lambda kv: -kv[1])]
    raw_rf_ordered = [c for c, _ in sorted(raw_rf_scores.items(), key=lambda kv: -kv[1])]

    r_grid = [5, 10, 15, 20, 25, 30, 35, 42]
    sweep_b_rows = []
    for method_name, ordered_raw in [
        ("Raw_MI", raw_mi_ordered),
        ("Raw_RF_MDI", raw_rf_ordered),
    ]:
        for r in r_grid:
            kept_raw = ordered_raw[:r]
            kept_cat = [c for c in cat_cols if c in kept_raw]
            kept_num = [c for c in num_cols if c in kept_raw]
            dropped_raw = sorted(set(feat_cols) - set(kept_raw))

            if r == 42:
                sweep_b_rows.append({
                    "Method": method_name,
                    "r_raw_kept": 42,
                    "raw_num_kept": 39,
                    "raw_cat_kept": 3,
                    "raw_fields_removed": 0,
                    "Encoded_Features": 194,
                    "kept_cat_names": ",".join(kept_cat),
                    "dropped_raw_names": "",
                    **m_base,
                    "Prep_Time_s": 0.0,
                    "Fit_Time_s": base_fit_s,
                    **base_pure,
                    **base_e2e,
                    "Tree_Nodes": total_tree_nodes(rf_base),
                    "Acc_Diff_vs_Base": 0.0,
                    "McNemar_p_exact": 1.0,
                    "TOST_p_0p25pct": 0.0,
                })
                continue

            sub_prep = make_preprocessor(kept_cat, kept_num)
            t_p0 = time.perf_counter()
            X_tr_sub = sub_prep.fit_transform(X_train[kept_raw])
            sub_prep_s = time.perf_counter() - t_p0
            X_te_sub = sub_prep.transform(X_test[kept_raw])
            n_enc_sub = X_tr_sub.shape[1]

            t_f0 = time.perf_counter()
            clf = make_rf(random_state=seed, n_jobs=-1)
            clf.fit(X_tr_sub, y_train)
            fit_s = time.perf_counter() - t_f0

            preds = clf.predict(X_te_sub)
            probs = clf.predict_proba(X_te_sub)[:, 1]
            metrics = evaluate_predictions(y_test, preds, probs)
            pure_t = time_predict_batch(clf, X_te_sub, n_reps=15)
            e2e_t = time_e2e_batch(sub_prep, clf, X_test[kept_raw], selected_idx=None, n_reps=15)
            mc = mcnemar_paired_analysis(y_test, p_base, preds)

            sweep_b_rows.append({
                "Method": method_name,
                "r_raw_kept": r,
                "raw_num_kept": len(kept_num),
                "raw_cat_kept": len(kept_cat),
                "raw_fields_removed": 42 - r,
                "Encoded_Features": int(n_enc_sub),
                "kept_cat_names": ",".join(kept_cat),
                "dropped_raw_names": ",".join(dropped_raw),
                **metrics,
                "Prep_Time_s": sub_prep_s,
                "Fit_Time_s": fit_s,
                **pure_t,
                **e2e_t,
                "Tree_Nodes": total_tree_nodes(clf),
                "Acc_Diff_vs_Base": mc["acc_diff_cand_minus_base"],
                "McNemar_p_exact": mc["mcnemar_p_exact"],
                "TOST_p_0p25pct": mc["tost_p_0p25pct"],
            })
            print(
                f"  {method_name:11s} r={r:2d}/42 (enc={n_enc_sub:3d}, cats=[{','.join(kept_cat)}]) | "
                f"Acc={metrics['Accuracy']*100:.2f}% (d={mc['acc_diff_cand_minus_base']*100:+.2f}%, p={mc['mcnemar_p_exact']:.2g}) | "
                f"F1={metrics['Attack_F1']*100:.2f}% | FPR={metrics['FPR']*100:.2f}% | "
                f"PureInf={pure_t['Pure_Inf_Mean_s']:.3f}s | E2EInf={e2e_t['E2E_Inf_Mean_s']:.3f}s"
            )

    sweep_b_df = pd.DataFrame(sweep_b_rows)
    sweep_b_df.to_csv(REVISION_DIR / "exp2b_raw_field_sweep.csv", index=False)

    # ------------------------------------------------------------------
    # PART C: 5-Seed Validation on Key Raw-Field-Removing Operating Points
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("PART C: 5-SEED VALIDATION ON KEY COMPACT RAW-FIELD OPERATING POINTS")
    print("=" * 72)
    compact_rows = []
    compact_mc_rows = []

    # Key points: Raw_RF_MDI r=15, r=20 and Raw_MI r=15, r=20
    cache_path = PROCESSED_DIR / "exp1_seed_cache.npz"
    seed_cache = np.load(cache_path) if cache_path.exists() else None

    for s in DEFAULT_SEEDS:
        if seed_cache is not None and f"p_base_{s}" in seed_cache:
            pb = seed_cache[f"p_base_{s}"]
            b_imp = seed_cache[f"rf_imp_{s}"]
            b_enc_names = enc_names
        else:
            b_prep = make_preprocessor(cat_cols, num_cols)
            Xtr_b = b_prep.fit_transform(X_train)
            Xte_b = b_prep.transform(X_test)
            b_clf = make_rf(random_state=s, n_jobs=-1)
            b_clf.fit(Xtr_b, y_train)
            pb = b_clf.predict(Xte_b)
            b_imp = b_clf.feature_importances_
            b_enc_names, _ = get_clean_encoded_feature_names(b_prep, cat_cols, num_cols)

        # Seed-specific raw rankings (leakage-free per seed!)
        s_rf_raw = {c: 0.0 for c in feat_cols}
        for en, imp in zip(b_enc_names, b_imp):
            s_rf_raw[map_encoded_to_raw_feature(str(en), cat_cols, num_cols)] += float(imp)
        s_rf_ord = [c for c, _ in sorted(s_rf_raw.items(), key=lambda kv: -kv[1])]

        s_mi_vals = mutual_info_classif(
            X_tr_raw_mi,
            y_train,
            discrete_features=raw_discrete_mask,
            random_state=s,
            n_neighbors=3,
            n_jobs=-1,
        )
        s_mi_raw = {c: float(v) for c, v in zip(raw_order_cols, s_mi_vals)}
        s_mi_ord = [c for c, _ in sorted(s_mi_raw.items(), key=lambda kv: -kv[1])]

        for tag, ord_list, r_val in [
            ("Raw_RF_MDI_15", s_rf_ord, 15),
            ("Raw_RF_MDI_20", s_rf_ord, 20),
            ("Raw_MI_15", s_mi_ord, 15),
            ("Raw_MI_20", s_mi_ord, 20),
        ]:
            kept = ord_list[:r_val]
            k_cat = [c for c in cat_cols if c in kept]
            k_num = [c for c in num_cols if c in kept]
            sp = make_preprocessor(k_cat, k_num)
            Xtr_s = sp.fit_transform(X_train[kept])
            Xte_s = sp.transform(X_test[kept])
            t0 = time.perf_counter()
            clf_s = make_rf(random_state=s, n_jobs=-1)
            clf_s.fit(Xtr_s, y_train)
            fit_t = time.perf_counter() - t0
            ps = clf_s.predict(Xte_s)
            probs_s = clf_s.predict_proba(Xte_s)[:, 1]
            ms = evaluate_predictions(y_test, ps, probs_s)
            mc = mcnemar_paired_analysis(y_test, pb, ps)
            compact_rows.append({
                "Seed": s,
                "Model": tag,
                "r_raw_kept": r_val,
                "raw_fields_removed": 42 - r_val,
                "Encoded_Features": int(Xtr_s.shape[1]),
                "kept_cat_names": ",".join(k_cat),
                **ms,
                "Fit_Time_s": fit_t,
                "Tree_Nodes": total_tree_nodes(clf_s),
            })
            compact_mc_rows.append({"Seed": s, "Comparison": f"{tag}_vs_Baseline", **mc})
            print(
                f"  Seed {s:4d} | {tag:14s} (enc={Xtr_s.shape[1]:3d}) | "
                f"Acc={ms['Accuracy']*100:.2f}% (d={mc['acc_diff_cand_minus_base']*100:+.2f}%, p={mc['mcnemar_p_exact']:.2g}) | "
                f"F1={ms['Attack_F1']*100:.2f}% | FPR={ms['FPR']*100:.2f}%"
            )

    pd.DataFrame(compact_rows).to_csv(REVISION_DIR / "exp2d_compact_multiseed.csv", index=False)
    pd.DataFrame(compact_mc_rows).to_csv(REVISION_DIR / "exp2d_compact_mcnemar.csv", index=False)
    print("\nSaved Experiment 2 CSVs to:", REVISION_DIR)


if __name__ == "__main__":
    main()
