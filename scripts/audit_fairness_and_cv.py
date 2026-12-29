"""Independent Research-Integrity Audit Checks:
(A) Dense Baseline_194 vs Sparse Baseline_194 vs Dense MI_97 vs Raw_MI_5 fairness control
    (separating sparse-CSR-vs-dense container format from feature/node reduction)
(B) Strictly training-only 3-fold Stratified CV over r in {5, 10, 15, 20, 30, 42}
    (checking whether Raw-MI-5 would be chosen without peeking at the test set)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.effinids_utils import (
    PROCESSED_DIR,
    REVISION_DIR,
    TARGET_COLUMN,
    evaluate_predictions,
    load_unsw_nb15,
    make_rf,
    total_tree_nodes,
)


def main() -> None:
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()
    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    raw_ranks = pd.read_csv(REVISION_DIR / "exp2c_raw_rankings.csv")
    raw_mi_ord = raw_ranks.sort_values("Rank_Raw_MI")["Raw_Feature"].tolist()
    seed_cache = np.load(PROCESSED_DIR / "exp1_seed_cache.npz")
    mi_idx_97 = np.argsort(-seed_cache["mi_scores_42"], kind="stable")[:97]

    print("=== AUDIT CHECK A: SPARSE VS DENSE BASELINE FAIRNESS CONTROL (Seed 42) ===")
    prep_sparse = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
            ("numerical", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    prep_dense = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("numerical", "passthrough", num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    t0 = time.perf_counter()
    Xtr_sp = prep_sparse.fit_transform(X_train)
    Xte_sp = prep_sparse.transform(X_test)
    rf_sp = make_rf(42, -1)
    rf_sp.fit(Xtr_sp, y_train)
    fit_sp = time.perf_counter() - t0
    m_sp = evaluate_predictions(y_test, rf_sp.predict(Xte_sp), rf_sp.predict_proba(Xte_sp)[:, 1])

    t0 = time.perf_counter()
    Xtr_dn = prep_dense.fit_transform(X_train)
    Xte_dn = prep_dense.transform(X_test)
    rf_dn = make_rf(42, -1)
    rf_dn.fit(Xtr_dn, y_train)
    fit_dn = time.perf_counter() - t0
    m_dn = evaluate_predictions(y_test, rf_dn.predict(Xte_dn), rf_dn.predict_proba(Xte_dn)[:, 1])

    t0 = time.perf_counter()
    rf_mi97_dn = make_rf(42, -1)
    rf_mi97_dn.fit(Xtr_dn[:, mi_idx_97], y_train)
    fit_mi97_dn = time.perf_counter() - t0
    m_mi97_dn = evaluate_predictions(
        y_test,
        rf_mi97_dn.predict(Xte_dn[:, mi_idx_97]),
        rf_mi97_dn.predict_proba(Xte_dn[:, mi_idx_97])[:, 1],
    )

    kept5 = raw_mi_ord[:5]
    prep5 = ColumnTransformer([("numerical", "passthrough", kept5)], remainder="drop")
    t0 = time.perf_counter()
    Xtr_5 = prep5.fit_transform(X_train[kept5])
    Xte_5 = prep5.transform(X_test[kept5])
    rf_5 = make_rf(42, -1)
    rf_5.fit(Xtr_5, y_train)
    fit_5 = time.perf_counter() - t0
    m_5 = evaluate_predictions(y_test, rf_5.predict(Xte_5), rf_5.predict_proba(Xte_5)[:, 1])

    print(f"Baseline_194 (Sparse CSR): Acc={m_sp['Accuracy']*100:.4f}%, Fit={fit_sp:.2f}s, Nodes={total_tree_nodes(rf_sp)}")
    print(f"Baseline_194 (Dense NP)  : Acc={m_dn['Accuracy']*100:.4f}%, Fit={fit_dn:.2f}s, Nodes={total_tree_nodes(rf_dn)}")
    print(f"MI_97        (Dense NP)  : Acc={m_mi97_dn['Accuracy']*100:.4f}%, Fit={fit_mi97_dn:.2f}s, Nodes={total_tree_nodes(rf_mi97_dn)}")
    print(f"Raw_MI_5     (Dense NP)  : Acc={m_5['Accuracy']*100:.4f}%, Fit={fit_5:.2f}s, Nodes={total_tree_nodes(rf_5)}")

    # Interleaved 15-round comparison measuring transform and predict INSIDE the SAME call
    # so E2E = prep + pure >= pure identically!
    rng = np.random.default_rng(999)
    cfgs = [
        ("Base_194_Sparse", rf_sp, prep_sparse, X_test, None),
        ("Base_194_Dense", rf_dn, prep_dense, X_test, None),
        ("MI_97_Dense", rf_mi97_dn, prep_dense, X_test, mi_idx_97),
        ("Raw_MI_5_Dense", rf_5, prep5, X_test[kept5], None),
    ]
    fair_rows = []
    for nj, B, n_in in [(-1, len(X_test), 1), (1, 1, 5)]:
        for _, clf, _, _, _ in cfgs:
            clf.n_jobs = nj
        starts = [0] if B == len(X_test) else rng.integers(0, len(X_test) - 1, size=n_in).tolist()
        # warmup
        for _, clf, pr, xr, idx in cfgs:
            xb = xr if B == len(X_test) else xr.iloc[starts[0] : starts[0] + 1]
            xt = pr.transform(xb)
            if idx is not None:
                xt = xt[:, idx]
            _ = clf.predict(xt)

        res_prep = {c[0]: [] for c in cfgs}
        res_pure = {c[0]: [] for c in cfgs}
        res_e2e = {c[0]: [] for c in cfgs}
        for _ in range(15):
            for ci in rng.permutation(len(cfgs)):
                name, clf, pr, xr, idx = cfgs[int(ci)]
                t_prep_tot = 0.0
                t_pure_tot = 0.0
                for s in starts:
                    xb = xr if B == len(X_test) else xr.iloc[s : s + 1]
                    t0 = time.perf_counter()
                    xt = pr.transform(xb)
                    if idx is not None:
                        xt = xt[:, idx]
                    t1 = time.perf_counter()
                    _ = clf.predict(xt)
                    t2 = time.perf_counter()
                    t_prep_tot += t1 - t0
                    t_pure_tot += t2 - t1
                res_prep[name].append(((t_prep_tot / n_in) / B) * 1000.0)
                res_pure[name].append(((t_pure_tot / n_in) / B) * 1000.0)
                res_e2e[name].append((((t_prep_tot + t_pure_tot) / n_in) / B) * 1000.0)

        print(f"\n  [n_jobs={nj:2d}, B={B:5d}] (coupled single-call decomposition: E2E = Prep + Pure)")
        b_dn_e2e = float(np.mean(res_e2e["Base_194_Dense"]))
        b_dn_pure = float(np.mean(res_pure["Base_194_Dense"]))
        for name in ["Base_194_Sparse", "Base_194_Dense", "MI_97_Dense", "Raw_MI_5_Dense"]:
            ap = np.array(res_prep[name])
            am = np.array(res_pure[name])
            ae = np.array(res_e2e[name])
            print(
                f"    {name:16s}: Prep={ap.mean():.5f} | Pure={am.mean():.5f}±{am.std(ddof=1):.5f} "
                f"({(am.mean()/b_dn_pure - 1)*100:+5.1f}% vs DenseBase) | "
                f"E2E={ae.mean():.5f}±{ae.std(ddof=1):.5f} ({(ae.mean()/b_dn_e2e - 1)*100:+5.1f}% vs DenseBase)"
            )
            fair_rows.append({
                "Model": name, "n_jobs": nj, "Batch_Size": B,
                "Prep_ms_rec": ap.mean(), "Pure_ms_rec_mean": am.mean(), "Pure_ms_rec_std": am.std(ddof=1),
                "E2E_ms_rec_mean": ae.mean(), "E2E_ms_rec_std": ae.std(ddof=1),
                "Pure_vs_DenseBase_pct": (am.mean() / b_dn_pure - 1) * 100,
                "E2E_vs_DenseBase_pct": (ae.mean() / b_dn_e2e - 1) * 100,
            })
    pd.DataFrame(fair_rows).to_csv(REVISION_DIR / "audit_dense_fairness.csv", index=False)

    print("\n=== AUDIT CHECK B: STRICTLY TRAINING-ONLY 3-FOLD STRATIFIED CV OVER r ===")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_rows = []
    for r in [5, 10, 15, 20, 30, 42]:
        kept = raw_mi_ord[:r]
        k_cat = [c for c in cat_cols if c in kept]
        k_num = [c for c in num_cols if c in kept]
        accs, f1s, recs, fprs, aucs = [], [], [], [], []
        for tr_i, va_i in skf.split(X_train, y_train):
            Xtr_f, ytr_f = X_train.iloc[tr_i][kept], y_train[tr_i]
            Xva_f, yva_f = X_train.iloc[va_i][kept], y_train[va_i]
            transformers = []
            if k_cat:
                transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), k_cat))
            if k_num:
                transformers.append(("num", "passthrough", k_num))
            pr_f = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
            clf_f = make_rf(42, -1)
            clf_f.fit(pr_f.fit_transform(Xtr_f), ytr_f)
            Xva_t = pr_f.transform(Xva_f)
            m_f = evaluate_predictions(yva_f, clf_f.predict(Xva_t), clf_f.predict_proba(Xva_t)[:, 1])
            accs.append(m_f["Accuracy"])
            f1s.append(m_f["Attack_F1"])
            recs.append(m_f["Attack_Recall"])
            fprs.append(m_f["FPR"])
            aucs.append(m_f["ROC_AUC"])
        row = {
            "r_raw": r,
            "CV_Acc_mean": np.mean(accs), "CV_Acc_std": np.std(accs, ddof=1),
            "CV_Rec_mean": np.mean(recs), "CV_F1_mean": np.mean(f1s),
            "CV_FPR_mean": np.mean(fprs), "CV_AUC_mean": np.mean(aucs),
        }
        cv_rows.append(row)
        print(
            f"  Train-CV Raw_MI r={r:2d}: Acc={row['CV_Acc_mean']*100:.2f}±{row['CV_Acc_std']*100:.2f}%, "
            f"Rec={row['CV_Rec_mean']*100:.2f}%, F1={row['CV_F1_mean']*100:.2f}%, "
            f"FPR={row['CV_FPR_mean']*100:.2f}%, AUC={row['CV_AUC_mean']:.4f}"
        )
    pd.DataFrame(cv_rows).to_csv(REVISION_DIR / "audit_train_cv_r.csv", index=False)


if __name__ == "__main__":
    main()
