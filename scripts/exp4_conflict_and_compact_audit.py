"""Supplementary audit: exact breakdown of conflicting records and Seen/Unseen audit for compact raw models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.effinids_utils import (
    REVISION_DIR,
    TARGET_COLUMN,
    evaluate_predictions,
    load_unsw_nb15,
    make_preprocessor,
    make_rf,
)


def main() -> None:
    train_df, test_df, feat_cols, cat_cols, num_cols = load_unsw_nb15()
    X_train = train_df[feat_cols]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    # 1. Exact conflict audit breakdown
    tr_check = X_train.copy()
    tr_check["_label"] = y_train
    tr_check["_split"] = "train"
    te_check = X_test.copy()
    te_check["_label"] = y_test
    te_check["_split"] = "test"
    comb = pd.concat([tr_check, te_check], ignore_index=True)

    comb["tr_lbl"] = comb["_label"].where(comb["_split"] == "train")
    comb["te_lbl"] = comb["_label"].where(comb["_split"] == "test")

    grp = comb.groupby(feat_cols, dropna=False, sort=False).agg(
        total_rows=("_label", "size"),
        distinct_labels=("_label", "nunique"),
        train_rows=("tr_lbl", "count"),
        test_rows=("te_lbl", "count"),
        train_lbl_n=("tr_lbl", "nunique"),
        test_lbl_n=("te_lbl", "nunique"),
        train_pos=("tr_lbl", "sum"),
        test_pos=("te_lbl", "sum"),
    )
    shared = grp[(grp["train_rows"] > 0) & (grp["test_rows"] > 0)]
    shared_conf = shared[shared["distinct_labels"] > 1]
    shared_cons = shared[shared["distinct_labels"] == 1]

    print("=== EXACT PATTERN & CONFLICT BREAKDOWN ===")
    print(f"Shared unique patterns: {len(shared)} (consistent={len(shared_cons)}, conflicting={len(shared_conf)})")
    print(f"Seen-consistent test rows: {int(shared_cons['test_rows'].sum())}")
    print(f"Seen-conflicting test rows: {int(shared_conf['test_rows'].sum())}")
    within_tr = shared_conf[shared_conf["train_lbl_n"] > 1]
    within_te = shared_conf[shared_conf["test_lbl_n"] > 1]
    cross_only = shared_conf[(shared_conf["train_lbl_n"] == 1) & (shared_conf["test_lbl_n"] == 1)]
    print(f"  Conflicting within-train: {len(within_tr)} patterns, {int(within_tr['test_rows'].sum())} test rows")
    print(f"  Conflicting within-test : {len(within_te)} patterns, {int(within_te['test_rows'].sum())} test rows")
    print(f"  Pure cross-split flip   : {len(cross_only)} patterns, {int(cross_only['test_rows'].sum())} test rows")
    print(f"  Test rows Normal vs Attack in conflicting: Normal={int(shared_conf['test_rows'].sum() - shared_conf['test_pos'].sum())}, Attack={int(shared_conf['test_pos'].sum())}")
    print(f"  Train rows Normal vs Attack in conflicting: Normal={int(shared_conf['train_rows'].sum() - shared_conf['train_pos'].sum())}, Attack={int(shared_conf['train_pos'].sum())}")

    # 2. Check Seen / Unseen / Consistent / Conflicting on Raw_MI_5 and Raw_MI_10
    raw_ranks = pd.read_csv(REVISION_DIR / "exp2c_raw_rankings.csv")
    mi_ord = raw_ranks.sort_values("Rank_Raw_MI")["Raw_Feature"].tolist()
    rf_ord = raw_ranks.sort_values("Rank_Grouped_RF_MDI")["Raw_Feature"].tolist()

    tr_idx = pd.MultiIndex.from_frame(X_train)
    te_idx = pd.MultiIndex.from_frame(X_test)
    seen_mask = np.asarray(te_idx.isin(tr_idx.unique()), dtype=bool)
    conf_idx = shared_conf.index
    conf_mask = np.asarray(te_idx.isin(conf_idx), dtype=bool)
    cons_mask = seen_mask & ~conf_mask
    unseen_mask = ~seen_mask

    audit_rows = []
    for tag, kept in [
        ("Raw_MI_5", mi_ord[:5]),
        ("Raw_MI_10", mi_ord[:10]),
        ("Raw_RF_MDI_20", rf_ord[:20]),
    ]:
        k_cat = [c for c in cat_cols if c in kept]
        k_num = [c for c in num_cols if c in kept]
        sp = make_preprocessor(k_cat, k_num)
        Xtr = sp.fit_transform(X_train[kept])
        Xte = sp.transform(X_test[kept])
        clf = make_rf(random_state=42, n_jobs=-1)
        clf.fit(Xtr, y_train)
        preds = clf.predict(Xte)
        probs = clf.predict_proba(Xte)[:, 1]
        for sname, mask in [
            ("Full", np.ones(len(y_test), dtype=bool)),
            ("Seen_All", seen_mask),
            ("Seen_Consistent", cons_mask),
            ("Seen_Conflicting", conf_mask),
            ("Unseen", unseen_mask),
        ]:
            m = evaluate_predictions(y_test[mask], preds[mask], probs[mask])
            audit_rows.append({"Model": tag, "Subset": sname, "Records": int(mask.sum()), **m})
            print(f"  {tag:14s} | {sname:16s} ({int(mask.sum()):5d}) | Acc={m['Accuracy']*100:.2f}% | F1={m['Attack_F1']*100:.2f}% | FPR={m['FPR']*100:.2f}% | AUC={m['ROC_AUC']:.4f}")

    pd.DataFrame(audit_rows).to_csv(REVISION_DIR / "exp4_compact_pattern_audit.csv", index=False)


if __name__ == "__main__":
    main()
