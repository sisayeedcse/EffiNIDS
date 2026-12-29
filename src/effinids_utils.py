"""Shared utilities for EffiNIDS revision experiments (ICEEICT 2027)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "dataset" / "raw"
PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
REVISION_DIR = METRICS_DIR / "revision"

TRAIN_XLSX = RAW_DIR / "UNSW_NB15_training-set.xlsx"
TEST_XLSX = RAW_DIR / "UNSW_NB15_testing-set.xlsx"
TRAIN_PKL = PROCESSED_DIR / "unsw_nb15_train.pkl"
TEST_PKL = PROCESSED_DIR / "unsw_nb15_test.pkl"

TARGET_COLUMN = "label"
EXCLUDED_COLUMNS = ["id", "attack_cat", "label"]
CATEGORICAL_FEATURES = ["proto", "service", "state"]

DEFAULT_SEEDS = [42, 123, 456, 789, 2024]


def load_unsw_nb15(force_rebuild: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    """Load official UNSW-NB15 train/test partitions with fast local pickle cache."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and TRAIN_PKL.exists() and TEST_PKL.exists():
        train_df = pd.read_pickle(TRAIN_PKL)
        test_df = pd.read_pickle(TEST_PKL)
    else:
        train_df = pd.read_excel(TRAIN_XLSX, sheet_name="in", engine="openpyxl")
        test_df = pd.read_excel(TEST_XLSX, sheet_name="in", engine="openpyxl")
        train_df.to_pickle(TRAIN_PKL)
        test_df.to_pickle(TEST_PKL)

    feature_columns = [c for c in train_df.columns if c not in EXCLUDED_COLUMNS]
    categorical_features = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    numerical_features = [c for c in feature_columns if c not in categorical_features]

    assert len(train_df) == 175341, f"Unexpected train size: {len(train_df)}"
    assert len(test_df) == 82332, f"Unexpected test size: {len(test_df)}"
    assert len(feature_columns) == 42, f"Unexpected feature count: {len(feature_columns)}"
    assert len(numerical_features) == 39
    assert len(categorical_features) == 3

    return train_df, test_df, feature_columns, categorical_features, numerical_features


def make_preprocessor(categorical_features: Sequence[str], numerical_features: Sequence[str]) -> ColumnTransformer:
    """Build the exact leakage-free ColumnTransformer used in EffiNIDS."""
    transformers = []
    if len(categorical_features) > 0:
        transformers.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical_features))
        )
    if len(numerical_features) > 0:
        transformers.append(
            ("numerical", "passthrough", list(numerical_features))
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_clean_encoded_feature_names(
    preprocessor: ColumnTransformer,
    categorical_features: Sequence[str],
    numerical_features: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return clean encoded feature names and boolean discrete mask matching notebook order."""
    names_parts = []
    discrete_parts = []
    if len(categorical_features) > 0:
        cat_enc = preprocessor.named_transformers_["categorical"]
        cat_names = cat_enc.get_feature_names_out(list(categorical_features))
        names_parts.append(cat_names)
        discrete_parts.append(np.ones(len(cat_names), dtype=bool))
    if len(numerical_features) > 0:
        num_names = np.array(list(numerical_features), dtype=object)
        names_parts.append(num_names)
        discrete_parts.append(np.zeros(len(num_names), dtype=bool))
    return np.concatenate(names_parts), np.concatenate(discrete_parts)


def map_encoded_to_raw_feature(
    encoded_name: str,
    categorical_features: Sequence[str],
    numerical_features: Sequence[str],
) -> str:
    """Map an encoded column name back to its parent raw feature."""
    clean = encoded_name.replace("categorical__", "").replace("numerical__", "")
    if clean in numerical_features:
        return clean
    for cat in categorical_features:
        if clean.startswith(f"{cat}_"):
            return cat
    raise ValueError(f"Cannot map encoded feature '{encoded_name}' to a raw predictor.")


def count_active_raw_features(
    encoded_feature_names: Sequence[str],
    selected_indices: Sequence[int],
    categorical_features: Sequence[str],
    numerical_features: Sequence[str],
) -> Dict[str, object]:
    """Count how many raw predictors (out of 42) remain active for a subset of encoded columns."""
    kept_raw = set()
    for idx in selected_indices:
        raw = map_encoded_to_raw_feature(
            str(encoded_feature_names[int(idx)]),
            categorical_features,
            numerical_features,
        )
        kept_raw.add(raw)
    kept_num = sorted([c for c in numerical_features if c in kept_raw])
    kept_cat = sorted([c for c in categorical_features if c in kept_raw])
    all_raw = set(numerical_features) | set(categorical_features)
    dropped_raw = sorted(all_raw - kept_raw)
    return {
        "raw_total_kept": len(kept_raw),
        "raw_num_kept": len(kept_num),
        "raw_cat_kept": len(kept_cat),
        "raw_fields_removed": len(all_raw) - len(kept_raw),
        "kept_cat_names": ",".join(kept_cat),
        "dropped_raw_names": ",".join(dropped_raw),
    }


def make_rf(random_state: int = 42, n_jobs: int = -1, n_estimators: int = 200) -> RandomForestClassifier:
    """Create the standardized EffiNIDS Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        max_features="sqrt",
        random_state=random_state,
        n_jobs=n_jobs,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute full binary classification metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    res = {
        "Accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "Precision": float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "Attack_Recall": float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "Attack_F1": float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "Macro_F1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "FPR": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    if y_prob is not None:
        res["ROC_AUC"] = float(roc_auc_score(y_true_arr, y_prob))
        res["PR_AUC"] = float(average_precision_score(y_true_arr, y_prob))
    return res


def mcnemar_paired_analysis(
    y_true: np.ndarray,
    pred_baseline: np.ndarray,
    pred_candidate: np.ndarray,
    tost_margins: Sequence[float] = (0.001, 0.0025, 0.005),
) -> Dict[str, float]:
    """Compute exact & continuity-corrected McNemar test, paired 95% CI, and TOST equivalence."""
    y_true_arr = np.asarray(y_true)
    c_base = np.asarray(pred_baseline) == y_true_arr
    c_cand = np.asarray(pred_candidate) == y_true_arr

    n11 = int(np.sum(c_base & c_cand))
    n10 = int(np.sum(c_base & ~c_cand))  # baseline right, candidate wrong
    n01 = int(np.sum(~c_base & c_cand))  # baseline wrong, candidate right
    n00 = int(np.sum(~c_base & ~c_cand))
    n = len(y_true_arr)
    n_disc = n10 + n01

    diff = (n01 - n10) / n  # candidate_acc - baseline_acc
    # Paired variance of difference in binary accuracy indicators d_i in {-1, 0, +1}
    var_diff = ((n01 + n10) / n - diff ** 2) / n
    se_diff = math.sqrt(max(var_diff, 0.0))
    z_95 = stats.norm.ppf(0.975)
    ci_low = diff - z_95 * se_diff
    ci_high = diff + z_95 * se_diff

    if n_disc > 0:
        chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) >= 1.0 else 0.0
        p_chi2 = float(stats.chi2.sf(chi2_cc, df=1))
        p_exact = float(stats.binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    else:
        chi2_cc = 0.0
        p_chi2 = 1.0
        p_exact = 1.0

    out: Dict[str, float] = {
        "n11_both_correct": n11,
        "n10_base_only": n10,
        "n01_cand_only": n01,
        "n00_both_wrong": n00,
        "n_discordant": n_disc,
        "acc_diff_cand_minus_base": float(diff),
        "paired_se": float(se_diff),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "mcnemar_chi2_cc": float(chi2_cc),
        "mcnemar_p_chi2": p_chi2,
        "mcnemar_p_exact": p_exact,
    }
    # Two One-Sided Tests (TOST) for equivalence within +/- margin
    for delta in tost_margins:
        label = f"{delta*100:.2f}pct".replace(".", "p")
        if se_diff > 0:
            z_lower = (diff + delta) / se_diff  # H0: diff <= -delta
            z_upper = (delta - diff) / se_diff  # H0: diff >= +delta
            p_tost = float(max(stats.norm.sf(z_lower), stats.norm.sf(z_upper)))
        else:
            p_tost = 0.0 if abs(diff) < delta else 1.0
        out[f"tost_p_{label}"] = p_tost
    return out


def total_tree_nodes(rf_model: RandomForestClassifier) -> int:
    """Return total decision-tree node count across all trees in the forest."""
    return int(sum(est.tree_.node_count for est in rf_model.estimators_))
