"""Model training, tuning, interpretation, and fairness evaluation for refund risk."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import DISTANCE_LABELS, NOMINAL_CATEGORIES
from src.segments import SEGMENT_LABELS

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")
MODEL_V1_PATH = Path("models/model_v1.pkl")
MODEL_V2_PATH = Path("models/model_v2.pkl")

NUMERIC_BASE_COLS = [
    "order_hour",
    "items_count",
    "order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "actual_delivery_min",
    "restaurant_rating",
    "customer_age",
    "customer_tenure_days",
    "orders_last_90d",
    "avg_order_value_inr",
    "is_high_value_order",
    "order_month",
    "order_dayofweek",
    "is_weekend",
    "delay_min",
    "delay_ratio",
    "value_per_item",
    "membership_level_code",
]

PART_A_DUMMY_COLS = [
    f"{col}_{cat}"
    for col, categories in NOMINAL_CATEGORIES.items()
    for cat in categories
]
DISTANCE_DUMMY_COLS = [f"distance_band_{lbl}" for lbl in DISTANCE_LABELS]
SEGMENT_DUMMY_COLS = [f"segment_{seg}" for seg in SEGMENT_LABELS]

FEATURE_COLUMNS = (
    NUMERIC_BASE_COLS + PART_A_DUMMY_COLS + DISTANCE_DUMMY_COLS + SEGMENT_DUMMY_COLS
)

THRESHOLDS = [0.20, 0.30, 0.40, 0.50]
FP_COST_INR = 15
FN_COST_INR = 120


def normalize_bool_flag(series: pd.Series) -> pd.Series:
    """Convert boolean or string flag values consistently into integer 0/1."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series.astype(float) != 0.0).astype(int)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0}
    )
    if mapped.isna().any():
        bad = series[mapped.isna()].iloc[0]
        raise ValueError(f"Invalid boolean flag value: {bad!r}")
    return mapped.astype(int)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build the exact ordered 40-column numeric predictor matrix X for train and predict."""
    work = df.copy()
    work["is_high_value_order"] = normalize_bool_flag(work["is_high_value_order"])
    work["is_weekend"] = normalize_bool_flag(work["is_weekend"])

    if not work["distance_band"].isin(DISTANCE_LABELS).all():
        unknown = set(work["distance_band"].unique()) - set(DISTANCE_LABELS)
        raise ValueError(f"Unknown distance_band values: {sorted(unknown)}")
    for lbl in DISTANCE_LABELS:
        work[f"distance_band_{lbl}"] = (work["distance_band"] == lbl).astype(int)

    if not work["segment"].isin(SEGMENT_LABELS).all():
        unknown = set(work["segment"].unique()) - set(SEGMENT_LABELS)
        raise ValueError(f"Unknown segment values: {sorted(unknown)}")
    for seg in SEGMENT_LABELS:
        work[f"segment_{seg}"] = (work["segment"] == seg).astype(int)

    missing_cols = [c for c in FEATURE_COLUMNS if c not in work.columns]
    if missing_cols:
        raise KeyError(f"Missing required feature columns: {missing_cols}")

    X = work[FEATURE_COLUMNS].astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Feature matrix contains NaN or non-finite values")
    return X


def compute_binary_metrics(
    y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.50
) -> dict[str, float]:
    """Compute thresholded classification metrics and threshold-free ROC AUC."""
    pred = (prob >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
    }


def positive_class_proba(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Return predicted probability for class 1 using estimator.classes_ explicitly."""
    classes = list(estimator.classes_)
    pos_idx = classes.index(1)
    return estimator.predict_proba(X)[:, pos_idx]


def run_training(
    orders_model_path: Path = ORDERS_MODEL_PATH,
    model_v1_path: Path = MODEL_V1_PATH,
    model_v2_path: Path = MODEL_V2_PATH,
) -> dict[str, Any]:
    """Train baselines, tune RF & XGBoost, evaluate champion, and save v1/v2 artifacts."""
    df = pd.read_csv(orders_model_path)
    X = build_feature_matrix(df)
    y = df["refund_requested"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_customers = set(df.loc[X_train.index, "customer_id"])
    test_customers = set(df.loc[X_test.index, "customer_id"])
    shared_customers = len(train_customers & test_customers)

    always_no_refund_acc = float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int)))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    baseline_specs = {
        "LogisticRegression": Pipeline(
            [
                # Fit scaler inside the pipeline so CV folds and training never leak test statistics.
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest": RandomForestClassifier(oob_score=True, random_state=42),
        "XGBoost": XGBClassifier(n_jobs=1, random_state=42, eval_metric="logloss"),
    }

    baseline_rows = []
    fitted_baselines: dict[str, Any] = {}
    for name, mdl in baseline_specs.items():
        cv_scores = cross_val_score(mdl, X_train, y_train, cv=cv, scoring="roc_auc")
        mdl.fit(X_train, y_train)
        fitted_baselines[name] = mdl

        train_prob = positive_class_proba(mdl, X_train)
        test_prob = positive_class_proba(mdl, X_test)
        test_metrics = compute_binary_metrics(y_test.to_numpy(), test_prob, threshold=0.50)
        train_auc = float(roc_auc_score(y_train, train_prob))
        cv_mean = float(cv_scores.mean())
        baseline_rows.append(
            {
                "model": name,
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "train_roc_auc": train_auc,
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": float(cv_scores.std()),
                "train_minus_cv": train_auc - cv_mean,
            }
        )
    baseline_df = pd.DataFrame(baseline_rows)

    best_v1_name = str(baseline_df.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["model"])
    model_v1 = fitted_baselines[best_v1_name]

    lr_prob = positive_class_proba(fitted_baselines["LogisticRegression"], X_test)
    lr_cm = confusion_matrix(y_test, (lr_prob >= 0.50).astype(int))

    # Tuning with 5-fold CV average_precision
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=42),
        param_grid={
            "n_estimators": [150, 250, 350],
            "max_depth": [4, 6, 8],
            "min_samples_leaf": [2, 5, 10],
        },
        cv=cv,
        scoring="average_precision",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    # Pin n_jobs=1 on XGBoost tuning and refit so thread scheduling cannot shift splits across runs.
    xgb_rand = RandomizedSearchCV(
        XGBClassifier(n_jobs=1, random_state=42, eval_metric="logloss"),
        param_distributions={
            "n_estimators": [80, 120, 180, 250],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.02, 0.05, 0.1, 0.15],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5, 8],
        },
        n_iter=20,
        cv=cv,
        scoring="average_precision",
        random_state=42,
        n_jobs=1,
    )
    xgb_rand.fit(X_train, y_train)

    tuning_rows = []
    for name, search in [("Tuned RandomForest", rf_grid), ("Tuned XGBoost", xgb_rand)]:
        est = search.best_estimator_
        test_prob = positive_class_proba(est, X_test)
        test_metrics = compute_binary_metrics(y_test.to_numpy(), test_prob, threshold=0.50)
        tuning_rows.append(
            {
                "model": name,
                "n_candidates": len(search.cv_results_["params"]),
                "cv_avg_precision": float(search.best_score_),
                "test_avg_precision": float(average_precision_score(y_test, test_prob)),
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "best_params": search.best_params_,
            }
        )
    tuning_df = pd.DataFrame(tuning_rows)

    champion_name = (
        "Tuned RandomForest"
        if float(rf_grid.best_score_) >= float(xgb_rand.best_score_)
        else "Tuned XGBoost"
    )
    model_v2 = (
        rf_grid.best_estimator_
        if champion_name == "Tuned RandomForest"
        else xgb_rand.best_estimator_
    )

    model_v1_path.parent.mkdir(parents=True, exist_ok=True)
    model_v2_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_v1, model_v1_path)
    joblib.dump(model_v2, model_v2_path)

    # Threshold cost analysis on champion
    champ_prob = positive_class_proba(model_v2, X_test)
    thresh_rows = []
    for thr in THRESHOLDS:
        pred = (champ_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        thresh_rows.append(
            {
                "threshold": thr,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "cost_inr": int(FP_COST_INR * fp + FN_COST_INR * fn),
            }
        )
    threshold_df = pd.DataFrame(thresh_rows)
    chosen_threshold = float(
        threshold_df.sort_values(["cost_inr", "threshold"]).iloc[0]["threshold"]
    )

    # L1 vs L2 Logistic Regression comparison (same data, scaler, C=0.2, liblinear)
    lr_l2 = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                # scikit-learn 1.8 uses l1_ratio (0.0=L2, 1.0=L1) with liblinear instead of deprecated penalty.
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    l1_ratio=0.0,
                    C=0.2,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    lr_l1 = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    l1_ratio=1.0,
                    C=0.2,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    lr_l2.fit(X_train, y_train)
    lr_l1.fit(X_train, y_train)
    coef_l2 = lr_l2.named_steps["clf"].coef_[0]
    coef_l1 = lr_l1.named_steps["clf"].coef_[0]
    l2_zero_count = int((coef_l2 == 0.0).sum())
    l1_removed = [col for col, val in zip(FEATURE_COLUMNS, coef_l1) if val == 0.0]

    # Baseline Random Forest OOB score, top-10 impurity, and test permutation importance
    rf_base = fitted_baselines["RandomForest"]
    impurity = pd.Series(rf_base.feature_importances_, index=FEATURE_COLUMNS).sort_values(
        ascending=False
    )
    top10_features = impurity.head(10).index.tolist()
    perm = permutation_importance(
        rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    importance_df = pd.DataFrame(
        {
            "feature": top10_features,
            "impurity_importance": [float(impurity[f]) for f in top10_features],
            "perm_roc_auc_mean": [
                float(perm.importances_mean[FEATURE_COLUMNS.index(f)]) for f in top10_features
            ],
            "perm_roc_auc_std": [
                float(perm.importances_std[FEATURE_COLUMNS.index(f)]) for f in top10_features
            ],
        }
    )

    # Fairness check by matching held-out predictions to city_tier via order_id
    # Match held-out predictions to original city_tier labels via order_id for fairness checks.
    test_meta = df.loc[X_test.index, ["order_id"]].merge(
        df[["order_id", "city_tier"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    fair_rows = []
    for tier in ["Metro", "Tier-2"]:
        mask = (test_meta["city_tier"] == tier).to_numpy()
        yt_g = y_test.to_numpy()[mask]
        yp_g = (champ_prob[mask] >= chosen_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt_g, yp_g).ravel()
        fair_rows.append(
            {
                "city_tier": tier,
                "n_test": int(mask.sum()),
                "positives": int(yt_g.sum()),
                "pred_risk_share": float(yp_g.mean()),
                "recall": float(recall_score(yt_g, yp_g, zero_division=0)),
                "precision": float(precision_score(yt_g, yp_g, zero_division=0)),
                "fpr": float(fp / (fp + tn)),
            }
        )
    fairness_df = pd.DataFrame(fair_rows)
    fairness_gaps = {
        metric: abs(float(fairness_df.loc[0, metric] - fairness_df.loc[1, metric]))
        for metric in ["pred_risk_share", "recall", "precision", "fpr"]
    }

    return {
        "n_features": len(FEATURE_COLUMNS),
        "train_counts": y_train.value_counts().sort_index().to_dict(),
        "test_counts": y_test.value_counts().sort_index().to_dict(),
        "shared_customers": shared_customers,
        "always_no_refund_acc": always_no_refund_acc,
        "lr_cm": lr_cm,
        "baseline_df": baseline_df,
        "best_v1_name": best_v1_name,
        "tuning_df": tuning_df,
        "champion_name": champion_name,
        "threshold_df": threshold_df,
        "chosen_threshold": chosen_threshold,
        "l2_zero_count": l2_zero_count,
        "l1_zero_count": len(l1_removed),
        "l1_removed": l1_removed,
        "rf_oob_score": float(rf_base.oob_score_),
        "importance_df": importance_df,
        "fairness_df": fairness_df,
        "fairness_gaps": fairness_gaps,
    }


def main() -> None:
    """Run Part B training pipeline and print all report tables."""
    res = run_training()

    print("=== SPLIT SUMMARY ===")
    print("Feature count:", res["n_features"])
    print("Train counts (0/1):", res["train_counts"], "| Total:", sum(res["train_counts"].values()))
    print("Test counts  (0/1):", res["test_counts"], "| Total:", sum(res["test_counts"].values()))
    print("Shared customers across train/test:", res["shared_customers"])
    print(f"Always-no-refund test accuracy: {res['always_no_refund_acc']:.4f}")

    print("\n=== LOGISTIC REGRESSION TEST CONFUSION MATRIX [[TN, FP], [FN, TP]] ===")
    print(res["lr_cm"])

    print("\n=== BASELINE MODELS & 5-FOLD STRATIFIED CV (ROC AUC) ===")
    print(res["baseline_df"].round(4).to_string(index=False))
    print("Best untuned baseline (saved as models/model_v1.pkl):", res["best_v1_name"])

    print("\n=== HYPERPARAMETER TUNING (5-FOLD CV average_precision) ===")
    print(res["tuning_df"].drop(columns=["best_params"]).round(4).to_string(index=False))
    for _, row in res["tuning_df"].iterrows():
        print(f"{row['model']} best_params_:", row["best_params"])
    print("Champion (saved as models/model_v2.pkl):", res["champion_name"])

    print("\n=== CHAMPION THRESHOLD COST TABLE (15*FP + 120*FN INR) ===")
    print(res["threshold_df"].round(4).to_string(index=False))
    print("Cheapest RISK_THRESHOLD:", res["chosen_threshold"])

    print("\n=== L1 vs L2 LOGISTIC REGRESSION (solver=liblinear, C=0.2) ===")
    print("L2 zero coefficients:", res["l2_zero_count"])
    print("L1 zero coefficients:", res["l1_zero_count"])
    print("Features removed by L1:", res["l1_removed"])

    print("\n=== BASELINE RANDOM FOREST OOB & FEATURE IMPORTANCE ===")
    print(f"OOB score: {res['rf_oob_score']:.4f}")
    print(res["importance_df"].round(4).to_string(index=False))

    print(f"\n=== FAIRNESS CHECK BY city_tier (RISK_THRESHOLD={res['chosen_threshold']:.2f}) ===")
    print(res["fairness_df"].round(4).to_string(index=False))
    print(
        "Absolute gaps:",
        {k: round(v, 4) for k, v in res["fairness_gaps"].items()},
    )


if __name__ == "__main__":
    main()
