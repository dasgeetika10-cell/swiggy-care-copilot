"""Single-order and batch refund-risk inference for Swiggy Care Copilot."""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS_PATH, HIGH_VALUE_FENCES_PATH
from src.features import build_features
from src.segments import CUSTOMER_SEGMENTS_PATH, SEGMENTER_PATH, assign_segment_from_attributes
from src.train import MODEL_V1_PATH, MODEL_V2_PATH, build_feature_matrix, positive_class_proba

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

RISK_THRESHOLD = 0.20
PREDICTIONS_PATH = Path("data/processed/orders_predictions.csv")

_CACHE: dict[str, Any] = {}


def load_model(version: str = "v2") -> Any:
    """Load a serialized refund-risk model artifact ('v1' or 'v2')."""
    if version == "v1":
        path = MODEL_V1_PATH
    elif version == "v2":
        path = MODEL_V2_PATH
    else:
        raise ValueError(f"Unknown model version {version!r}; expected 'v1' or 'v2'.")
    return joblib.load(path)


def _get_assets() -> dict[str, Any]:
    """Lazily load and cache the champion model, segmenter, customer map, and IQR fences."""
    if not _CACHE:
        cust_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        customer_map = dict(zip(cust_df["customer_id"].astype(str), cust_df["segment"].astype(str)))
        with open(HIGH_VALUE_FENCES_PATH, "r", encoding="utf-8") as f:
            fences = json.load(f)
        _CACHE["model_v2"] = load_model("v2")
        _CACHE["segmenter"] = joblib.load(SEGMENTER_PATH)
        _CACHE["customer_map"] = customer_map
        _CACHE["fences"] = fences
    return _CACHE


def warm_up() -> dict[str, Any]:
    """Preload cached inference assets once per process."""
    return _get_assets()


def _parse_strict_flag(val: Any) -> int:
    """Validate and convert a supplied binary flag, rejecting NaN, infinity, and non-binary numbers."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Invalid non-finite is_high_value_order flag: {val!r}")
        if fval == 0.0:
            return 0
        if fval == 1.0:
            return 1
        raise ValueError(f"Invalid non-binary is_high_value_order flag: {val!r}")
    if isinstance(val, str):
        key = val.strip().lower()
        mapping = {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0}
        if key in mapping:
            return mapping[key]
    raise ValueError(f"Invalid is_high_value_order flag: {val!r}")


def _validate_numeric_inputs(df: pd.DataFrame) -> None:
    """Validate finite numeric values and domain bounds before feature arithmetic."""
    numeric_fields = [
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
    ]
    for col in numeric_fields:
        if col not in df.columns:
            raise KeyError(f"Missing required field: {col}")
        if any(isinstance(v, bool) for v in df[col].tolist()):
            raise ValueError(f"Field {col!r} must be numeric, not boolean")
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise ValueError(f"Field {col!r} must contain finite numeric values")
        df[col] = vals

    if (df["promised_eta_min"].astype(float) <= 0).any():
        raise ValueError("promised_eta_min must be greater than 0")
    if (df["items_count"].astype(float) < 1).any():
        raise ValueError("items_count must be at least 1")
    if (df["delivery_distance_km"].astype(float) < 0).any():
        raise ValueError("delivery_distance_km must be nonnegative")


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize inference records and produce the exact ordered 40-column model matrix."""
    assets = _get_assets()
    work = df.copy()

    if "customer_id" not in work.columns:
        raise KeyError("Missing required field: 'customer_id'")
    if work["customer_id"].isna().any() or (work["customer_id"].astype(str).str.strip() == "").any():
        raise ValueError("customer_id must be a non-empty string")
    work["customer_id"] = work["customer_id"].astype(str).str.strip()

    _validate_numeric_inputs(work)

    fences = assets["fences"]
    lower_fence = float(fences["lower_fence"])
    upper_fence = float(fences["upper_fence"])

    if "is_high_value_order" not in work.columns:
        ov = work["order_value_inr"].astype(float)
        work["is_high_value_order"] = ((ov < lower_fence) | (ov > upper_fence)).astype(int)
    else:
        normalized_flags = []
        for raw_flag, order_val in zip(work["is_high_value_order"].tolist(), work["order_value_inr"].tolist()):
            # Only omitted/None flags fall back to saved fences; explicit NaN/inf/non-binary values are rejected below.
            if raw_flag is None:
                ov = float(order_val)
                normalized_flags.append(int(ov < lower_fence or ov > upper_fence))
            else:
                normalized_flags.append(_parse_strict_flag(raw_flag))
        work["is_high_value_order"] = normalized_flags

    feat_df = build_features(work)

    customer_map: dict[str, str] = assets["customer_map"]
    segmenter = assets["segmenter"]
    segments = []
    for row in feat_df.itertuples(index=False):
        cid = str(row.customer_id)
        if cid in customer_map:
            segments.append(customer_map[cid])
        else:
            segments.append(
                assign_segment_from_attributes(
                    orders_last_90d=row.orders_last_90d,
                    avg_order_value_inr=row.avg_order_value_inr,
                    customer_tenure_days=row.customer_tenure_days,
                    segmenter=segmenter,
                )
            )
    feat_df["segment"] = segments
    return build_feature_matrix(feat_df)


def predict_one(order_dict: dict[str, Any]) -> float:
    """Predict refund probability for one cleaned order dictionary."""
    assets = _get_assets()
    X = _prepare_features(pd.DataFrame([order_dict]))
    prob = positive_class_proba(assets["model_v2"], X)[0]
    return float(prob)


def predict_batch(input_csv: str | Path, output_csv: str | Path) -> np.ndarray:
    """Score a CSV of cleaned orders, write probabilities and flags, and return probabilities."""
    assets = _get_assets()
    raw_df = pd.read_csv(input_csv, keep_default_na=True)
    # Preserve raw NaN check on is_high_value_order if column exists in CSV
    if "is_high_value_order" in raw_df.columns and raw_df["is_high_value_order"].isna().any():
        raise ValueError("Input CSV contains NaN in 'is_high_value_order'")

    X = _prepare_features(raw_df)
    probs = positive_class_proba(assets["model_v2"], X).astype(np.float64)

    out_df = raw_df.copy()
    out_df["refund_risk_prob"] = probs
    out_df["is_high_risk"] = probs >= RISK_THRESHOLD

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return probs


def run_benchmark_and_parity(
    input_csv: Path = CLEAN_ORDERS_PATH,
    output_csv: Path = PREDICTIONS_PATH,
    n_single: int = 100,
    n_parity: int = 25,
) -> dict[str, Any]:
    """Measure warm single-order vs batch latency and verify 1e-9 / 1e-6 probability parity."""
    warm_up()
    df = pd.read_csv(input_csv)
    if "refund_requested" in df.columns:
        df = df.drop(columns=["refund_requested"])

    sample_records = df.iloc[:n_single].to_dict(orient="records")
    t0 = time.perf_counter()
    for rec in sample_records:
        predict_one(rec)
    single_total_ms = (time.perf_counter() - t0) * 1000.0
    single_mean_ms = single_total_ms / n_single

    # Use an isolated temporary directory so the benchmark never clobbers files under data/processed/.
    with tempfile.TemporaryDirectory() as tmpdir:
        clean_no_target = Path(tmpdir) / "clean_no_target.csv"
        df.to_csv(clean_no_target, index=False)
        t1 = time.perf_counter()
        batch_probs = predict_batch(clean_no_target, output_csv)
        batch_total_ms = (time.perf_counter() - t1) * 1000.0

    batch_per_order_ms = batch_total_ms / len(df)

    # Parity check on representative rows (including high-value and delayed orders)
    indices = list(range(0, len(df), max(1, len(df) // n_parity)))[:n_parity]
    one_probs = np.array(
        [predict_one(df.iloc[i].to_dict()) for i in indices], dtype=np.float64
    )
    mem_batch_probs = batch_probs[indices]
    reread_df = pd.read_csv(output_csv)
    csv_probs = reread_df["refund_risk_prob"].to_numpy(dtype=np.float64)[indices]

    max_diff_mem = float(np.max(np.abs(mem_batch_probs - one_probs)))
    max_diff_csv = float(np.max(np.abs(csv_probs - mem_batch_probs)))

    assert np.allclose(mem_batch_probs, one_probs, rtol=0.0, atol=1e-9), (
        f"In-memory parity failed: max_diff={max_diff_mem}"
    )
    assert np.allclose(csv_probs, mem_batch_probs, rtol=0.0, atol=1e-6), (
        f"CSV re-read parity failed: max_diff={max_diff_csv}"
    )

    return {
        "n_orders": len(df),
        "n_single": n_single,
        "single_total_ms": single_total_ms,
        "single_mean_ms": single_mean_ms,
        "batch_total_ms": batch_total_ms,
        "batch_per_order_ms": batch_per_order_ms,
        "n_parity": len(indices),
        "max_diff_mem": max_diff_mem,
        "max_diff_csv": max_diff_csv,
    }


def main() -> None:
    """Run inference verification, benchmark, and parity assertions."""
    m1 = load_model("v1")
    m2 = load_model("v2")
    print("Loaded models:", type(m1).__name__, "and", type(m2).__name__)
    print("RISK_THRESHOLD:", RISK_THRESHOLD)

    res = run_benchmark_and_parity()
    print("\n=== BENCHMARK & PARITY ===")
    print(
        f"predict_one ({res['n_single']} warm calls): "
        f"total={res['single_total_ms']:.2f} ms, mean={res['single_mean_ms']:.4f} ms/order"
    )
    print(
        f"predict_batch ({res['n_orders']} orders incl. CSV I/O): "
        f"total={res['batch_total_ms']:.2f} ms, per_order={res['batch_per_order_ms']:.4f} ms/order"
    )
    print(
        f"Parity over {res['n_parity']} orders -> "
        f"max|batch - one|={res['max_diff_mem']:.3e} (<=1e-9), "
        f"max|csv - batch|={res['max_diff_csv']:.3e} (<=1e-6)"
    )


if __name__ == "__main__":
    main()
