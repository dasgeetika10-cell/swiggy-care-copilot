"""Data loading, auditing, EDA summaries, and cleaning for Swiggy Care Copilot."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

RAW_ORDERS_PATH = Path("data/raw/orders.csv")
RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
PROCESSED_DIR = Path("data/processed")
CLEAN_ORDERS_PATH = PROCESSED_DIR / "orders_clean.csv"
HIGH_VALUE_FENCES_PATH = PROCESSED_DIR / "high_value_fences.json"

EDA_COLS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]


def read_orders(path: str | Path = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Read an orders CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Read a tickets CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return shape, dtypes, missing counts, exact duplicate count, and numeric describe."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df.describe(),
    }


def compute_iqr_fences(series: pd.Series) -> dict[str, float]:
    """Compute Q1, Q3, IQR, and 1.5xIQR fences for a numeric series."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": q1 - 1.5 * iqr,
        "upper_fence": q3 + 1.5 * iqr,
    }


def parse_order_dates(series: pd.Series) -> pd.Series:
    """Parse order_date from datetime, %d-%m-%Y, or %Y-%m-%d explicitly."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype(str).str.strip()
    if text.str.match(r"^\d{2}-\d{2}-\d{4}$").all():
        return pd.to_datetime(text, format="%d-%m-%Y")
    if text.str.match(r"^\d{4}-\d{2}-\d{2}$").all():
        return pd.to_datetime(text, format="%Y-%m-%d")
    # Fall back per row across %d-%m-%Y and %Y-%m-%d when inputs mix raw and cleaned dates.
    parsed_dmy = pd.to_datetime(text, format="%d-%m-%Y", errors="coerce")
    parsed_ymd = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    combined = parsed_dmy.fillna(parsed_ymd)
    if combined.isna().any():
        bad = text[combined.isna()].iloc[0]
        raise ValueError(f"Unrecognized order_date format: {bad!r}")
    return combined


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate raw orders, parse order_date, impute missing values, and flag IQR high-value outliers."""
    # Keep the first occurrence of each exact duplicate row; impute missing cells from deduplicated medians.
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = parse_order_dates(out["order_date"])

    rating_median = float(out["restaurant_rating"].median())
    age_median = float(out["customer_age"].median())
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_median)
    out["customer_age"] = out["customer_age"].fillna(age_median)

    fences = compute_iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (
        (out["order_value_inr"] < fences["lower_fence"])
        | (out["order_value_inr"] > fences["upper_fence"])
    ).astype(bool)

    assert len(out) == 4000, f"Expected 4000 rows after cleaning, got {len(out)}"
    assert int(out.isna().sum().sum()) == 0, "Cleaned orders still contain missing values"
    assert out["order_id"].is_unique, "Cleaned orders contain duplicate order_id values"
    return out


def compute_eda_summary(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA summaries on deduplicated orders (before imputation for missingness fidelity)."""
    dedup = raw_df.drop_duplicates(keep="first").reset_index(drop=True).copy()

    five_num_rows = []
    outlier_rows = []
    for col in EDA_COLS:
        s = dedup[col].dropna()
        fences = compute_iqr_fences(s)
        skew = float(s.skew())
        n_low = int((s < fences["lower_fence"]).sum())
        n_high = int((s > fences["upper_fence"]).sum())
        five_num_rows.append(
            {
                "column": col,
                "n": int(len(s)),
                "min": float(s.min()),
                "q1": fences["q1"],
                "median": float(s.median()),
                "q3": fences["q3"],
                "max": float(s.max()),
                "skewness": skew,
                "abs_skewness": abs(skew),
            }
        )
        outlier_rows.append(
            {
                "column": col,
                "q1": fences["q1"],
                "q3": fences["q3"],
                "iqr": fences["iqr"],
                "lower_fence": fences["lower_fence"],
                "upper_fence": fences["upper_fence"],
                "below_lower": n_low,
                "above_upper": n_high,
                "total_outliers": n_low + n_high,
            }
        )

    five_num_df = pd.DataFrame(five_num_rows)
    outliers_df = pd.DataFrame(outlier_rows)

    numeric_cols = dedup.select_dtypes(include="number").columns.tolist()
    corr_series = (
        dedup[numeric_cols]
        .corr(numeric_only=True)["refund_requested"]
        .drop(labels=["refund_requested"])
    )
    corr_df = (
        corr_series.rename("correlation")
        .to_frame()
        .assign(abs_correlation=lambda d: d["correlation"].abs())
        .sort_values("abs_correlation", ascending=False)
        .reset_index()
        .rename(columns={"index": "column"})
    )

    groupby_tables = {}
    for col in ["city_tier", "payment_mode", "weather"]:
        grp = (
            dedup.groupby(col, as_index=False)
            .agg(
                orders=("refund_requested", "count"),
                refunds=("refund_requested", "sum"),
                refund_rate_pct=("refund_requested", lambda x: 100.0 * x.mean()),
            )
            .sort_values("refund_rate_pct", ascending=False)
            .reset_index(drop=True)
        )
        groupby_tables[col] = grp

    return {
        "dedup_rows": len(dedup),
        "unique_customers": int(dedup["customer_id"].nunique()),
        "refund_count": int(dedup["refund_requested"].sum()),
        "refund_rate_pct": float(100.0 * dedup["refund_requested"].mean()),
        "five_number": five_num_df,
        "outliers": outliers_df,
        "correlations": corr_df,
        "groupbys": groupby_tables,
        "rating_median": float(dedup["restaurant_rating"].median()),
        "rating_mean": float(dedup["restaurant_rating"].mean()),
        "age_median": float(dedup["customer_age"].median()),
        "age_mean": float(dedup["customer_age"].mean()),
        "dedup_missing": dedup.isna().sum(),
    }


def save_cleaned_outputs(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders and persist orders_clean.csv plus high_value_fences.json."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = clean_orders(raw_df)
    fences = compute_iqr_fences(clean_df["order_value_inr"])
    fences["flagged_count"] = int(clean_df["is_high_value_order"].sum())

    to_save = clean_df.copy()
    to_save["order_date"] = to_save["order_date"].dt.strftime("%Y-%m-%d")
    to_save.to_csv(CLEAN_ORDERS_PATH, index=False)

    # Save deduplicated IQR fences so single-order inference can reconstruct omitted high-value flags.
    with open(HIGH_VALUE_FENCES_PATH, "w", encoding="utf-8") as f:
        json.dump(fences, f, indent=2)
    return clean_df


def main() -> None:
    """Run audit, EDA, and cleaning on raw orders and print verified summaries."""
    raw_df = read_orders(RAW_ORDERS_PATH)
    tickets_df = read_tickets(RAW_TICKETS_PATH)
    audit = audit_orders(raw_df)
    eda = compute_eda_summary(raw_df)
    clean_df = save_cleaned_outputs(raw_df)

    print("=== RAW AUDIT ===")
    print("orders_shape:", audit["shape"])
    print("tickets_shape:", tickets_df.shape)
    print("duplicate_rows:", audit["duplicate_rows"])
    print("\n-- dtypes --")
    print(audit["dtypes"].to_string())
    print("\n-- raw missing values --")
    print(audit["missing_values"].to_string())
    print("\n-- dedup missing values --")
    print(eda["dedup_missing"].to_string())
    print("\n-- numeric describe --")
    print(audit["numeric_describe"].round(4).to_string())

    print("\n=== CLEANING SUMMARY ===")
    print("clean_shape:", clean_df.shape)
    print("unique_customers:", eda["unique_customers"])
    print("refund_count:", eda["refund_count"], f"({eda['refund_rate_pct']:.3f}%)")
    print("restaurant_rating median / mean:", eda["rating_median"], "/", round(eda["rating_mean"], 4))
    print("customer_age median / mean:", eda["age_median"], "/", round(eda["age_mean"], 4))
    with open(HIGH_VALUE_FENCES_PATH, "r", encoding="utf-8") as f:
        print("high_value_fences:", json.load(f))

    print("\n=== EDA (a) FIVE-NUMBER SUMMARY & SKEWNESS ===")
    print(eda["five_number"].round(4).to_string(index=False))

    print("\n=== EDA (b) 1.5xIQR OUTLIERS ===")
    print(eda["outliers"].round(4).to_string(index=False))

    print("\n=== EDA (c) CORRELATIONS WITH refund_requested ===")
    print(eda["correlations"].round(4).to_string(index=False))

    print("\n=== EDA (d) REFUND RATE GROUP-BYS ===")
    for col, tbl in eda["groupbys"].items():
        print(f"\n-- by {col} --")
        print(tbl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
