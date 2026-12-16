"""Customer segmentation with K-Means for Swiggy Care Copilot."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Silence Windows joblib/wmic physical-core lookup warnings during K-Means calls.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

FEATURES_PATH = Path("data/processed/orders_features.csv")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
SEGMENT_LABELS = [
    "Frequent Value Regulars",
    "High-Spend Loyalists",
    "New Occasional",
]
CHOSEN_K = 3


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level rows into one verified row per customer_id."""
    # Ensure customer-level attributes agree across repeated orders before collapsing with .first().
    agreement = orders_df.groupby("customer_id")[SEG_COLS].nunique()
    if not bool((agreement == 1).all().all()):
        raise ValueError("Customer attributes disagree across repeated orders")
    return orders_df.groupby("customer_id", as_index=False)[SEG_COLS].first()


def evaluate_k_range(
    scaled_features: Any, k_values: range = range(2, 7)
) -> pd.DataFrame:
    """Evaluate K-Means inertia and silhouette scores for K=2..6."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_features)
        rows.append(
            {
                "K": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(scaled_features, labels)),
            }
        )
    return pd.DataFrame(rows)


def name_clusters_from_centers(customers_df: pd.DataFrame) -> dict[int, str]:
    """Deterministically map numeric cluster IDs to business segment names."""
    cluster_means = customers_df.groupby("cluster_id")[SEG_COLS].mean()
    freq_id = int(cluster_means["orders_last_90d"].idxmax())
    high_aov_id = int(cluster_means["avg_order_value_inr"].idxmax())
    remaining = [int(cid) for cid in cluster_means.index if cid not in (freq_id, high_aov_id)]
    if len(remaining) != 1 or freq_id == high_aov_id:
        raise ValueError(f"Ambiguous cluster means for naming: {cluster_means.to_dict()}")
    return {
        freq_id: "Frequent Value Regulars",
        high_aov_id: "High-Spend Loyalists",
        remaining[0]: "New Occasional",
    }


def assign_segment_from_attributes(
    orders_last_90d: float,
    avg_order_value_inr: float,
    customer_tenure_days: float,
    segmenter: dict[str, Any],
) -> str:
    """Assign a segment name to an unseen customer using the saved segmenter artifact."""
    row = pd.DataFrame(
        [
            {
                "orders_last_90d": float(orders_last_90d),
                "avg_order_value_inr": float(avg_order_value_inr),
                "customer_tenure_days": float(customer_tenure_days),
            }
        ]
    )[segmenter["feature_cols"]]
    scaled = segmenter["scaler"].transform(row)
    cluster_id = int(segmenter["kmeans"].predict(scaled)[0])
    return str(segmenter["cluster_name_map"][cluster_id])


def run_segmentation(
    features_path: Path = FEATURES_PATH,
    customer_segments_path: Path = CUSTOMER_SEGMENTS_PATH,
    orders_model_path: Path = ORDERS_MODEL_PATH,
    segmenter_path: Path = SEGMENTER_PATH,
) -> dict[str, Any]:
    """Fit customer segmentation, persist outputs, and return evaluation tables."""
    orders_df = pd.read_csv(features_path)
    customers_df = build_customer_table(orders_df)

    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(customers_df[SEG_COLS])
    k_eval = evaluate_k_range(scaled_x)

    kmeans = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
    customers_df["cluster_id"] = kmeans.fit_predict(scaled_x)
    name_map = name_clusters_from_centers(customers_df)
    customers_df["segment"] = customers_df["cluster_id"].map(name_map)

    customer_segments = customers_df[["customer_id", "segment"]].copy()
    # Enforce many_to_one so duplicate customer_id rows in customer_segments fail loudly.
    orders_model = orders_df.merge(
        customer_segments,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    assert len(customers_df) == 1048, f"Expected 1048 customers, got {len(customers_df)}"
    assert len(orders_model) == 4000, f"Expected 4000 orders, got {len(orders_model)}"
    assert int(orders_model["segment"].isna().sum()) == 0, "Orders contain missing segment"
    assert "city_tier" in orders_model.columns, "city_tier must be preserved for fairness"

    cust_profile = customers_df.groupby("segment", as_index=False).agg(
        customers=("customer_id", "count"),
        mean_orders_last_90d=("orders_last_90d", "mean"),
        mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
        mean_customer_tenure_days=("customer_tenure_days", "mean"),
    )
    order_profile = orders_model.groupby("segment", as_index=False).agg(
        orders=("order_id", "count"),
        refund_rate_pct=("refund_requested", lambda s: 100.0 * s.mean()),
    )
    profile_df = (
        cust_profile.merge(order_profile, on="segment", validate="one_to_one")
        .sort_values("customers", ascending=False)
        .reset_index(drop=True)
    )

    customer_segments_path.parent.mkdir(parents=True, exist_ok=True)
    orders_model_path.parent.mkdir(parents=True, exist_ok=True)
    segmenter_path.parent.mkdir(parents=True, exist_ok=True)

    customer_segments.to_csv(customer_segments_path, index=False)
    orders_model.to_csv(orders_model_path, index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "cluster_name_map": name_map,
            "feature_cols": SEG_COLS,
            "segment_labels": SEGMENT_LABELS,
        },
        segmenter_path,
    )

    return {
        "k_eval": k_eval,
        "name_map": name_map,
        "profile": profile_df,
        "n_customers": len(customer_segments),
        "n_orders": len(orders_model),
    }


def main() -> None:
    """Run customer segmentation and print K evaluation and profile tables."""
    res = run_segmentation()
    print("=== K-MEANS SELECTION (K=2..6) ===")
    print(res["k_eval"].round(4).to_string(index=False))
    print("\nChosen K:", CHOSEN_K)
    print("Cluster ID -> Business Name:", res["name_map"])
    print("\n=== SEGMENT PROFILE TABLE ===")
    print(res["profile"].round(2).to_string(index=False))
    print(
        f"\nSaved {res['n_customers']} customer segments and {res['n_orders']} model orders."
    )


if __name__ == "__main__":
    main()
