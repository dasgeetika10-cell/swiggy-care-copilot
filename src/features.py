"""Feature engineering for Swiggy Care Copilot orders."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import CLEAN_ORDERS_PATH, PROCESSED_DIR, parse_order_dates

FEATURES_PATH = PROCESSED_DIR / "orders_features.csv"

DISTANCE_EDGES = [0.0, 3.0, 6.0, 10.0, float("inf")]
DISTANCE_LABELS = ["0-3 km", "3-6 km", "6-10 km", "10+ km"]

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}

NOMINAL_CATEGORIES: dict[str, list[str]] = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic date, derived, binned, ordinal, and one-hot features without scaling."""
    out = df.copy()
    dates = parse_order_dates(out["order_date"])
    out["order_date"] = dates.dt.strftime("%Y-%m-%d")

    # Date-time features
    out["order_month"] = dates.dt.month.astype(int)
    out["order_dayofweek"] = dates.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Derived delivery and monetary features
    if (out["promised_eta_min"] <= 0).any():
        raise ValueError("promised_eta_min must be strictly positive")
    if (out["items_count"] < 1).any():
        raise ValueError("items_count must be at least 1")
    if (out["delivery_distance_km"] < 0).any():
        raise ValueError("delivery_distance_km must be nonnegative")

    out["delay_min"] = (out["actual_delivery_min"] - out["promised_eta_min"]).astype(int)
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Distance bands covering [0, inf)
    # Start at 0 with include_lowest=True and end at inf so unseen finite distances never yield NaN.
    band = pd.cut(
        out["delivery_distance_km"].astype(float),
        bins=DISTANCE_EDGES,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=True,
    )
    if band.isna().any():
        raise ValueError("Unassigned delivery_distance_km encountered during binning")
    out["distance_band"] = band.astype(str)

    # Ordinal encoding: Basic < Silver < Gold
    if not out["membership_level"].isin(MEMBERSHIP_MAP).all():
        unknown = set(out["membership_level"].unique()) - set(MEMBERSHIP_MAP)
        raise ValueError(f"Unknown membership_level values: {sorted(unknown)}")
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    # Stable one-hot columns (drop_first=False) while retaining original nominal labels for reporting
    # Keep the original city_tier column intact alongside its dummies for Part B fairness, and defer scaling to Part B.
    for col, categories in NOMINAL_CATEGORIES.items():
        if not out[col].isin(categories).all():
            unknown = set(out[col].unique()) - set(categories)
            raise ValueError(f"Unknown values in {col}: {sorted(unknown)}")
        for cat in categories:
            out[f"{col}_{cat}"] = (out[col] == cat).astype(int)

    return out


def main() -> None:
    """Read cleaned orders, build features, verify invariants, and save orders_features.csv."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = pd.read_csv(CLEAN_ORDERS_PATH)
    features_df = build_features(clean_df)
    features_df.to_csv(FEATURES_PATH, index=False)

    print("orders_features shape:", features_df.shape)
    print("missing cells:", int(features_df.isna().sum().sum()))
    print("\ndistance_band counts:")
    print(features_df["distance_band"].value_counts().reindex(DISTANCE_LABELS).to_string())
    print("\nmembership_level_code mapping check:")
    print(
        features_df[["membership_level", "membership_level_code"]]
        .drop_duplicates()
        .sort_values("membership_level_code")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
