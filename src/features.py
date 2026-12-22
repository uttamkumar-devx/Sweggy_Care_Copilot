"""Part A: feature engineering for cleaned orders.

Run from the repository root:
    python -m src.features

Writes:
    data/processed/orders_features.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN_PATH = Path("data/processed/orders_clean.csv")
FEATURES_PATH = Path("data/processed/orders_features.csv")

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Manual bin edges that cover the full observed range of delivery_distance_km.
DISTANCE_BINS = [0, 2, 4, 6, 8, 10, 12, np.inf]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-8 km", "8-10 km", "10-12 km", "12+ km"]

NOMINAL_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "North Indian",
        "South Indian",
        "Biryani",
        "Fast Food",
        "Desserts",
        "Chinese",
    ],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}

# Every one-hot column that build_features always returns, in a fixed order.
ONE_HOT_COLUMNS = [
    f"{col}_{level}" for col, levels in NOMINAL_LEVELS.items() for level in levels
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the Part A feature table from cleaned orders.

    The input must have the cleaned-order columns (including order_date,
    membership_level and the four nominal columns). refund_requested is kept
    when it is present so a single new order can be scored without a target.
    """
    out = df.copy()

    # Date-time features. Accept a datetime column, or parse the saved
    # DD-MM-YYYY text form.
    if pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        order_dates = out["order_date"]
    else:
        order_dates = pd.to_datetime(out["order_date"], dayfirst=True)
    out["order_month"] = order_dates.dt.month
    out["order_dayofweek"] = order_dates.dt.day_of_week  # Monday=0, Sunday=6
    out["is_weekend"] = order_dates.dt.day_of_week >= 5

    # Derived numeric features.
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    # Binned delivery distance. The last edge is infinity, so every row lands
    # in a band and distance_band never has missing values.
    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        right=False,
    )

    # Ordinal membership encoding: Basic < Silver < Gold.
    out["membership_level_code"] = (
        out["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    )

    # One-hot encoding for the nominal columns, with fixed category levels so
    # that a single-row frame (for predict_one) gets the same columns.
    temp = pd.DataFrame(index=out.index)
    for col, levels in NOMINAL_LEVELS.items():
        temp[col] = pd.Categorical(out[col], categories=levels)
    dummies = pd.get_dummies(
        temp, columns=list(NOMINAL_LEVELS), prefix=list(NOMINAL_LEVELS), dtype=int
    )
    dummies = dummies.reindex(columns=ONE_HOT_COLUMNS, fill_value=0)
    out = pd.concat([out, dummies], axis=1)

    return out


def main() -> None:
    # Read the cleaned table; order_date is stored as DD-MM-YYYY text.
    clean = pd.read_csv(CLEAN_PATH)
    features = build_features(clean)

    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_PATH, index=False)

    print("Features shape:", features.shape)
    print("Columns:")
    for col in features.columns:
        print(" -", col)
    print("Missing cells:", int(features.isna().sum().sum()))
    print("distance_band missing:", int(features["distance_band"].isna().sum()))
    print("distance_band counts:")
    print(features["distance_band"].value_counts().sort_index().to_string())
    print("membership_level_code mapping: Basic=0, Silver=1, Gold=2")
    print("Saved:", FEATURES_PATH)

    # Quick acceptance checks.
    required = [
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
        "customer_id",
        "order_id",
        "refund_requested",
    ] + ONE_HOT_COLUMNS
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise AssertionError(f"Missing required feature columns: {missing}")
    if features["distance_band"].isna().any():
        raise AssertionError("distance_band has missing values")
    if not (
        features.loc[features["membership_level"] == "Basic", "membership_level_code"].eq(0).all()
        and features.loc[features["membership_level"] == "Silver", "membership_level_code"].eq(1).all()
        and features.loc[features["membership_level"] == "Gold", "membership_level_code"].eq(2).all()
    ):
        raise AssertionError("membership_level_code order is wrong")
    print("All feature acceptance checks passed.")


if __name__ == "__main__":
    main()
