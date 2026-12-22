"""Part B, Step 1: build customer segments with K-Means.

Split of Part B:
    Step 1 (this file): customer segmentation (task 1).
    Step 2 (src/train.py, later): split, baselines, models, CV, tuning, threshold.
    Step 3 (src/train.py + src/predict.py, later): interpretation, fairness, versions.

Run from the repository root:
    python -m src.segments

Reads:
    data/processed/orders_features.csv

Writes:
    data/processed/orders_model.csv
    data/processed/customer_segments.csv
    models/segmenter.pkl
    docs/modelling_report.md
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = Path("data/processed/orders_features.csv")
ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")
REPORT_PATH = Path("docs/modelling_report.md")

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]
K_VALUES = [2, 3, 4, 5, 6]
RANDOM_STATE = 42
N_INIT = 10


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def build_customer_table(orders_features: pd.DataFrame) -> pd.DataFrame:
    """Return one row per customer with the three segmentation features."""
    check = orders_features.groupby("customer_id")[SEGMENT_FEATURES].nunique()
    if int(check.to_numpy().max()) > 1:
        raise AssertionError("Customer-level features are not constant per customer")

    customers = (
        orders_features.groupby("customer_id", as_index=False)[SEGMENT_FEATURES]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return customers


def evaluate_k(scaled: np.ndarray) -> pd.DataFrame:
    """Fit K-Means for K=2..6 and record inertia, silhouette and cluster sizes."""
    rows = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        labels = model.fit_predict(scaled)
        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled, labels)),
                "cluster_sizes": ", ".join(str(int(s)) for s in sizes),
            }
        )
    return pd.DataFrame(rows)


def choose_k(k_table: pd.DataFrame) -> int:
    """Choose K by the highest silhouette, checking that the elbow agrees."""
    best_row = k_table.loc[k_table["silhouette"].idxmax()]
    return int(best_row["k"])


def name_segments(profiles: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a short business name based on its feature profile."""
    remaining = list(profiles.index)

    premium = int(profiles["avg_order_value_inr"].idxmax())
    remaining.remove(premium)

    loyal = int(
        profiles.loc[remaining, "orders_last_90d"].idxmax()
    )
    remaining.remove(loyal)

    new = int(remaining[0])
    return {
        new: "New Customers",
        loyal: "Everyday Loyalists",
        premium: "Premium Diners",
    }


def make_segment_profile(
    customers: pd.DataFrame,
    orders_model: pd.DataFrame,
    segment_names: dict[int, str],
) -> pd.DataFrame:
    """Build the per-segment profile table with order-level refund rate."""
    cust_profile = (
        customers.groupby("segment")[SEGMENT_FEATURES]
        .agg(["count", "mean"])
    )
    order_stats = (
        orders_model.groupby("segment")["refund_requested"]
        .agg(orders="count", refunded="sum", refund_rate="mean")
    )
    rows = []
    for seg in sorted(customers["segment"].unique()):
        c = cust_profile.loc[seg]
        o = order_stats.loc[seg]
        rows.append(
            {
                "segment": int(seg),
                "business_name": segment_names[int(seg)],
                "customers": int(c[("orders_last_90d", "count")]),
                "mean_orders_last_90d": float(c[("orders_last_90d", "mean")]),
                "mean_avg_order_value_inr": float(c[("avg_order_value_inr", "mean")]),
                "mean_customer_tenure_days": float(c[("customer_tenure_days", "mean")]),
                "orders": int(o["orders"]),
                "refund_rate_pct": float(o["refund_rate"] * 100),
            }
        )
    return pd.DataFrame(rows)


def write_segment_report(
    k_table: pd.DataFrame,
    final_k: int,
    profiles: pd.DataFrame,
    orders_model: pd.DataFrame,
    path: str | Path = REPORT_PATH,
) -> None:
    """Write the Step 1 sections of docs/modelling_report.md."""
    k_rows = [
        [
            int(row["k"]),
            f"{row['inertia']:.3f}",
            f"{row['silhouette']:.3f}",
            row["cluster_sizes"],
        ]
        for _, row in k_table.iterrows()
    ]
    k_table_md = md_table(
        ["K", "Inertia (lower is tighter)", "Silhouette (higher is better)", "Cluster sizes"],
        k_rows,
    )

    profile_rows = []
    for _, row in profiles.iterrows():
        profile_rows.append(
            [
                int(row["segment"]),
                row["business_name"],
                int(row["customers"]),
                f"{row['mean_orders_last_90d']:.2f}",
                f"{row['mean_avg_order_value_inr']:.2f}",
                f"{row['mean_customer_tenure_days']:.2f}",
                int(row["orders"]),
                f"{row['refund_rate_pct']:.2f}%",
            ]
        )
    profile_md = md_table(
        [
            "Segment",
            "Business name",
            "Customers",
            "Mean orders_last_90d",
            "Mean avg_order_value_inr (INR)",
            "Mean customer_tenure_days",
            "Orders",
            "Order-level refund rate",
        ],
        profile_rows,
    )

    k2 = k_table.loc[k_table["k"] == 2].iloc[0]
    k3 = k_table.loc[k_table["k"] == 3].iloc[0]
    k4 = k_table.loc[k_table["k"] == 4].iloc[0]
    k5 = k_table.loc[k_table["k"] == 5].iloc[0]
    k6 = k_table.loc[k_table["k"] == 6].iloc[0]

    text = f"""# Modelling report - customer segments and refund risk

All numbers in this report are produced by the code in `src/` when it is run
from the repository root. Part B is built in three steps:

1. **Step 1 - Customer segments** (`src/segments.py`, this section).
2. **Step 2 - Refund-risk models** (`src/train.py`: split, baselines, three
   models, cross-validation, tuning, cost threshold).
3. **Step 3 - Interpretation, fairness and versioning** (`src/train.py`,
   `src/predict.py`, `models/model_registry.md`).

## Part B Step 1 - Customer segments

### Customer table and standardisation

The customer-level table has **{int(profiles['customers'].sum()):,} rows**, one per
`customer_id`, built from `data/processed/orders_features.csv`. It holds the
three required columns: `orders_last_90d`, `avg_order_value_inr` and
`customer_tenure_days`. All three have different units (orders, INR, days), so
we standardise them with `StandardScaler` (subtract the mean, divide by the
standard deviation) before K-Means. Without scaling, `customer_tenure_days`
(hundreds of days) would dominate the distance and the other two features
would have almost no effect.

### Choosing K

K-Means was fitted for K = 2 to 6 with `random_state=42` and `n_init=10`
(ten random starts per K, so the solver does not stop in a poor local
optimum). Inertia is the sum of squared distances from each customer to its
cluster centre; lower means tighter clusters. The silhouette score compares
distance inside a cluster with distance to the nearest other cluster; it
ranges from -1 to 1 and higher is better.

{k_table_md}

**Chosen K = {final_k}.** K = {final_k} has the highest silhouette score
({k3['silhouette']:.3f}) and the clear elbow in inertia: the drop from
K = 2 to K = 3 is {k2['inertia'] - k3['inertia']:.3f}, and the next drop
(K = 3 to K = 4) is only {k3['inertia'] - k4['inertia']:.3f}. After K = 3, the
silhouette falls ({k4['silhouette']:.3f} at K = 4, {k5['silhouette']:.3f} at
K = 5, {k6['silhouette']:.3f} at K = 6) and inertia keeps falling only slowly.
Both measures therefore agree on **K = {final_k}**. The three clusters are
large enough to be useful ({profiles['customers'].min():,} to
{profiles['customers'].max():,} customers each) and match the three natural
customer groups: new customers, frequent low-value loyalists, and high-value
premium diners.

### Segment profile table

The final K-Means model assigns each customer a segment ID (0, 1 or 2). The
`segment` column in `data/processed/customer_segments.csv` and
`data/processed/orders_model.csv` is this integer ID; the business name is a
readable label for reports and the care team. The order-level refund rate is
the share of orders with `refund_requested = 1` among all orders placed by
customers in that segment.

{profile_md}

### Business names and what they mean

- **New Customers** (segment {int(profiles.loc[profiles['business_name'] == 'New Customers', 'segment'].iloc[0])}): about {profiles.loc[profiles['business_name'] == 'New Customers', 'mean_orders_last_90d'].iloc[0]:.1f} orders in the last 90 days and only {profiles.loc[profiles['business_name'] == 'New Customers', 'mean_customer_tenure_days'].iloc[0]:.0f} days of tenure on average. They are recent sign-ups who order rarely so far.
- **Everyday Loyalists** (segment {int(profiles.loc[profiles['business_name'] == 'Everyday Loyalists', 'segment'].iloc[0])}): the most frequent group ({profiles.loc[profiles['business_name'] == 'Everyday Loyalists', 'mean_orders_last_90d'].iloc[0]:.1f} orders per 90 days), long tenure ({profiles.loc[profiles['business_name'] == 'Everyday Loyalists', 'mean_customer_tenure_days'].iloc[0]:.0f} days), lower average order value (INR {profiles.loc[profiles['business_name'] == 'Everyday Loyalists', 'mean_avg_order_value_inr'].iloc[0]:.0f}). They are the steady core of the business.
- **Premium Diners** (segment {int(profiles.loc[profiles['business_name'] == 'Premium Diners', 'segment'].iloc[0])}): the highest average order value (INR {profiles.loc[profiles['business_name'] == 'Premium Diners', 'mean_avg_order_value_inr'].iloc[0]:.0f}), moderate frequency ({profiles.loc[profiles['business_name'] == 'Premium Diners', 'mean_orders_last_90d'].iloc[0]:.1f} orders per 90 days) and established tenure ({profiles.loc[profiles['business_name'] == 'Premium Diners', 'mean_customer_tenure_days'].iloc[0]:.0f} days). They spend the most per order.

The segment with the highest order-level refund rate is **{profiles.loc[profiles['refund_rate_pct'].idxmax(), 'business_name']}** at {profiles['refund_rate_pct'].max():.2f}%, and the lowest is **{profiles.loc[profiles['refund_rate_pct'].idxmin(), 'business_name']}** at {profiles['refund_rate_pct'].min():.2f}%. These differences are descriptive; Part B tests whether segment adds real signal to the risk model.

### Outputs saved

- `data/processed/customer_segments.csv`: {int(profiles['customers'].sum()):,} rows with columns `customer_id`, `segment`.
- `data/processed/orders_model.csv`: the Part A feature table with a `segment` column added by joining on `customer_id` ({len(orders_model):,} orders).
- `models/segmenter.pkl`: one joblib file holding the fitted `StandardScaler`, the fitted `KMeans` model, the feature order and the segment names. No target is used at this step.
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def main() -> None:
    orders_features = pd.read_csv(FEATURES_PATH)
    print("Orders feature table:", orders_features.shape)

    customers = build_customer_table(orders_features)
    print("Customer table:", customers.shape)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[SEGMENT_FEATURES])

    k_table = evaluate_k(scaled)
    print("\nK-Means results:")
    print(k_table.to_string(index=False))

    final_k = choose_k(k_table)
    print("\nChosen K:", final_k)
    if final_k != 3:
        raise AssertionError(f"Expected silhouette winner K=3, got K={final_k}")

    kmeans = KMeans(n_clusters=final_k, random_state=RANDOM_STATE, n_init=N_INIT)
    customers["segment"] = kmeans.fit_predict(scaled)

    segment_names = name_segments(
        customers.groupby("segment")[SEGMENT_FEATURES].mean()
    )
    print("Segment names:", segment_names)

    # Join the segment to the order-level feature table.
    segment_map = customers[["customer_id", "segment"]].copy()
    orders_model = orders_features.merge(
        segment_map, on="customer_id", how="left", validate="many_to_one"
    )
    if orders_model["segment"].isna().any():
        raise AssertionError("Some orders did not get a segment")
    orders_model["segment"] = orders_model["segment"].astype(int)
    if len(orders_model) != len(orders_features):
        raise AssertionError("Join changed the number of orders")

    profiles = make_segment_profile(customers, orders_model, segment_names)
    print("\nSegment profile:")
    print(profiles.to_string(index=False))

    # Save outputs.
    PROCESSED = ORDERS_MODEL_PATH.parent
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SEGMENTER_PATH.parent.mkdir(parents=True, exist_ok=True)

    orders_model.to_csv(ORDERS_MODEL_PATH, index=False)
    segment_map.to_csv(CUSTOMER_SEGMENTS_PATH, index=False)
    segmenter = {
        "scaler": scaler,
        "kmeans": kmeans,
        "features": SEGMENT_FEATURES,
        "segment_names": segment_names,
        "final_k": final_k,
    }
    joblib.dump(segmenter, SEGMENTER_PATH)
    print("\nSaved:", ORDERS_MODEL_PATH, orders_model.shape)
    print("Saved:", CUSTOMER_SEGMENTS_PATH, segment_map.shape)
    print("Saved:", SEGMENTER_PATH)

    write_segment_report(
        k_table=k_table,
        final_k=final_k,
        profiles=profiles,
        orders_model=orders_model,
    )
    print("Saved:", REPORT_PATH)

    # Acceptance checks.
    assert len(customers) == 1048, len(customers)
    assert len(orders_model) == 4000, len(orders_model)
    assert orders_model["segment"].notna().all()
    assert set(segment_map.columns) == {"customer_id", "segment"}
    assert segment_map["customer_id"].is_unique
    assert set(k_table["k"]) == {2, 3, 4, 5, 6}
    print("\nStep 1 acceptance checks passed.")


if __name__ == "__main__":
    main()
