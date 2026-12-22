"""Refund-risk prediction helpers (Part B Step 3 and Part F).

RISK_THRESHOLD is written by src/train.py from the cost table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import build_features
from src.train import FEATURE_COLUMNS, make_model_matrix

RISK_THRESHOLD = 0.2

MODEL_PATHS = {
    "v1": Path("models/model_v1.pkl"),
    "v2": Path("models/model_v2.pkl"),
}
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")
SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

# Columns of a cleaned order that predict_one needs. refund_requested is the
# target and is never required. segment is added from customer_segments.csv.
REQUIRED_ORDER_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "order_hour",
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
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
]

_model_cache: dict[str, Any] = {}
_segment_lookup: dict[str, int] | None = None
_segmenter: dict | None = None


def load_model(version: str = "v2"):
    """Load models/model_v1.pkl or models/model_v2.pkl with joblib.

    Accepts "v1", "v2" (or "1"/"2"). Raises ValueError for any other version.
    """
    key = str(version).strip().lower()
    if key in {"1", "2"}:
        key = f"v{key}"
    if key not in MODEL_PATHS:
        raise ValueError(f"Unknown model version {version!r}; use 'v1' or 'v2'")
    path = MODEL_PATHS[key]
    if key not in _model_cache:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        _model_cache[key] = joblib.load(path)
    return _model_cache[key]


def _get_segment_lookup() -> dict[str, int]:
    global _segment_lookup
    if _segment_lookup is None:
        segments = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        _segment_lookup = {
            str(cid): int(seg)
            for cid, seg in zip(segments["customer_id"], segments["segment"])
        }
    return _segment_lookup


def _get_segmenter() -> dict | None:
    global _segmenter
    if _segmenter is None and SEGMENTER_PATH.exists():
        _segmenter = joblib.load(SEGMENTER_PATH)
    return _segmenter


def _assign_segments(df: pd.DataFrame) -> pd.Series:
    """Return a segment for each row by customer_id lookup.

    If a customer_id is not in customer_segments.csv, the saved K-Means
    segmenter assigns the segment from the three customer features.
    """
    lookup = _get_segment_lookup()
    assigned = df["customer_id"].astype(str).map(lookup)
    missing = assigned.isna()
    if missing.any():
        segmenter = _get_segmenter()
        if segmenter is None:
            raise ValueError(
                "Unknown customer_id and models/segmenter.pkl is not available"
            )
        raw = df.loc[missing, SEGMENT_FEATURES].astype(float)
        scaled = segmenter["scaler"].transform(raw)
        assigned.loc[missing] = segmenter["kmeans"].predict(scaled)
    return assigned.astype(int)


def _check_order_columns(columns) -> None:
    missing = [c for c in REQUIRED_ORDER_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"Missing required order columns: {missing}")


def _model_matrix(order_frame: pd.DataFrame) -> pd.DataFrame:
    """Build the 43-column model matrix from cleaned-order columns."""
    _check_order_columns(order_frame.columns)
    work = order_frame.drop(columns=["refund_requested"], errors="ignore").copy()
    work["segment"] = _assign_segments(work).to_numpy()
    features = build_features(work)
    matrix = make_model_matrix(features)
    return matrix[FEATURE_COLUMNS]


def predict_one(order_dict: dict) -> float:
    """Return the refund-risk probability for one cleaned order.

    order_dict holds the cleaned-order columns except refund_requested,
    including customer_id. The segment is looked up from
    data/processed/customer_segments.csv. The champion (v2) is used.
    """
    if not isinstance(order_dict, dict):
        raise ValueError("order_dict must be a dictionary")
    frame = pd.DataFrame([order_dict])
    matrix = _model_matrix(frame)
    model = load_model("v2")
    proba = model.predict_proba(matrix)[:, 1]
    return float(proba[0])


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path,
    version: str = "v2",
) -> pd.DataFrame:
    """Score a CSV of cleaned orders and write probabilities and flags.

    Reads input_csv, builds the Part A features and the segment for each
    order, predicts with load_model(version), writes order_id, risk_probability
    and risk_flag (1 when probability >= RISK_THRESHOLD) to output_csv, and
    returns the same table as a DataFrame.
    """
    frame = pd.read_csv(input_csv)
    _check_order_columns(frame.columns)
    matrix = _model_matrix(frame)
    model = load_model(version)
    proba = model.predict_proba(matrix)[:, 1]
    result = pd.DataFrame(
        {
            "order_id": frame["order_id"].to_numpy(),
            "risk_probability": proba.astype(float),
            "risk_flag": (proba >= RISK_THRESHOLD).astype(int),
        }
    )
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    """Check predict_batch against predict_one and time both modes (Part F).

    Agreement: the in-memory probabilities returned by predict_batch equal
    predict_one within 1e-9 on 20 orders; the re-read CSV matches within 1e-6.
    Timing: average of 100 predict_one calls and one predict_batch call over
    all 4,000 orders (read, features, predict and write).
    """
    import time

    input_csv = Path("data/processed/orders_clean.csv")
    check_csv = Path("data/processed/_predict_batch_check.csv")
    frame = pd.read_csv(input_csv, dtype={"order_id": str})
    assert len(frame) == 4000, f"Expected 4,000 orders, found {len(frame)}"

    # Warm up the model and the segment lookup before timing.
    predict_one(frame.iloc[0].drop(labels=["refund_requested"]).to_dict())

    batch_result = predict_batch(input_csv, check_csv)
    assert len(batch_result) == 4000
    assert list(batch_result.columns) == ["order_id", "risk_probability", "risk_flag"]
    batch_lookup = batch_result.set_index("order_id")["risk_probability"]

    # 20 orders: in-memory batch probabilities vs predict_one, tolerance 1e-9.
    sample = frame.iloc[:20].drop(columns=["refund_requested"])
    max_diff = max(
        abs(predict_one(row.to_dict()) - float(batch_lookup[row["order_id"]]))
        for _, row in sample.iterrows()
    )
    assert max_diff <= 1e-9, f"batch vs single difference too large: {max_diff}"

    # Re-read CSV of probabilities only needs to match within 1e-6.
    reread = pd.read_csv(check_csv, dtype={"order_id": str}).set_index("order_id")[
        "risk_probability"
    ]
    max_reread_diff = max(
        abs(float(batch_lookup[order_id]) - float(reread[order_id]))
        for order_id in batch_lookup.index[:20]
    )
    assert max_reread_diff <= 1e-6, f"re-read CSV difference too large: {max_reread_diff}"

    # Average time of 100 predict_one calls (single record, immediate result).
    one_rows = [
        frame.iloc[i].drop(labels=["refund_requested"]).to_dict() for i in range(100)
    ]
    assert all("refund_requested" not in row for row in one_rows)
    start = time.perf_counter()
    for row in one_rows:
        predict_one(row)
    one_total = time.perf_counter() - start
    one_avg_ms = one_total * 1000 / 100

    # Total time of one predict_batch call over all 4,000 orders.
    start = time.perf_counter()
    predict_batch(input_csv, check_csv)
    batch_total = time.perf_counter() - start
    batch_per_order_ms = batch_total * 1000 / 4000
    check_csv.unlink(missing_ok=True)

    print(f"Batch vs single max difference (20 orders): {max_diff:.3e}")
    print(f"Re-read CSV max difference: {max_reread_diff:.3e}")
    print(
        f"100 predict_one calls: total {one_total:.4f} s, "
        f"average {one_avg_ms:.2f} ms per call"
    )
    print(
        f"One predict_batch call (4,000 orders): total {batch_total:.4f} s, "
        f"{batch_per_order_ms:.4f} ms per order"
    )
    print("Batch vs real-time checks passed.")


if __name__ == "__main__":
    main()
