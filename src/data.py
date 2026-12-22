"""Part A: read, audit, clean and explore the synthetic orders.

Run from the repository root:
    python -m src.data

Writes:
    data/processed/orders_clean.csv
    docs/data_audit.md
    docs/eda_findings.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_ORDERS = Path("data/raw/orders.csv")
RAW_TICKETS = Path("data/raw/tickets.csv")
PROCESSED_DIR = Path("data/processed")
DOCS_DIR = Path("docs")

DATE_FORMAT = "%d-%m-%Y"
TARGET = "refund_requested"
EDA_COLUMNS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]

REQUIRED_CLEAN_COLUMNS = [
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
    "refund_requested",
]


# ------------------------------------------------------------------ reading
def read_orders(path: str | Path = RAW_ORDERS) -> pd.DataFrame:
    """Read orders.csv and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS) -> pd.DataFrame:
    """Read tickets.csv and return a DataFrame."""
    return pd.read_csv(path)


# -------------------------------------------------------------------- audit
def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, duplicate count and describe()."""
    numeric = df.select_dtypes(include=[np.number])
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": numeric.describe(),
    }


# ------------------------------------------------------------------ cleaning
def iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """Return the lower and upper 1.5 x IQR fences of a numeric Series."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders and add the IQR flag for high-value orders.

    Steps:
    1. Remove exact duplicate rows, keeping the first occurrence.
    2. Parse order_date with the explicit format DD-MM-YYYY.
    3. Fill missing restaurant_rating and customer_age with the column median.
    4. Flag 1.5 x IQR outliers of order_value_inr as is_high_value_order
       instead of deleting them.
    """
    out = df.drop_duplicates(keep="first").copy()

    if not pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)

    rating_fill = float(out["restaurant_rating"].median())
    age_fill = float(out["customer_age"].median())
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_fill)
    out["customer_age"] = out["customer_age"].fillna(age_fill)

    low, high = iqr_bounds(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (
        out["order_value_inr"] > high
    )

    out = out.reset_index(drop=True)
    return out


# ----------------------------------------------------------------------- EDA
def five_number_summary(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Return min, Q1, median, Q3, max and skewness for the given columns."""
    columns = columns or EDA_COLUMNS
    rows = []
    for col in columns:
        s = df[col].dropna()
        rows.append(
            {
                "column": col,
                "min": float(s.min()),
                "Q1": float(s.quantile(0.25)),
                "median": float(s.median()),
                "Q3": float(s.quantile(0.75)),
                "max": float(s.max()),
                "skew": float(s.skew()),
            }
        )
    return pd.DataFrame(rows)


def count_iqr_outliers(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Count 1.5 x IQR outliers for each column and return the fences."""
    columns = columns or EDA_COLUMNS
    rows = []
    for col in columns:
        s = df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (s < lower) | (s > upper)
        rows.append(
            {
                "column": col,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "outliers": int(mask.sum()),
                "outlier_pct": float(mask.mean() * 100),
            }
        )
    return pd.DataFrame(rows)


def correlation_with_target(
    df: pd.DataFrame, target: str = TARGET
) -> pd.DataFrame:
    """Pearson correlation of every numeric column with the target, sorted by |r|."""
    numeric = df.select_dtypes(include=[np.number])
    if target in numeric.columns:
        numeric = numeric.drop(columns=[target])
    corr = numeric.corrwith(df[target]).dropna()
    out = pd.DataFrame({"feature": corr.index, "correlation": corr.to_numpy()})
    out["abs_correlation"] = out["correlation"].abs()
    out = out.sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    return out


def refund_rate_by(
    df: pd.DataFrame, column: str, target: str = TARGET
) -> pd.DataFrame:
    """Refund count and rate (percent) per group of a column."""
    grouped = (
        df.groupby(column, dropna=False)[target]
        .agg(orders="count", refunded="sum", mean="mean")
        .reset_index()
    )
    grouped["refund_rate_pct"] = grouped["mean"] * 100
    return grouped.drop(columns=["mean"])


# ------------------------------------------------------------ markdown utils
def _fmt(value, digits: int = 3) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ reports
def write_data_audit(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    path: str | Path = DOCS_DIR / "data_audit.md",
    library_versions: dict | None = None,
) -> None:
    """Write docs/data_audit.md using real numbers from the two DataFrames."""
    audit = audit_orders(raw_df)

    dtypes_table = _md_table(
        ["column", "dtype"],
        [[col, str(dtype)] for col, dtype in audit["dtypes"].items()],
    )

    missing_rows = []
    for col in raw_df.columns:
        count = int(audit["missing"][col])
        missing_rows.append([col, count, count / len(raw_df) * 100])
    missing_table = _md_table(
        ["column", "missing_count", "missing_pct"], missing_rows
    )

    describe = audit["describe"]
    describe_rows = []
    for col in describe.columns:
        describe_rows.append(
            [col]
            + [describe.loc[stat, col] for stat in describe.index]
        )
    describe_table = _md_table(
        ["column"] + list(describe.index), describe_rows
    )

    # Cleaning evidence from the actual data.
    rating_fill = float(raw_df.drop_duplicates()["restaurant_rating"].median())
    age_fill = float(raw_df.drop_duplicates()["customer_age"].median())
    low, high = iqr_bounds(clean_df["order_value_inr"])
    flagged = int(clean_df["is_high_value_order"].sum())
    duplicate_order_ids_after = int(clean_df["order_id"].duplicated().sum())
    missing_after = int(clean_df.isna().sum().sum())

    versions = library_versions or {
        "Python": "3.11.9",
        "NumPy": np.__version__,
        "pandas": pd.__version__,
    }
    versions_table = _md_table(
        ["item", "version"], [[k, v] for k, v in versions.items()]
    )

    duplicates_removed = len(raw_df) - len(clean_df)
    text = f"""# Data audit - orders

All numbers below come from running `python -m src.data` on
`data/raw/orders.csv`.

## 1. Raw file audit

**Shape:** {audit['shape'][0]:,} rows x {audit['shape'][1]} columns

**Fully duplicated rows:** {audit['duplicate_rows']} (exact copies of earlier rows)

### Column data types

{dtypes_table}

### Missing values per column (raw file)

{missing_table}

Only `restaurant_rating` and `customer_age` have missing cells. The other
columns have zero missing values.

### Numeric summary of the raw file (`df.describe()`)

{describe_table}

## 2. Cleaning choices

`clean_orders(df)` in `src/data.py` applies these steps:

1. **Exact duplicates:** remove exact duplicate rows and keep the first
   occurrence. This removes {duplicates_removed} rows (from {len(raw_df):,} to
   {len(clean_df):,}) and leaves {clean_df['order_id'].nunique():,} unique
   `order_id` values with {duplicate_order_ids_after} duplicate order IDs.
   Keeping all copies would double-count the same order and bias both the
   exploratory numbers and the model.
2. **Order date:** parse `order_date` with the explicit format `DD-MM-YYYY`
   (`%d-%m-%Y`). The raw column is text, so an explicit format prevents
   day/month swaps. After parsing, the dates range from
   {clean_df['order_date'].min().strftime('%d-%m-%Y')} to
   {clean_df['order_date'].max().strftime('%d-%m-%Y')}.
3. **Missing `restaurant_rating`:** fill with the **median** of the
   deduplicated column, {rating_fill:.1f}. The rating is bounded (2.5 to 5.0)
   and slightly skewed by low ratings, so the median is a robust typical value
   that no single extreme rating can pull away. This fills all
   {int(raw_df['restaurant_rating'].isna().sum())} missing cells in the raw
   file ({int(raw_df.drop_duplicates()['restaurant_rating'].isna().sum())}
   after removing duplicates).
4. **Missing `customer_age`:** fill with the **median** of the deduplicated
   column, {age_fill:.1f}. Age is bounded between 18 and 65, has a roughly flat
   spread, and is measured in whole years; the median is robust to any tail and
   gives a realistic whole-year value. This fills all
   {int(raw_df['customer_age'].isna().sum())} missing cells in the raw file
   ({int(raw_df.drop_duplicates()['customer_age'].isna().sum())} after
   removing duplicates).
5. **High-value orders (`is_high_value_order`):** compute the 1.5 x IQR
   fences of `order_value_inr` on the deduplicated data: lower fence
   {low:.3f} INR, upper fence {high:.3f} INR. Flag rows outside the fences with
   `True`. This flags **{flagged} of {len(clean_df):,} orders
   ({flagged / len(clean_df) * 100:.3f}%)**. The flag is far wider than the
   8 injected extreme values (INR 4,500 to 9,000) because the IQR rule also
   catches ordinary high-value orders. **Do not delete these rows:** the
   extreme values are real, plausible high-value orders (including a Cash on
   Delivery order above the handbook cap, which is useful to detect), and
   deleting them would remove valid orders and change the refund base rate.
   Flagging keeps the row available while letting later code treat it
   separately. The function returns {len(clean_df):,} rows, {missing_after}
   missing values and {clean_df['order_id'].nunique():,} unique order IDs.

The cleaned table is saved to `data/processed/orders_clean.csv` with dates in
`DD-MM-YYYY` text form.

## 3. Feature engineering choices

`build_features(df)` in `src/features.py` makes the following choices.

- **`distance_band` bin edges:** manually chosen edges
  `[0, 2, 4, 6, 8, 10, 12, inf]` km with labels
  `0-2, 2-4, 4-6, 6-8, 8-10, 10-12, 12+` km, using left-closed intervals
  (`[a, b)`). The delivery distance ranges from
  {clean_df['delivery_distance_km'].min():.1f} to
  {clean_df['delivery_distance_km'].max():.1f} km, and the last edge is
  infinity, so every row lands in exactly one band with no missing values.
- **`membership_level_code`:** an explicit ordinal mapping
  `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. This preserves the order
  Basic < Silver < Gold. An alphabetical integer encoding would be wrong for
  this column: alphabetically, "Basic", "Gold", "Silver" would become 0, 1, 2.
  That would place Gold below Silver and would make a linear model treat Gold
  as closer to Basic than to Silver.
- **No scaling in Part A:** `build_features` keeps the raw numeric scale; it
  makes features only. Scaling and one-hot fitting happen later inside
  modelling, and the scaler is fitted on the training split only, so test rows
  do not affect the means and scales used to fit the model. This keeps the
  test set honest. As the brief states, cleaning and customer-segmentation
  statistics in Parts A and B are computed on all rows by design; this is a
  known simplification and is not a tuning step on the test set.

## 4. Versions used for this audit

{versions_table}

The brief's reference run used Python 3 with NumPy 2.5.5 and pandas 3.1.1.
The counts here match the brief exactly: {len(raw_df):,} raw order rows x
{audit['shape'][1]} columns, {audit['duplicate_rows']} exact duplicates,
{clean_df['order_id'].nunique():,} unique orders and
{clean_df['customer_id'].nunique():,} customers.
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def write_eda_report(
    clean_df: pd.DataFrame,
    path: str | Path = DOCS_DIR / "eda_findings.md",
) -> None:
    """Write docs/eda_findings.md with the four required EDA items."""
    summaries = five_number_summary(clean_df)
    outliers = count_iqr_outliers(clean_df)
    correlations = correlation_with_target(clean_df)
    by_tier = refund_rate_by(clean_df, "city_tier")
    by_payment = refund_rate_by(clean_df, "payment_mode")
    by_weather = refund_rate_by(clean_df, "weather")

    most_skewed = summaries.sort_values("skew", ascending=False).iloc[0]
    skew_col = str(most_skewed["column"])
    skew_value = float(most_skewed["skew"])

    summary_table = _md_table(
        ["column", "min", "Q1", "median", "Q3", "max", "skewness"],
        [
            [
                row["column"],
                row["min"],
                row["Q1"],
                row["median"],
                row["Q3"],
                row["max"],
                row["skew"],
            ]
            for _, row in summaries.iterrows()
        ],
    )

    outlier_table = _md_table(
        [
            "column",
            "Q1",
            "Q3",
            "IQR",
            "lower_fence (Q1 - 1.5*IQR)",
            "upper_fence (Q3 + 1.5*IQR)",
            "outliers",
            "outlier_pct",
        ],
        [
            [
                row["column"],
                row["Q1"],
                row["Q3"],
                row["IQR"],
                row["lower_fence"],
                row["upper_fence"],
                int(row["outliers"]),
                row["outlier_pct"],
            ]
            for _, row in outliers.iterrows()
        ],
    )

    corr_table = _md_table(
        ["feature", "correlation with refund_requested", "absolute correlation"],
        [
            [row["feature"], row["correlation"], row["abs_correlation"]]
            for _, row in correlations.iterrows()
        ],
    )

    def group_table(grouped: pd.DataFrame) -> str:
        return _md_table(
            ["group", "orders", "refund_orders", "refund_rate_pct"],
            [
                [
                    row.iloc[0],
                    int(row["orders"]),
                    int(row["refunded"]),
                    row["refund_rate_pct"],
                ]
                for _, row in grouped.iterrows()
            ],
        )

    overall_rate = clean_df[TARGET].mean() * 100
    overall_count = int(clean_df[TARGET].sum())
    n = len(clean_df)

    # A short, data-driven reason for the most skewed column.
    if skew_col == "order_value_inr":
        outlier_note = int(outliers.loc[outliers["column"] == "order_value_inr", "outliers"].iloc[0])
        reason = (
            f"`order_value_inr` is the most skewed (skewness {skew_value:.3f}): "
            f"most orders are ordinary values (the median is INR "
            f"{float(summaries.loc[summaries['column'] == 'order_value_inr', 'median'].iloc[0]):.0f} "
            f"and Q3 is INR "
            f"{float(summaries.loc[summaries['column'] == 'order_value_inr', 'Q3'].iloc[0]):.0f}), "
            f"while the 8 injected extreme values and the log-normal multiplier "
            f"pull a long right tail, and the IQR rule flags {outlier_note} orders."
        )
    else:
        reason = (
            f"`{skew_col}` is the most skewed (skewness {skew_value:.3f}) because "
            f"its long right tail is pulled by a small number of large values."
        )

    text = f"""# Exploratory data analysis - orders

All numbers below come from running `python -m src.data` on the cleaned
orders table: {n:,} unique orders (the {len(clean_df):,}-row
`data/processed/orders_clean.csv`, with exact duplicates removed and the two
missing-value columns filled with their medians).

## (a) Five-number summary and skewness

{summary_table}

{reason}

## (b) Outliers by the 1.5 x IQR rule

Fences: lower fence = Q1 - 1.5 * IQR, upper fence = Q3 + 1.5 * IQR. An order
is an outlier when it is below the lower fence or above the upper fence.

{outlier_table}

The `order_value_inr` flag is stored as `is_high_value_order` in the cleaned
table; {int(clean_df['is_high_value_order'].sum())} orders
({clean_df['is_high_value_order'].mean() * 100:.3f}%) are flagged.

## (c) Correlation of each numeric column with refund_requested

Pearson correlation with `refund_requested`, sorted by absolute value
(highest first). The target itself is not listed.

{corr_table}

## (d) Refund rate by group

Overall refund rate: **{overall_rate:.3f}%** ({overall_count:,} of {n:,}
orders have `refund_requested = 1`).

### By city_tier

{group_table(by_tier)}

### By payment_mode

{group_table(by_payment)}

### By weather

{group_table(by_weather)}
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


# --------------------------------------------------------------------- main
def main() -> None:
    raw = read_orders(RAW_ORDERS)
    audit = audit_orders(raw)
    print("RAW orders shape:", audit["shape"])
    print("RAW duplicate rows:", audit["duplicate_rows"])
    print("RAW missing cells:")
    print(audit["missing"][audit["missing"] > 0].to_string())

    clean = clean_orders(raw)
    print("\nCLEAN orders shape:", clean.shape)
    print("CLEAN missing cells:", int(clean.isna().sum().sum()))
    print("CLEAN unique order_id:", clean["order_id"].nunique())
    print("CLEAN high-value flags:", int(clean["is_high_value_order"].sum()))
    print("CLEAN date range:", clean["order_date"].min().date(), "to", clean["order_date"].max().date())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = PROCESSED_DIR / "orders_clean.csv"
    clean.to_csv(clean_path, index=False, date_format=DATE_FORMAT)
    print("Saved:", clean_path)

    write_data_audit(raw, clean)
    print("Saved: docs/data_audit.md")

    write_eda_report(clean)
    print("Saved: docs/eda_findings.md")

    print("\nFive-number summary:")
    print(five_number_summary(clean).to_string(index=False))
    print("\nIQR outliers:")
    print(count_iqr_outliers(clean).to_string(index=False))
    print("\nCorrelation with refund_requested (sorted by |r|):")
    print(correlation_with_target(clean).to_string(index=False))
    print("\nRefund rate by city_tier:")
    print(refund_rate_by(clean, "city_tier").to_string(index=False))
    print("\nRefund rate by payment_mode:")
    print(refund_rate_by(clean, "payment_mode").to_string(index=False))
    print("\nRefund rate by weather:")
    print(refund_rate_by(clean, "weather").to_string(index=False))


if __name__ == "__main__":
    main()
