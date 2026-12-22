# Data audit - orders

All numbers below come from running `python -m src.data` on
`data/raw/orders.csv`.

## 1. Raw file audit

**Shape:** 4,080 rows x 21 columns

**Fully duplicated rows:** 80 (exact copies of earlier rows)

### Column data types

| column | dtype |
| --- | --- |
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Missing values per column (raw file)

| column | missing_count | missing_pct |
| --- | --- | --- |
| order_id | 0 | 0.000 |
| customer_id | 0 | 0.000 |
| order_date | 0 | 0.000 |
| order_hour | 0 | 0.000 |
| city | 0 | 0.000 |
| city_tier | 0 | 0.000 |
| cuisine_category | 0 | 0.000 |
| membership_level | 0 | 0.000 |
| payment_mode | 0 | 0.000 |
| weather | 0 | 0.000 |
| items_count | 0 | 0.000 |
| order_value_inr | 0 | 0.000 |
| delivery_distance_km | 0 | 0.000 |
| promised_eta_min | 0 | 0.000 |
| actual_delivery_min | 0 | 0.000 |
| restaurant_rating | 169 | 4.142 |
| customer_age | 195 | 4.779 |
| customer_tenure_days | 0 | 0.000 |
| orders_last_90d | 0 | 0.000 |
| avg_order_value_inr | 0 | 0.000 |
| refund_requested | 0 | 0.000 |

Only `restaurant_rating` and `customer_age` have missing cells. The other
columns have zero missing values.

### Numeric summary of the raw file (`df.describe()`)

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.000 | 17.283 | 3.780 | 10.000 | 14.000 | 18.000 | 20.000 | 23.000 |
| items_count | 4080.000 | 3.589 | 1.584 | 1.000 | 2.000 | 3.000 | 5.000 | 9.000 |
| order_value_inr | 4080.000 | 397.344 | 370.400 | 95.000 | 244.750 | 312.000 | 430.000 | 8874.000 |
| delivery_distance_km | 4080.000 | 4.132 | 2.369 | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| promised_eta_min | 4080.000 | 36.512 | 9.917 | 15.000 | 29.000 | 35.000 | 42.000 | 80.000 |
| actual_delivery_min | 4080.000 | 50.958 | 18.840 | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 3911.000 | 4.084 | 0.492 | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |
| customer_age | 3885.000 | 40.798 | 13.889 | 18.000 | 28.000 | 41.000 | 53.000 | 65.000 |
| customer_tenure_days | 4080.000 | 557.574 | 293.422 | 3.000 | 417.750 | 588.000 | 755.000 | 1309.000 |
| orders_last_90d | 4080.000 | 10.913 | 5.775 | 1.000 | 5.000 | 13.000 | 15.000 | 22.000 |
| avg_order_value_inr | 4080.000 | 370.720 | 184.174 | 156.000 | 262.000 | 298.500 | 355.000 | 963.000 |
| refund_requested | 4080.000 | 0.107 | 0.309 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

## 2. Cleaning choices

`clean_orders(df)` in `src/data.py` applies these steps:

1. **Exact duplicates:** remove exact duplicate rows and keep the first
   occurrence. This removes 80 rows (from 4,080 to
   4,000) and leaves 4,000 unique
   `order_id` values with 0 duplicate order IDs.
   Keeping all copies would double-count the same order and bias both the
   exploratory numbers and the model.
2. **Order date:** parse `order_date` with the explicit format `DD-MM-YYYY`
   (`%d-%m-%Y`). The raw column is text, so an explicit format prevents
   day/month swaps. After parsing, the dates range from
   01-01-2026 to
   30-06-2026.
3. **Missing `restaurant_rating`:** fill with the **median** of the
   deduplicated column, 4.1. The rating is bounded (2.5 to 5.0)
   and slightly skewed by low ratings, so the median is a robust typical value
   that no single extreme rating can pull away. This fills all
   169 missing cells in the raw
   file (165
   after removing duplicates).
4. **Missing `customer_age`:** fill with the **median** of the deduplicated
   column, 41.0. Age is bounded between 18 and 65, has a roughly flat
   spread, and is measured in whole years; the median is robust to any tail and
   gives a realistic whole-year value. This fills all
   195 missing cells in the raw file
   (189 after
   removing duplicates).
5. **High-value orders (`is_high_value_order`):** compute the 1.5 x IQR
   fences of `order_value_inr` on the deduplicated data: lower fence
   -31.000 INR, upper fence 705.000 INR. Flag rows outside the fences with
   `True`. This flags **410 of 4,000 orders
   (10.250%)**. The flag is far wider than the
   8 injected extreme values (INR 4,500 to 9,000) because the IQR rule also
   catches ordinary high-value orders. **Do not delete these rows:** the
   extreme values are real, plausible high-value orders (including a Cash on
   Delivery order above the handbook cap, which is useful to detect), and
   deleting them would remove valid orders and change the refund base rate.
   Flagging keeps the row available while letting later code treat it
   separately. The function returns 4,000 rows, 0
   missing values and 4,000 unique order IDs.

The cleaned table is saved to `data/processed/orders_clean.csv` with dates in
`DD-MM-YYYY` text form.

## 3. Feature engineering choices

`build_features(df)` in `src/features.py` makes the following choices.

- **`distance_band` bin edges:** manually chosen edges
  `[0, 2, 4, 6, 8, 10, 12, inf]` km with labels
  `0-2, 2-4, 4-6, 6-8, 8-10, 10-12, 12+` km, using left-closed intervals
  (`[a, b)`). The delivery distance ranges from
  0.4 to
  14.0 km, and the last edge is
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

| item | version |
| --- | --- |
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |

The brief's reference run used Python 3 with NumPy 2.5.5 and pandas 3.1.1.
The counts here match the brief exactly: 4,080 raw order rows x
21 columns, 80 exact duplicates,
4,000 unique orders and
1,048 customers.
