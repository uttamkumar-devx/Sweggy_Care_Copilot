# Exploratory data analysis - orders

All numbers below come from running `python -m src.data` on the cleaned
orders table: 4,000 unique orders (the 4,000-row
`data/processed/orders_clean.csv`, with exact duplicates removed and the two
missing-value columns filled with their medians).

## (a) Five-number summary and skewness

| column | min | Q1 | median | Q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.000 | 245.000 | 311.000 | 429.000 | 8874.000 | 12.594 |
| delivery_distance_km | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 | 1.065 |
| actual_delivery_min | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 | 2.599 |
| restaurant_rating | 2.500 | 3.800 | 4.100 | 4.400 | 5.000 | -0.144 |

`order_value_inr` is the most skewed (skewness 12.594): most orders are ordinary values (the median is INR 311 and Q3 is INR 429), while the 8 injected extreme values and the log-normal multiplier pull a long right tail, and the IQR rule flags 410 orders.

## (b) Outliers by the 1.5 x IQR rule

Fences: lower fence = Q1 - 1.5 * IQR, upper fence = Q3 + 1.5 * IQR. An order
is an outlier when it is below the lower fence or above the upper fence.

| column | Q1 | Q3 | IQR | lower_fence (Q1 - 1.5*IQR) | upper_fence (Q3 + 1.5*IQR) | outliers | outlier_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245.000 | 429.000 | 184.000 | -31.000 | 705.000 | 410 | 10.250 |
| delivery_distance_km | 2.400 | 5.400 | 3.000 | -2.100 | 9.900 | 105 | 2.625 |
| actual_delivery_min | 39.000 | 59.000 | 20.000 | 9.000 | 89.000 | 105 | 2.625 |
| restaurant_rating | 3.800 | 4.400 | 0.600 | 2.900 | 5.300 | 23 | 0.575 |

The `order_value_inr` flag is stored as `is_high_value_order` in the cleaned
table; 410 orders
(10.250%) are flagged.

## (c) Correlation of each numeric column with refund_requested

Pearson correlation with `refund_requested`, sorted by absolute value
(highest first). The target itself is not listed.

| feature | correlation with refund_requested | absolute correlation |
| --- | --- | --- |
| actual_delivery_min | 0.332 | 0.332 |
| restaurant_rating | -0.120 | 0.120 |
| order_hour | 0.078 | 0.078 |
| items_count | 0.050 | 0.050 |
| avg_order_value_inr | 0.037 | 0.037 |
| orders_last_90d | -0.036 | 0.036 |
| customer_tenure_days | -0.018 | 0.018 |
| delivery_distance_km | 0.016 | 0.016 |
| promised_eta_min | 0.014 | 0.014 |
| customer_age | -0.007 | 0.007 |
| order_value_inr | 0.003 | 0.003 |

## (d) Refund rate by group

Overall refund rate: **10.675%** (427 of 4,000
orders have `refund_requested = 1`).

### By city_tier

| group | orders | refund_orders | refund_rate_pct |
| --- | --- | --- | --- |
| Metro | 3183 | 320 | 10.053 |
| Tier-2 | 817 | 107 | 13.097 |

### By payment_mode

| group | orders | refund_orders | refund_rate_pct |
| --- | --- | --- | --- |
| Card | 743 | 80 | 10.767 |
| Cash on Delivery | 694 | 84 | 12.104 |
| UPI | 2157 | 217 | 10.060 |
| Wallet | 406 | 46 | 11.330 |

### By weather

| group | orders | refund_orders | refund_rate_pct |
| --- | --- | --- | --- |
| Clear | 3230 | 314 | 9.721 |
| Rain | 770 | 113 | 14.675 |
