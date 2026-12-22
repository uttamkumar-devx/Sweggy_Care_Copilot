# Modelling report - customer segments and refund risk

All numbers in this report are produced by the code in `src/` when it is run
from the repository root. Part B is built in three steps:

1. **Step 1 - Customer segments** (`src/segments.py`, this section).
2. **Step 2 - Refund-risk models** (`src/train.py`: split, baselines, three
   models, cross-validation, tuning, cost threshold).
3. **Step 3 - Interpretation, fairness and versioning** (`src/train.py`,
   `src/predict.py`, `models/model_registry.md`).

## Part B Step 1 - Customer segments

### Customer table and standardisation

The customer-level table has **1,048 rows**, one per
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

| K | Inertia (lower is tighter) | Silhouette (higher is better) | Cluster sizes |
| --- | --- | --- | --- |
| 2 | 1473.634 | 0.534 | 636, 412 |
| 3 | 465.906 | 0.700 | 366, 412, 270 |
| 4 | 362.448 | 0.582 | 365, 240, 270, 173 |
| 5 | 305.233 | 0.578 | 365, 161, 270, 120, 132 |
| 6 | 260.350 | 0.492 | 133, 165, 365, 128, 120, 137 |

**Chosen K = 3.** K = 3 has the highest silhouette score
(0.700) and the clear elbow in inertia: the drop from
K = 2 to K = 3 is 1007.728, and the next drop
(K = 3 to K = 4) is only 103.458. After K = 3, the
silhouette falls (0.582 at K = 4, 0.578 at
K = 5, 0.492 at K = 6) and inertia keeps falling only slowly.
Both measures therefore agree on **K = 3**. The three clusters are
large enough to be useful (270 to
412 customers each) and match the three natural
customer groups: new customers, frequent low-value loyalists, and high-value
premium diners.

### Segment profile table

The final K-Means model assigns each customer a segment ID (0, 1 or 2). The
`segment` column in `data/processed/customer_segments.csv` and
`data/processed/orders_model.csv` is this integer ID; the business name is a
readable label for reports and the care team. The order-level refund rate is
the share of orders with `refund_requested = 1` among all orders placed by
customers in that segment.

| Segment | Business name | Customers | Mean orders_last_90d | Mean avg_order_value_inr (INR) | Mean customer_tenure_days | Orders | Order-level refund rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | New Customers | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41% |
| 1 | Everyday Loyalists | 412 | 14.00 | 278.58 | 704.57 | 2605 | 9.90% |
| 2 | Premium Diners | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78% |

### Business names and what they mean

- **New Customers** (segment 0): about 2.2 orders in the last 90 days and only 61 days of tenure on average. They are recent sign-ups who order rarely so far.
- **Everyday Loyalists** (segment 1): the most frequent group (14.0 orders per 90 days), long tenure (705 days), lower average order value (INR 279). They are the steady core of the business.
- **Premium Diners** (segment 2): the highest average order value (INR 740), moderate frequency (5.1 orders per 90 days) and established tenure (511 days). They spend the most per order.

The segment with the highest order-level refund rate is **Premium Diners** at 12.78%, and the lowest is **Everyday Loyalists** at 9.90%. These differences are descriptive; Part B tests whether segment adds real signal to the risk model.

### Outputs saved

- `data/processed/customer_segments.csv`: 1,048 rows with columns `customer_id`, `segment`.
- `data/processed/orders_model.csv`: the Part A feature table with a `segment` column added by joining on `customer_id` (4,000 orders).
- `models/segmenter.pkl`: one joblib file holding the fitted `StandardScaler`, the fitted `KMeans` model, the feature order and the segment names. No target is used at this step.
