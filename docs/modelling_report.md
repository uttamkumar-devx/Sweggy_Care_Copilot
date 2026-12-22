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

## Part B Step 2 - Refund-risk models

### Train/test split and features

`data/processed/orders_model.csv` has 4,000 orders with 427 refunds (10.675%).
We split it with `train_test_split(..., test_size=0.2, random_state=42,
stratify=y)` on `refund_requested`, so both parts keep the same refund rate.
The `segment` column is one-hot encoded for modelling into `segment_0`,
`segment_1` and `segment_2`. The model matrix has **43 columns**:
numeric features (including the Part A engineered features and
`membership_level_code`), the Part A one-hot columns for `city_tier`,
`cuisine_category`, `payment_mode` and `weather`, one-hot `distance_band`
columns, and the three segment columns. Identifiers, the raw `order_date` text
and the target are not in the matrix.

| Part | Orders | No refund (0) | Refund (1) | Refund rate |
| --- | --- | --- | --- | --- |
| Train | 3200 | 2858 | 342 | 10.688% |
| Test | 800 | 715 | 85 | 10.625% |

The training part has 3,200 orders and the test part has 800 orders. The
refund rate is preserved in both parts, which is what `stratify` guarantees.

### Always-no-refund baseline and why accuracy is weak

A model that always predicts "no refund" gets accuracy **0.8938
(89.38%)** on the test set. Accuracy is a poor measure
here because only 85 of the 800 test
orders are refunds: a model that never predicts a refund is right on every
negative order and still catches zero refunds. Precision, recall, F1 and ROC
AUC show how well a model finds the rare refund class.

### Logistic regression with standardised features

Logistic regression uses a `Pipeline` with `StandardScaler` fitted on the
training rows only and then applied to the test rows. Inside cross-validation
the scaler is refitted inside each fold, so no test row ever affects scaling.
At the default 0.50 threshold, the test confusion matrix is:

| Actual \ Predicted | Predicted no refund (0) | Predicted refund (1) |
| --- | --- | --- |
| No refund (0) | 713 | 2 |
| Refund (1) | 67 | 18 |

Precision = **0.9000**, recall = **0.2118**,
F1 = **0.3429**, and ROC AUC = **0.7840**.

### Three models, test metrics and 5-fold cross-validation

The random forest uses `oob_score=True`, `random_state=42` and `n_jobs=1`. The
XGBoost classifier uses `random_state=42`, `n_jobs=1`, `eval_metric="logloss"`
and `tree_method="hist"`. Precision, recall and F1 use the default 0.50
threshold; ROC AUC uses the predicted probabilities. Cross-validation is
5-fold `StratifiedKFold` on the 80% training part (`shuffle=True`,
`random_state=42`) with `scoring="roc_auc"`. The training ROC AUC is measured on
the full training part with the fitted model. The gap is training ROC AUC minus
mean CV ROC AUC.

| Model | Test precision | Test recall | Test F1 | Test ROC AUC | CV ROC AUC mean | CV ROC AUC std | Training ROC AUC | Training - CV gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.9000 | 0.2118 | 0.3429 | 0.7840 | 0.7641 | 0.0254 | 0.7911 | 0.0270 |
| Random forest | 0.9444 | 0.2000 | 0.3301 | 0.7398 | 0.7370 | 0.0252 | 1.0000 | 0.2630 |
| XGBoost | 0.6923 | 0.2118 | 0.3243 | 0.7159 | 0.7156 | 0.0215 | 1.0000 | 0.2844 |

- **Logistic regression:** training ROC AUC 0.7911 minus mean CV ROC AUC 0.7641 = gap **0.0270**. The gap is small (0.05 or less), so this model does not show a meaningful overfitting gap.
- **Random forest:** training ROC AUC 1.0000 minus mean CV ROC AUC 0.7370 = gap **0.2630**. The gap is large (more than 0.05), so this model shows signs of overfitting: it fits the training rows much better than unseen folds.
- **XGBoost:** training ROC AUC 1.0000 minus mean CV ROC AUC 0.7156 = gap **0.2844**. The gap is large (more than 0.05), so this model shows signs of overfitting: it fits the training rows much better than unseen folds.

### Tuning with GridSearchCV and RandomizedSearchCV

Both searches use 5-fold stratified cross-validation on the training part and
`scoring="roc_auc"`. ROC AUC is the chosen metric because refunds are the
minority class (10.675%): accuracy is dominated by the no-refund class and
would reward a model that ignores refunds, while ROC AUC measures ranking
quality across all thresholds and is not inflated by the class balance. The
random forest search is exhaustive over
`n_estimators` [150, 300], `max_depth` [6, 10, 14] and
`min_samples_leaf` [1, 2, 4]. The XGBoost search draws a fixed
`n_iter=15` parameter combinations with `random_state=42`.
Each search refits its `best_estimator_` on the full training part; the test
metrics below come from that fitted `best_estimator_`.

| Search | Model | Combinations evaluated | Best params | CV ROC AUC |
| --- | --- | --- | --- | --- |
| GridSearchCV | Random forest | 18 | max_depth=6, min_samples_leaf=4, n_estimators=300 | 0.7609 |
| RandomizedSearchCV | XGBoost | 15 | colsample_bytree=0.8, learning_rate=0.01, max_depth=3, min_child_weight=5, n_estimators=400, subsample=0.9 | 0.7713 |

| Model | Test precision | Test recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- |
| Random forest (tuned) | 0.9375 | 0.1765 | 0.2970 | 0.7833 |
| XGBoost (tuned) | 1.0000 | 0.2118 | 0.3495 | 0.7862 |

**Champion: XGBoost (tuned)** (CV ROC AUC 0.7713). The
champion is chosen by cross-validated score, not by test score. Test metrics
are reported after that choice and are not used to select the model.

### Decision threshold with a cost

For the champion, predicted probabilities on the test set give this table.
A false positive costs **INR 15** (a proactive check on an order that
would not have been refunded) and a false negative costs **INR 120**
(a refund that was not prevented). Total cost = FP x 15 + FN x
120.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | FP cost (INR) | FN cost (INR) | Total cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 646 | 69 | 45 | 40 | 0.3670 | 0.4706 | 0.4124 | 1,035 | 5,400 | 6,435 |
| 0.3 | 694 | 21 | 58 | 27 | 0.5625 | 0.3176 | 0.4060 | 315 | 6,960 | 7,275 |
| 0.4 | 709 | 6 | 63 | 22 | 0.7857 | 0.2588 | 0.3894 | 90 | 7,560 | 7,650 |
| 0.5 | 715 | 0 | 67 | 18 | 1.0000 | 0.2118 | 0.3495 | 0 | 8,040 | 8,040 |

The cheapest threshold is **0.2** with a total test-set cost of
**INR 6,435**. This value is recorded as
`RISK_THRESHOLD = 0.2` in `src/predict.py`.

Limitation: choosing this threshold uses test-set labels and costs, which is
the one test-set exception allowed for Part B in the brief; all model,
hyperparameter and champion choices above used training data and
cross-validation only.

## Part B Step 3 - Interpretation, fairness and versioning

### L2 and L1 regularization

Both logistic regressions use the same scaled training data, the same strength
`C=1.0` and the same solver `liblinear`, which supports L1 (the
default `lbfgs` solver does not). In scikit-learn 1.9 the penalty is chosen
with `l1_ratio`: `0.0` is L2 and `1.0` is L1. The scaler is fitted on the
training part only.

| Regularization | l1_ratio | C | Solver | Zero coefficients | Features removed by L1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| L2 | 0.0 | 1.0 | liblinear | 0 of 43 | none (L2 does not remove features) | 0.7838 |
| L1 | 1.0 | 1.0 | liblinear | 9 of 43 | delivery_distance_km, promised_eta_min, value_per_item, cuisine_category_North Indian, payment_mode_Wallet, distance_band_2-4 km, distance_band_4-6 km, segment_1, segment_2 | 0.7872 |

L2 keeps all 43 coefficients non-zero (0 are exactly zero).
L1 sets **9 of 43** coefficients to exactly zero. The
features L1 removes are: `delivery_distance_km`, `promised_eta_min`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Wallet`, `distance_band_2-4 km`, `distance_band_4-6 km`, `segment_1`, `segment_2`.

### Feature importance of the random forest

The tuned random forest (`n_estimators=300, max_depth=6,
min_samples_leaf=4`) has an out-of-bag accuracy of **0.9034** (the
untuned random forest had OOB accuracy 0.9050). Impurity importance from the
random forest and permutation importance on the test set
(`scoring="roc_auc"`, 10 repeats, `random_state=42`) for
the ten most important features:

| Feature | Impurity importance | Permutation importance (ROC AUC loss) |
| --- | --- | --- |
| delay_min | 0.2343 | 0.0313 |
| delay_ratio | 0.2145 | 0.0513 |
| actual_delivery_min | 0.1648 | 0.0147 |
| restaurant_rating | 0.0464 | 0.0231 |
| delivery_distance_km | 0.0315 | -0.0009 |
| promised_eta_min | 0.0306 | -0.0017 |
| value_per_item | 0.0303 | 0.0013 |
| order_hour | 0.0283 | -0.0018 |
| order_value_inr | 0.0281 | 0.0002 |
| avg_order_value_inr | 0.0237 | -0.0002 |

Permutation importance is negative or almost zero for `delivery_distance_km`, `promised_eta_min`, `order_hour`, `order_value_inr`, `avg_order_value_inr`, so
these features carry no real signal in this model. Impurity importance can
rank them high because trees can split on noise; permutation importance also
shows no value when a feature is redundant with a close copy (for example
`delivery_distance_km` and the distance bands).

The top features (delay_min, delay_ratio, actual_delivery_min) make business
sense: refund requests follow late deliveries, and these three columns measure
how much later than promised the order arrived. None of the top features is an
identifier or a copy of the target.

### Fairness check at RISK_THRESHOLD

The champion (XGBoost (tuned)) is evaluated on the test set at
`RISK_THRESHOLD = 0.2` for the two `city_tier` groups.
"Share predicted risky" is the demographic parity measure; recall and
precision are the equalized-odds measures.

| city_tier group | Test sample size | Positive orders | Share predicted risky | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1215 | 0.4478 | 0.3896 |
| Tier-2 | 166 | 18 | 0.1928 | 0.5556 | 0.3125 |

- Demographic parity gap (share predicted risky): **0.0713**, which is borderline; I treat it as acceptable only as an indicative result because the Tier-2 group is small.
- Recall gap: **0.1078**, which is borderline; I treat it as acceptable only as an indicative result because the Tier-2 group is small.
- Precision gap: **0.0771**, which is borderline; I treat it as acceptable only as an indicative result because the Tier-2 group is small.

Limitation: Tier-2 has only 18 positive test orders, so these
gaps are indicative only. If a gap is not acceptable, one concrete mitigation
is to collect more Tier-2 refund examples and give the `city_tier` group a
higher sample weight during training, then re-measure the gaps on a larger
test set.

### Model versioning

- `models/model_v1.pkl`: the best untuned baseline by cross-validated ROC AUC
  (Logistic regression).
- `models/model_v2.pkl`: the tuned champion (XGBoost (tuned)).

Both files are saved with joblib, and `models/model_registry.md` lists file
name, training data, model type, key hyperparameters, test ROC AUC, test F1
and date for each version. `src/predict.py` provides `load_model(version)`,
`predict_one(order_dict)` and `predict_batch(input_csv, output_csv)`.
