"""Part B, Step 2: train, compare and tune refund-risk models.

Part B split:
    Step 1 (src/segments.py): customer segmentation.
    Step 2 (this file): split, baselines, three models, cross-validation,
        tuning and the cost-based decision threshold.
    Step 3 (later): interpretation, fairness, versioning and prediction helpers.

Run from the repository root:
    python -m src.train

Reads:
    data/processed/orders_model.csv
    docs/modelling_report.md (keeps the Step 1 section and appends Step 2)

Writes:
    docs/modelling_report.md
    src/predict.py (sets RISK_THRESHOLD)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import DISTANCE_LABELS, ONE_HOT_COLUMNS

ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")
REPORT_PATH = Path("docs/modelling_report.md")
PREDICT_PATH = Path("src/predict.py")

TARGET = "refund_requested"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
CV_SCORING = "roc_auc"
FP_COST_INR = 15
FN_COST_INR = 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
RF_GRID_N_ESTIMATORS = [150, 300]
RF_GRID_MAX_DEPTH = [6, 10, 14]
RF_GRID_MIN_SAMPLES_LEAF = [1, 2, 4]
XGB_RANDOM_N_ITER = 15
STEP2_MARKER = "## Part B Step 2 - Refund-risk models"

SEGMENT_LEVELS = [0, 1, 2]
SEGMENT_COLUMNS = [f"segment_{seg}" for seg in SEGMENT_LEVELS]
DISTANCE_COLUMNS = [f"distance_band_{label}" for label in DISTANCE_LABELS]

# Numeric and already-encoded features used by every model. Identifiers,
# the raw order date, raw text categories and the target are excluded.
NUMERIC_FEATURES = [
    "order_hour",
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
    "order_month",
    "order_dayofweek",
    "is_weekend",
    "delay_min",
    "delay_ratio",
    "value_per_item",
    "membership_level_code",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + list(ONE_HOT_COLUMNS) + DISTANCE_COLUMNS + SEGMENT_COLUMNS


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the numeric model matrix with fixed columns and no missing values."""
    out = pd.DataFrame(index=df.index)

    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            raise KeyError(f"Missing feature column: {col}")
        out[col] = df[col].astype(float)

    for col in ONE_HOT_COLUMNS:
        out[col] = df[col].astype(int) if col in df.columns else 0

    for label, col in zip(DISTANCE_LABELS, DISTANCE_COLUMNS):
        out[col] = (df["distance_band"] == label).astype(int)

    for seg, col in zip(SEGMENT_LEVELS, SEGMENT_COLUMNS):
        out[col] = (df["segment"] == seg).astype(int)

    out = out[FEATURE_COLUMNS]
    if out.isna().any().any():
        raise AssertionError("Model matrix has missing values")
    return out


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def cv_roc_auc(model, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    scores = cross_val_score(
        model,
        X,
        y,
        cv=make_cv(),
        scoring=CV_SCORING,
        n_jobs=1,
        error_score="raise",
    )
    return float(scores.mean()), float(scores.std())


def binary_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Confusion counts and classification metrics at one probability threshold."""
    proba = np.asarray(proba, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def format_params(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(params.items()))


def training_auc(model, X_train: pd.DataFrame, y_train: pd.Series) -> float:
    return float(roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))


def write_risk_threshold(threshold: float, path: Path = PREDICT_PATH) -> None:
    """Write or update the RISK_THRESHOLD line in src/predict.py."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    line = f"RISK_THRESHOLD = {threshold!r}"
    if "RISK_THRESHOLD" in text:
        new_text, count = re.subn(
            r"(?m)^RISK_THRESHOLD\s*=.*$", line, text, count=1
        )
        if count == 0:
            new_text = text.rstrip() + "\n" + line + "\n"
    elif text.strip() == "":
        new_text = (
            '"""Refund-risk prediction helpers (Part B Step 3 and Part F).\n\n'
            "RISK_THRESHOLD is written by src/train.py from the cost table.\n"
            '"""\n'
            f"{line}\n"
        )
    else:
        new_text = text.rstrip() + "\n\n" + line + "\n"
    path.write_text(new_text, encoding="utf-8")


def append_step2_report(step2_md: str, path: Path = REPORT_PATH) -> None:
    """Keep the earlier report sections and replace any old Step 2 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    marker_at = text.find(STEP2_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step2_md, encoding="utf-8")


def overfit_bullet(name: str, train_auc: float, cv_mean: float) -> str:
    gap = train_auc - cv_mean
    if gap > 0.05:
        verdict = (
            "The gap is large (more than 0.05), so this model shows signs of "
            "overfitting: it fits the training rows much better than unseen folds."
        )
    else:
        verdict = (
            "The gap is small (0.05 or less), so this model does not show a "
            "meaningful overfitting gap."
        )
    return (
        f"- **{name}:** training ROC AUC {train_auc:.4f} minus mean CV ROC AUC "
        f"{cv_mean:.4f} = gap **{gap:.4f}**. {verdict}"
    )


def write_step2_report(
    split_table: str,
    n_train: int,
    n_test: int,
    n_features: int,
    baseline_accuracy: float,
    lr_metrics: dict,
    lr_confusion_md: str,
    model_rows: list[list],
    overfit_bullets: str,
    rf_combos: int,
    xgb_combos: int,
    rf_best_params: str,
    xgb_best_params: str,
    rf_cv_score: float,
    xgb_cv_score: float,
    tuned_rows: list[list],
    champion_name: str,
    champion_cv_score: float,
    threshold_rows: list[list],
    threshold_metrics: list[dict],
    risk_threshold: float,
    cheapest_cost: int,
    path: Path = REPORT_PATH,
) -> None:
    """Write the Step 2 sections and append them to the modelling report."""
    threshold_table_md = md_table(
        [
            "Threshold",
            "TN",
            "FP",
            "FN",
            "TP",
            "Precision",
            "Recall",
            "F1",
            "FP cost (INR)",
            "FN cost (INR)",
            "Total cost (INR)",
        ],
        threshold_rows,
    )
    model_table_md = md_table(
        [
            "Model",
            "Test precision",
            "Test recall",
            "Test F1",
            "Test ROC AUC",
            "CV ROC AUC mean",
            "CV ROC AUC std",
            "Training ROC AUC",
            "Training - CV gap",
        ],
        model_rows,
    )
    split_md = split_table
    tuned_table_md = md_table(
        [
            "Search",
            "Model",
            "Combinations evaluated",
            "Best params",
            "CV ROC AUC",
        ],
        [
            [
                "GridSearchCV",
                "Random forest",
                rf_combos,
                rf_best_params,
                f"{rf_cv_score:.4f}",
            ],
            [
                "RandomizedSearchCV",
                "XGBoost",
                xgb_combos,
                xgb_best_params,
                f"{xgb_cv_score:.4f}",
            ],
        ],
    )
    tuned_test_md = md_table(
        ["Model", "Test precision", "Test recall", "Test F1", "Test ROC AUC"],
        tuned_rows,
    )

    step2_md = f"""{STEP2_MARKER}

### Train/test split and features

`data/processed/orders_model.csv` has 4,000 orders with 427 refunds (10.675%).
We split it with `train_test_split(..., test_size=0.2, random_state=42,
stratify=y)` on `refund_requested`, so both parts keep the same refund rate.
The `segment` column is one-hot encoded for modelling into `segment_0`,
`segment_1` and `segment_2`. The model matrix has **{n_features} columns**:
numeric features (including the Part A engineered features and
`membership_level_code`), the Part A one-hot columns for `city_tier`,
`cuisine_category`, `payment_mode` and `weather`, one-hot `distance_band`
columns, and the three segment columns. Identifiers, the raw `order_date` text
and the target are not in the matrix.

{split_md}

The training part has {n_train:,} orders and the test part has {n_test:,} orders. The
refund rate is preserved in both parts, which is what `stratify` guarantees.

### Always-no-refund baseline and why accuracy is weak

A model that always predicts "no refund" gets accuracy **{baseline_accuracy:.4f}
({baseline_accuracy * 100:.2f}%)** on the test set. Accuracy is a poor measure
here because only {lr_metrics["tp"] + lr_metrics["fn"]} of the {n_test} test
orders are refunds: a model that never predicts a refund is right on every
negative order and still catches zero refunds. Precision, recall, F1 and ROC
AUC show how well a model finds the rare refund class.

### Logistic regression with standardised features

Logistic regression uses a `Pipeline` with `StandardScaler` fitted on the
training rows only and then applied to the test rows. Inside cross-validation
the scaler is refitted inside each fold, so no test row ever affects scaling.
At the default 0.50 threshold, the test confusion matrix is:

{lr_confusion_md}

Precision = **{lr_metrics["precision"]:.4f}**, recall = **{lr_metrics["recall"]:.4f}**,
F1 = **{lr_metrics["f1"]:.4f}**, and ROC AUC = **{lr_metrics["roc_auc"]:.4f}**.

### Three models, test metrics and 5-fold cross-validation

The random forest uses `oob_score=True`, `random_state=42` and `n_jobs=1`. The
XGBoost classifier uses `random_state=42`, `n_jobs=1`, `eval_metric="logloss"`
and `tree_method="hist"`. Precision, recall and F1 use the default 0.50
threshold; ROC AUC uses the predicted probabilities. Cross-validation is
5-fold `StratifiedKFold` on the 80% training part (`shuffle=True`,
`random_state=42`) with `scoring="roc_auc"`. The training ROC AUC is measured on
the full training part with the fitted model. The gap is training ROC AUC minus
mean CV ROC AUC.

{model_table_md}

{overfit_bullets}

### Tuning with GridSearchCV and RandomizedSearchCV

Both searches use 5-fold stratified cross-validation on the training part and
`scoring="roc_auc"`. ROC AUC is the chosen metric because refunds are the
minority class (10.675%): accuracy is dominated by the no-refund class and
would reward a model that ignores refunds, while ROC AUC measures ranking
quality across all thresholds and is not inflated by the class balance. The
random forest search is exhaustive over
`n_estimators` {RF_GRID_N_ESTIMATORS}, `max_depth` {RF_GRID_MAX_DEPTH} and
`min_samples_leaf` {RF_GRID_MIN_SAMPLES_LEAF}. The XGBoost search draws a fixed
`n_iter={XGB_RANDOM_N_ITER}` parameter combinations with `random_state=42`.
Each search refits its `best_estimator_` on the full training part; the test
metrics below come from that fitted `best_estimator_`.

{tuned_table_md}

{tuned_test_md}

**Champion: {champion_name}** (CV ROC AUC {champion_cv_score:.4f}). The
champion is chosen by cross-validated score, not by test score. Test metrics
are reported after that choice and are not used to select the model.

### Decision threshold with a cost

For the champion, predicted probabilities on the test set give this table.
A false positive costs **INR {FP_COST_INR}** (a proactive check on an order that
would not have been refunded) and a false negative costs **INR {FN_COST_INR}**
(a refund that was not prevented). Total cost = FP x {FP_COST_INR} + FN x
{FN_COST_INR}.

{threshold_table_md}

The cheapest threshold is **{risk_threshold:.1f}** with a total test-set cost of
**INR {cheapest_cost:,}**. This value is recorded as
`RISK_THRESHOLD = {risk_threshold!r}` in `src/predict.py`.

Limitation: choosing this threshold uses test-set labels and costs, which is
the one test-set exception allowed for Part B in the brief; all model,
hyperparameter and champion choices above used training data and
cross-validation only.
"""
    append_step2_report(step2_md, path=path)


def main() -> None:
    df = pd.read_csv(ORDERS_MODEL_PATH)
    print("Orders model table:", df.shape)
    if df[TARGET].isna().any():
        raise AssertionError("Target has missing values")

    X_all = make_model_matrix(df)
    y_all = df[TARGET].astype(int)
    print("Model matrix:", X_all.shape)

    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    X_train, X_test = X_all.loc[train_idx], X_all.loc[test_idx]
    y_train, y_test = y_all.loc[train_idx], y_all.loc[test_idx]
    n_train, n_test = len(train_idx), len(test_idx)

    # Split table and printout.
    split_rows = []
    for name, y_part in [("Train", y_train), ("Test", y_test)]:
        no_refund = int((y_part == 0).sum())
        refund = int((y_part == 1).sum())
        split_rows.append(
            [name, len(y_part), no_refund, refund, f"{y_part.mean() * 100:.3f}%"]
        )
    split_md = md_table(
        ["Part", "Orders", "No refund (0)", "Refund (1)", "Refund rate"],
        split_rows,
    )
    print("\nSplit counts:")
    print(split_md)

    # Always-no-refund baseline.
    baseline_accuracy = float((y_test == 0).mean())
    print(
        f"\nAlways-no-refund test accuracy: {baseline_accuracy:.4f} "
        f"({baseline_accuracy * 100:.2f}%)"
    )

    # Logistic regression, scaler fitted on the training part only.
    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )
    lr_cv_mean, lr_cv_std = cv_roc_auc(lr_model, X_train, y_train)
    lr_model.fit(X_train, y_train)
    lr_train_auc = training_auc(lr_model, X_train, y_train)
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    lr_metrics = binary_metrics(y_test, lr_proba)
    lr_confusion_md = md_table(
        ["Actual \\ Predicted", "Predicted no refund (0)", "Predicted refund (1)"],
        [
            ["No refund (0)", lr_metrics["tn"], lr_metrics["fp"]],
            ["Refund (1)", lr_metrics["fn"], lr_metrics["tp"]],
        ],
    )
    print("\nLogistic regression confusion matrix (test, threshold 0.50):")
    print(lr_confusion_md)
    print(
        "Logistic regression test: "
        f"precision={lr_metrics['precision']:.4f} "
        f"recall={lr_metrics['recall']:.4f} "
        f"F1={lr_metrics['f1']:.4f} "
        f"ROC AUC={lr_metrics['roc_auc']:.4f}"
    )

    # Untuned random forest with out-of-bag score.
    rf_model = RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_cv_mean, rf_cv_std = cv_roc_auc(rf_model, X_train, y_train)
    rf_model.fit(X_train, y_train)
    rf_train_auc = training_auc(rf_model, X_train, y_train)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    rf_metrics = binary_metrics(y_test, rf_proba)
    print(f"\nRandom forest OOB accuracy: {rf_model.oob_score_:.4f}")

    # Untuned XGBoost classifier.
    xgb_model = XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,
        eval_metric="logloss",
        tree_method="hist",
        verbosity=0,
    )
    xgb_cv_mean, xgb_cv_std = cv_roc_auc(xgb_model, X_train, y_train)
    xgb_model.fit(X_train, y_train)
    xgb_train_auc = training_auc(xgb_model, X_train, y_train)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_metrics = binary_metrics(y_test, xgb_proba)

    model_rows = []
    overfit_bullets_list = []
    for name, metrics, train_auc, cv_mean, cv_std in [
        ("Logistic regression", lr_metrics, lr_train_auc, lr_cv_mean, lr_cv_std),
        ("Random forest", rf_metrics, rf_train_auc, rf_cv_mean, rf_cv_std),
        ("XGBoost", xgb_metrics, xgb_train_auc, xgb_cv_mean, xgb_cv_std),
    ]:
        gap = train_auc - cv_mean
        model_rows.append(
            [
                name,
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['roc_auc']:.4f}",
                f"{cv_mean:.4f}",
                f"{cv_std:.4f}",
                f"{train_auc:.4f}",
                f"{gap:.4f}",
            ]
        )
        overfit_bullets_list.append(overfit_bullet(name, train_auc, cv_mean))
    overfit_bullets = "\n".join(overfit_bullets_list)
    model_table_md = md_table(
        [
            "Model",
            "Test precision",
            "Test recall",
            "Test F1",
            "Test ROC AUC",
            "CV ROC AUC mean",
            "CV ROC AUC std",
            "Training ROC AUC",
            "Training - CV gap",
        ],
        model_rows,
    )
    print("\nModel comparison and 5-fold CV:")
    print(model_table_md)
    print("\nOverfitting gaps:")
    print(overfit_bullets)

    # Tune random forest with GridSearchCV.
    rf_param_grid = {
        "n_estimators": RF_GRID_N_ESTIMATORS,
        "max_depth": RF_GRID_MAX_DEPTH,
        "min_samples_leaf": RF_GRID_MIN_SAMPLES_LEAF,
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        param_grid=rf_param_grid,
        scoring=CV_SCORING,
        cv=make_cv(),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    rf_search.fit(X_train, y_train)
    rf_combos = len(rf_search.cv_results_["params"])
    rf_best_params = format_params(rf_search.best_params_)
    rf_cv_score = float(rf_search.best_score_)
    rf_tuned_metrics = binary_metrics(
        y_test, rf_search.best_estimator_.predict_proba(X_test)[:, 1]
    )

    # Tune XGBoost with RandomizedSearchCV.
    xgb_param_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            eval_metric="logloss",
            tree_method="hist",
            verbosity=0,
        ),
        param_distributions=xgb_param_distributions,
        n_iter=XGB_RANDOM_N_ITER,
        scoring=CV_SCORING,
        cv=make_cv(),
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
        error_score="raise",
    )
    xgb_search.fit(X_train, y_train)
    xgb_combos = len(xgb_search.cv_results_["params"])
    xgb_best_params = format_params(xgb_search.best_params_)
    xgb_cv_score = float(xgb_search.best_score_)
    xgb_tuned_metrics = binary_metrics(
        y_test, xgb_search.best_estimator_.predict_proba(X_test)[:, 1]
    )

    tuned_rows = [
        [
            "Random forest (tuned)",
            f"{rf_tuned_metrics['precision']:.4f}",
            f"{rf_tuned_metrics['recall']:.4f}",
            f"{rf_tuned_metrics['f1']:.4f}",
            f"{rf_tuned_metrics['roc_auc']:.4f}",
        ],
        [
            "XGBoost (tuned)",
            f"{xgb_tuned_metrics['precision']:.4f}",
            f"{xgb_tuned_metrics['recall']:.4f}",
            f"{xgb_tuned_metrics['f1']:.4f}",
            f"{xgb_tuned_metrics['roc_auc']:.4f}",
        ],
    ]
    tuned_summary = md_table(
        ["Search", "Model", "Combinations evaluated", "Best params", "CV ROC AUC"],
        [
            [
                "GridSearchCV",
                "Random forest",
                rf_combos,
                rf_best_params,
                f"{rf_cv_score:.4f}",
            ],
            [
                "RandomizedSearchCV",
                "XGBoost",
                xgb_combos,
                xgb_best_params,
                f"{xgb_cv_score:.4f}",
            ],
        ],
    )
    tuned_test_md = md_table(
        ["Model", "Test precision", "Test recall", "Test F1", "Test ROC AUC"],
        tuned_rows,
    )
    print("\nTuning summary (5-fold CV scoring = roc_auc):")
    print("RF combinations evaluated:", rf_combos)
    print("RF best params:", rf_search.best_params_)
    print("RF best CV ROC AUC:", f"{rf_cv_score:.4f}")
    print("XGB combinations evaluated:", xgb_combos)
    print("XGB best params:", xgb_search.best_params_)
    print("XGB best CV ROC AUC:", f"{xgb_cv_score:.4f}")
    print(tuned_test_md)

    # Champion chosen by cross-validated score, not by test score.
    candidates = [
        ("Random forest (tuned)", rf_search),
        ("XGBoost (tuned)", xgb_search),
    ]
    champion_name, champion_search = max(candidates, key=lambda item: item[1].best_score_)
    champion = champion_search.best_estimator_
    champion_cv_score = float(champion_search.best_score_)
    print(
        f"\nChampion by CV ROC AUC: {champion_name} "
        f"(CV ROC AUC {champion_cv_score:.4f})"
    )

    # Cost-based threshold table on the test set for the champion.
    champion_proba = champion.predict_proba(X_test)[:, 1]
    threshold_metrics = []
    threshold_rows = []
    for threshold in THRESHOLDS:
        m = binary_metrics(y_test, champion_proba, threshold=threshold)
        fp_cost = m["fp"] * FP_COST_INR
        fn_cost = m["fn"] * FN_COST_INR
        total_cost = fp_cost + fn_cost
        row = {
            "threshold": threshold,
            **m,
            "fp_cost": fp_cost,
            "fn_cost": fn_cost,
            "total_cost": total_cost,
        }
        threshold_metrics.append(row)
        threshold_rows.append(
            [
                f"{threshold:.1f}",
                m["tn"],
                m["fp"],
                m["fn"],
                m["tp"],
                f"{m['precision']:.4f}",
                f"{m['recall']:.4f}",
                f"{m['f1']:.4f}",
                f"{fp_cost:,}",
                f"{fn_cost:,}",
                f"{total_cost:,}",
            ]
        )
    threshold_md = md_table(
        [
            "Threshold",
            "TN",
            "FP",
            "FN",
            "TP",
            "Precision",
            "Recall",
            "F1",
            "FP cost (INR)",
            "FN cost (INR)",
            "Total cost (INR)",
        ],
        threshold_rows,
    )
    print("\nThreshold-cost table for champion:")
    print(threshold_md)

    cheapest = min(threshold_metrics, key=lambda row: row["total_cost"])
    risk_threshold = float(cheapest["threshold"])
    cheapest_cost = int(cheapest["total_cost"])
    print(
        f"\nCheapest threshold: {risk_threshold:.1f} "
        f"(total test cost INR {cheapest_cost:,})"
    )

    # Write the threshold into src/predict.py.
    write_risk_threshold(risk_threshold)
    print("Saved:", PREDICT_PATH, f"RISK_THRESHOLD = {risk_threshold!r}")

    # Append Step 2 sections to the report, keeping Step 1.
    write_step2_report(
        split_table=split_md,
        n_train=n_train,
        n_test=n_test,
        n_features=len(FEATURE_COLUMNS),
        baseline_accuracy=baseline_accuracy,
        lr_metrics=lr_metrics,
        lr_confusion_md=lr_confusion_md,
        model_rows=model_rows,
        overfit_bullets=overfit_bullets,
        rf_combos=rf_combos,
        xgb_combos=xgb_combos,
        rf_best_params=rf_best_params,
        xgb_best_params=xgb_best_params,
        rf_cv_score=rf_cv_score,
        xgb_cv_score=xgb_cv_score,
        tuned_rows=tuned_rows,
        champion_name=champion_name,
        champion_cv_score=champion_cv_score,
        threshold_rows=threshold_rows,
        threshold_metrics=threshold_metrics,
        risk_threshold=risk_threshold,
        cheapest_cost=cheapest_cost,
    )
    print("Saved:", REPORT_PATH)

    # Acceptance checks.
    assert n_train == 3200 and n_test == 800
    assert int(y_train.sum() + y_test.sum()) == 427
    assert list(X_all.columns) == FEATURE_COLUMNS
    assert X_all.isna().sum().sum() == 0
    assert set(X_all[SEGMENT_COLUMNS].sum(axis=1).unique()) == {1}
    assert len(FEATURE_COLUMNS) == X_all.shape[1]
    assert lr_metrics["tp"] + lr_metrics["tn"] + lr_metrics["fp"] + lr_metrics["fn"] == n_test
    assert np.allclose(
        lr_model.named_steps["scaler"].mean_,
        X_train.to_numpy().mean(axis=0),
    )
    assert rf_combos == 18
    assert xgb_combos == XGB_RANDOM_N_ITER
    assert champion_cv_score == max(rf_cv_score, xgb_cv_score)
    assert risk_threshold in THRESHOLDS
    assert risk_threshold == cheapest["threshold"]
    predict_text = PREDICT_PATH.read_text(encoding="utf-8")
    assert f"RISK_THRESHOLD = {risk_threshold!r}" in predict_text
    print("\nStep 2 acceptance checks passed.")


if __name__ == "__main__":
    main()
