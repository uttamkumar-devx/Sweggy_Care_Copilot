# Model registry

All models are trained on `data/processed/orders_model.csv` and saved with joblib. `RISK_THRESHOLD` in `src/predict.py` is the decision threshold for both versions.

| Version | File name | Training data file | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | model_v1.pkl | data/processed/orders_model.csv | Logistic regression (untuned baseline) | C=1.0, max_iter=1000, solver=lbfgs, StandardScaler | 0.7840 | 0.3429 | 2026-12-22 |
| v2 | model_v2.pkl | data/processed/orders_model.csv | XGBoost (tuned champion) | colsample_bytree=0.8, learning_rate=0.01, max_depth=3, min_child_weight=5, n_estimators=400, subsample=0.9 | 0.7862 | 0.3495 | 2026-12-22 |
