# Model Registry

| Version | File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (Cutoff) | Date |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `v1` | `models/model_v1.pkl` | `data/processed/orders_model.csv` (80% stratified train split, `N=3,200`) | `Pipeline(StandardScaler, LogisticRegression)` | `max_iter=1000`, `random_state=42`, default `C=1.0`, `l2` | 0.7912 | `0.3429` (`cutoff = 0.50`) | 2026-12-14 |
| `v2` | `models/model_v2.pkl` | `data/processed/orders_model.csv` (80% stratified train split, `N=3,200`) | `XGBClassifier` | `n_estimators=250`, `max_depth=2`, `learning_rate=0.02`, `min_child_weight=3`, `subsample=0.7`, `colsample_bytree=0.7`, `eval_metric="logloss"`, `n_jobs=1`, `random_state=42` | 0.7962 | `0.3462` (`cutoff = 0.50`) / `0.4188` (`RISK_THRESHOLD = 0.20`) | 2026-12-14 |

**Auxiliary Part B artifact:** `models/segmenter.pkl` (`StandardScaler` + `KMeans(n_clusters=3, random_state=42, n_init=10)` + cluster-ID-to-name map trained on `1,048` customers from `data/processed/orders_features.csv`).
