# Part B Modelling Report: Customer Segmentation & Refund Risk

**Commands run:** `.\.venv\Scripts\python.exe -m src.segments` and `.\.venv\Scripts\python.exe -m src.train`  
**Random seed:** `random_state=42` (`XGBClassifier` configured with `n_jobs=1, random_state=42`)

---

## 1. Customer Segmentation (`src/segments.py`)

Customer-level attributes (`orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`) were verified to agree across repeated orders for all **1,048** unique customers and standardized before fitting K-Means (`n_init=10`, `random_state=42`).

### K-Means Selection (`K = 2` to `6`)

| K | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 1473.6338 | 0.5337 |
| **3** | **465.9061** | **0.7000** |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

**Choice of K (`K = 3`):** Inertia drops sharply by `1,007.73` from `K = 2` (`1473.6338`) to `K = 3` (`465.9061`) before flattening out (`362.4480` at `K = 4`), forming a clear elbow at `K = 3`. At the same time, the silhouette score reaches a strong maximum of `0.7000` at `K = 3` (well above `0.5337` at `K = 2` and `0.5825` at `K = 4`). Both criteria agree cleanly on three distinct customer segments.

### Segment Profile Table (`1,048` Customers, `4,000` Orders)

| Segment | Customers | Mean `orders_last_90d` | Mean `avg_order_value_inr` (INR) | Mean `customer_tenure_days` | Orders | Order-Level Refund Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frequent Value Regulars | 412 | 14.00 | 278.58 | 704.57 | 2605 | 9.90% |
| New Occasional | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41% |
| High-Spend Loyalists | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78% |

---

## 2. Train / Test Split & Feature Matrix (`src/train.py`)

- **Predictor matrix `X`:** `4,000 × 40` ordered numeric `float64` columns (19 numeric/derived/ordinal features, 14 Part A fixed `drop_first=False` dummies, 4 `distance_band` dummies, 3 `segment` dummies). Identifiers, `refund_requested`, `order_date`, `city`, `membership_level`, and raw string category labels are excluded from `X`.
- **Stratified 80/20 split (`random_state=42`):**
  - **Train:** `3,200` orders (`2,858` non-refund `0`, `342` refund `1`; `10.6875%` positive)
  - **Test:** `800` orders (`715` non-refund `0`, `85` refund `1`; `10.6250%` positive)
- **Split caveats:** This delivered-order model uses `actual_delivery_min` (and derived `delay_min` / `delay_ratio`), so it scores orders at or after delivery rather than at checkout. Because the stratified split is at the order level, `468` customers appear in both train and test sets, meaning test scores reflect order-level generalization across existing customer behavior rather than strictly unseen customers.

---

## 3. Baseline Models & 5-Fold Stratified Cross-Validation

- **Always-"no refund" test accuracy:** **`0.8938`** (`715 / 800`). Accuracy is a poor measure here because predicting "no refund" on every order achieves nearly 90% accuracy solely from class imbalance while catching **0 of 85** actual refund requests. Metrics focused on the minority positive class—precision, recall, F1, ROC AUC, and average precision—are required to evaluate whether risky orders are actually detected.

### Untuned Logistic Regression Test Confusion Matrix (cutoff `0.50`)

| Actual \ Predicted | Predicted `0` (No Refund) | Predicted `1` (Refund) |
| --- | ---: | ---: |
| **Actual `0` (No Refund)** | 713 (TN) | 2 (FP) |
| **Actual `1` (Refund)** | 67 (FN) | 18 (TP) |

### Baseline Comparison (`40` Features, 5-Fold Stratified CV on Training Set)

| Model | Test Precision (`0.50`) | Test Recall (`0.50`) | Test F1 (`0.50`) | Test ROC AUC | Train ROC AUC | 5-Fold CV ROC AUC (Mean ± Std) | Train − CV Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression (`StandardScaler` Pipeline) | 0.9000 | 0.2118 | 0.3429 | 0.7912 | 0.7892 | 0.7624 ± 0.0248 | 0.0269 |
| RandomForest (`oob_score=True`) | 0.9412 | 0.1882 | 0.3137 | 0.7456 | 1.0000 | 0.7281 ± 0.0267 | 0.2719 |
| XGBoost (`n_jobs=1`) | 0.6522 | 0.1765 | 0.2778 | 0.7215 | 1.0000 | 0.7164 ± 0.0162 | 0.2836 |

- **Overfitting diagnosis:**
  - `LogisticRegression`: `train − CV` gap is only `0.0269`, showing minimal overfitting and strong generalization; it leads untuned CV ROC AUC (`0.7624`) and is saved as `models/model_v1.pkl`.
  - `RandomForest`: `train ROC AUC = 1.0000` vs `CV = 0.7281` (gap `0.2719`), showing severe overfitting from unpruned trees memorizing training rows.
  - `XGBoost`: `train ROC AUC = 1.0000` vs `CV = 0.7164` (gap `0.2836`), likewise showing heavy overfitting under default depth and learning rate.

---

## 4. Hyperparameter Tuning & Champion Selection

Both ensembles were tuned on the same 5 stratified training folds using **`scoring="average_precision"`**, chosen because positive refund cases are uncommon (`10.69%`) and average precision rewards ranking true refund requests ahead of false alarms across thresholds.

- **Random Forest (`GridSearchCV`, 27 combinations):** `n_estimators` ∈ `{150, 250, 350}`, `max_depth` ∈ `{4, 6, 8}`, `min_samples_leaf` ∈ `{2, 5, 10}` (`best_params_`: `{'max_depth': 6, 'min_samples_leaf': 2, 'n_estimators': 350}`).
- **XGBoost (`RandomizedSearchCV`, 20 iterations, `n_jobs=1`, `random_state=42`):** sampled across `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, and `min_child_weight` (`best_params_`: `{'subsample': 0.7, 'n_estimators': 250, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.02, 'colsample_bytree': 0.7}`).

| Tuned Model | Candidates | CV Avg Precision | Test Avg Precision | Test Precision (`0.50`) | Test Recall (`0.50`) | Test F1 (`0.50`) | Test ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuned RandomForest | 27 | 0.4030 | 0.4726 | 0.9375 | 0.1765 | 0.2970 | 0.7805 |
| **Tuned XGBoost (Champion)** | **20** | **0.4129** | **0.4833** | **0.9474** | **0.2118** | **0.3462** | **0.7962** |

**Champion choice:** **Tuned XGBoost** is selected strictly by higher 5-fold CV `average_precision` (`0.4129` vs `0.4030`) and saved as `models/model_v2.pkl` (not chosen from test metrics).

---

## 5. Cost-Based Decision Threshold (`15 × FP + 120 × FN` INR)

Using INR `15` per false positive (proactive check on a non-refund order) and INR `120` per false negative (unprevented refund):

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.20** | **649** | **66** | **45** | **40** | **0.3774** | **0.4706** | **0.4188** | **6,390** |
| 0.30 | 692 | 23 | 57 | 28 | 0.5490 | 0.3294 | 0.4118 | 7,185 |
| 0.40 | 710 | 5 | 63 | 22 | 0.8148 | 0.2588 | 0.3929 | 7,635 |
| 0.50 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8,055 |

- **Selected `RISK_THRESHOLD`:** **`0.20`** (recorded in `src/predict.py`), which minimizes total test cost at **INR 6,390** while raising recall from `0.2118` (at `0.50`) to `0.4706`.
- **Limitation:** Because this threshold comparison was performed directly on the held-out test set as specified by the brief, INR 6,390 is an in-sample threshold selection figure rather than an independent estimate of future deployment cost.

---

## 6. Regularization & Feature Interpretation

### L1 vs L2 Logistic Regression (`solver="liblinear"`, `C=0.2`, scikit-learn `1.8.0`)

Both models used identical training rows and `StandardScaler` inside the pipeline (`l1_ratio=0.0` for L2, `l1_ratio=1.0` for L1):
- **L2 zero coefficients:** `0` of `40`
- **L1 zero coefficients:** `17` of `40`
- **Features removed by L1 (`17`):** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `order_dayofweek`, `delay_ratio`, `membership_level_code`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `distance_band_3-6 km`, `distance_band_6-10 km`, `segment_Frequent Value Regulars`, `segment_New Occasional`.

### Baseline Random Forest OOB (`0.9031`), Impurity & Test Permutation Importance

| Rank | Feature | Impurity Importance | Test Permutation ROC AUC (Mean ± Std) |
| ---: | --- | ---: | ---: |
| 1 | `delay_ratio` | 0.1095 | 0.0417 ± 0.0174 |
| 2 | `delay_min` | 0.1001 | 0.0293 ± 0.0144 |
| 3 | `actual_delivery_min` | 0.0867 | 0.0107 ± 0.0072 |
| 4 | `value_per_item` | 0.0577 | 0.0026 ± 0.0078 |
| 5 | `avg_order_value_inr` | 0.0551 | 0.0031 ± 0.0074 |
| 6 | `order_value_inr` | 0.0550 | -0.0094 ± 0.0099 |
| 7 | `customer_tenure_days` | 0.0527 | 0.0078 ± 0.0034 |
| 8 | `delivery_distance_km` | 0.0520 | 0.0015 ± 0.0079 |
| 9 | `restaurant_rating` | 0.0491 | 0.0207 ± 0.0129 |
| 10 | `promised_eta_min` | 0.0448 | -0.0005 ± 0.0063 |

**Business interpretation:** The top delay features (`delay_ratio`, `delay_min`, `actual_delivery_min`) and `restaurant_rating` make clear operational sense because late deliveries and lower-rated kitchens are the primary triggers for refund requests. When features are shuffled on the test set (`scoring="roc_auc"`), `delay_ratio` (`+0.0417`), `delay_min` (`+0.0293`), `restaurant_rating` (`+0.0207`), `actual_delivery_min` (`+0.0107`), and `customer_tenure_days` (`+0.0078`) carry genuine signal, whereas `order_value_inr` showed little predictive value in this permutation test (`-0.0094 ± 0.0099`), along with `promised_eta_min` (`-0.0005 ± 0.0063`), `delivery_distance_km` (`+0.0015 ± 0.0079`), `value_per_item` (`+0.0026 ± 0.0078`), and `avg_order_value_inr` (`+0.0031 ± 0.0074`) whose impurity ranks are inflated by high-cardinality continuous splits.

---

## 7. Fairness Check by `city_tier` (`RISK_THRESHOLD = 0.20`)

| `city_tier` | Test Orders (`n`) | Actual Positives | Predicted-Risk Share (Demographic Parity) | Recall (TPR) | False Positive Rate (FPR) | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metro | 634 | 67 | 0.1151 | 0.4478 | 0.0758 | 0.4110 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.1554 | 0.3030 |
| **Absolute Gap** | — | — | **0.0837** | **0.1078** | **0.0796** | **0.1079** |

- **Caveat:** Treat these gaps as indicative only because the `Tier-2` test slice contains only **18 positive orders** (out of 166), so even two orders shifting classification changes Tier-2 recall by ~11 percentage points.
- **Assessment & mitigation:** Tier-2 orders are flagged nearly twice as often (`19.88%` vs `11.51%`, with FPR `0.1554` vs `0.0758` and lower precision `0.3030` vs `0.4110`) because Tier-2 orders experience longer average delivery delays and a higher base refund rate (`13.10%` vs `10.05%` in Metro). While flagging higher-delay Tier-2 orders recovers more refunds (`55.56%` recall vs `44.78%`), a ~`8.4–10.8` percentage-point gap in flagging/FPR/precision warrants attention before automated enforcement. As a concrete mitigation, I would calibrate predicted probabilities or evaluate tier-specific review thresholds (paired with realistic Tier-2 ETA calibration so proactive care checks target unexpected delays rather than structural city-tier baseline differences).
