# Data Audit and Cleaning Report

**Command run:** `.\.venv\Scripts\python.exe -m src.data` and `.\.venv\Scripts\python.exe -m src.features`  
**Environment verified:** Python `3.13.7`, `numpy==2.2.6`, `pandas==2.3.3`

## 1. Raw Dataset Overview

- `data/raw/orders.csv`: **4,080 rows × 21 columns**
- `data/raw/tickets.csv`: **900 rows × 4 columns**
- Exact fully duplicated rows in `orders.csv`: **80**
- Unique orders after deduplication: **4,000** across **1,048** distinct customers (`refund_requested = 1`: **427** orders, **10.675%**)

## 2. Schema and Missing Values (`orders.csv`)

| Column | Raw Dtype | Missing (Raw, N=4,080) | Missing (Deduplicated, N=4,000) |
| --- | --- | ---: | ---: |
| `order_id` | `object` | 0 | 0 |
| `customer_id` | `object` | 0 | 0 |
| `order_date` | `object` | 0 | 0 |
| `order_hour` | `int64` | 0 | 0 |
| `city` | `object` | 0 | 0 |
| `city_tier` | `object` | 0 | 0 |
| `cuisine_category` | `object` | 0 | 0 |
| `membership_level` | `object` | 0 | 0 |
| `payment_mode` | `object` | 0 | 0 |
| `weather` | `object` | 0 | 0 |
| `items_count` | `int64` | 0 | 0 |
| `order_value_inr` | `int64` | 0 | 0 |
| `delivery_distance_km` | `float64` | 0 | 0 |
| `promised_eta_min` | `int64` | 0 | 0 |
| `actual_delivery_min` | `int64` | 0 | 0 |
| `restaurant_rating` | `float64` | 169 | 165 |
| `customer_age` | `float64` | 195 | 189 |
| `customer_tenure_days` | `int64` | 0 | 0 |
| `orders_last_90d` | `int64` | 0 | 0 |
| `avg_order_value_inr` | `int64` | 0 | 0 |
| `refund_requested` | `int64` | 0 | 0 |

## 3. Numeric Summary (`df.describe()` on Raw `orders.csv`, N=4,080)

| Column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_hour` | 4080 | 17.2833 | 3.7804 | 10.0 | 14.00 | 18.0 | 20.00 | 23.0 |
| `items_count` | 4080 | 3.5892 | 1.5836 | 1.0 | 2.00 | 3.0 | 5.00 | 9.0 |
| `order_value_inr` | 4080 | 397.3439 | 370.3997 | 95.0 | 244.75 | 312.0 | 430.00 | 8874.0 |
| `delivery_distance_km` | 4080 | 4.1320 | 2.3687 | 0.4 | 2.40 | 3.7 | 5.40 | 14.0 |
| `promised_eta_min` | 4080 | 36.5123 | 9.9172 | 15.0 | 29.00 | 35.0 | 42.00 | 80.0 |
| `actual_delivery_min` | 4080 | 50.9583 | 18.8397 | 13.0 | 39.00 | 49.0 | 59.00 | 290.0 |
| `restaurant_rating` | 3911 | 4.0840 | 0.4919 | 2.5 | 3.70 | 4.1 | 4.40 | 5.0 |
| `customer_age` | 3885 | 40.7977 | 13.8887 | 18.0 | 28.00 | 41.0 | 53.00 | 65.0 |
| `customer_tenure_days` | 4080 | 557.5735 | 293.4215 | 3.0 | 417.75 | 588.0 | 755.00 | 1309.0 |
| `orders_last_90d` | 4080 | 10.9130 | 5.7751 | 1.0 | 5.00 | 13.0 | 15.00 | 22.0 |
| `avg_order_value_inr` | 4080 | 370.7203 | 184.1743 | 156.0 | 262.00 | 298.5 | 355.00 | 963.0 |
| `refund_requested` | 4080 | 0.1069 | 0.3090 | 0.0 | 0.00 | 0.0 | 0.00 | 1.0 |

## 4. Cleaning Decisions (`clean_orders`)

1. **Exact deduplication:** Dropped 80 exact duplicate rows (`keep="first"`), leaving **4,000** rows with unique `order_id` values.
2. **Date parsing:** Converted `order_date` from raw `DD-MM-YYYY` text using explicit format `%d-%m-%Y` and persisted cleaned dates to `data/processed/orders_clean.csv` in ISO `%Y-%m-%d` format.
3. **Missing value imputation:**
   - `restaurant_rating` (165 missing after deduplication): filled with the **median (`4.1`)** rather than the mean (`4.0841`) because restaurant ratings are bounded (`2.5` to `5.0`), slightly left-skewed (`-0.1368`), and recorded in `0.1`-point increments; the median preserves an exact observed rating value and resists extreme low-rating skew.
   - `customer_age` (189 missing after deduplication): filled with the **median (`41.0`)** rather than the mean (`40.8670`) because customer age is bounded (`18` to `65`) and integer-valued in the generator; the median provides a robust central age without creating fractional ages.
4. **High-value outlier flagging (`is_high_value_order`):**
   - Computed 1.5×IQR fences on deduplicated `order_value_inr`: `Q1 = 245.0 INR`, `Q3 = 429.0 INR`, `IQR = 184.0 INR`, `lower_fence = -31.0 INR`, `upper_fence = 705.0 INR`.
   - Flagged **410** orders (`order_value_inr > 705.0`) in `is_high_value_order` and saved the fences to `data/processed/high_value_fences.json` for inference consistency.
   - **Why retaining flagged orders is right:** The 410 flagged orders include roughly 10% of the dataset—mostly legitimate large-basket orders from higher-AOV customers—alongside the 8 injected extreme values (`4,500–9,000 INR`). Deleting all 410 rows would silently remove an entire valid customer spending tier and distort downstream refund-risk calibration, whereas flagging them preserves the true order mix while letting models account for high-value behavior.

- **Cleaned output (`data/processed/orders_clean.csv`):** **4,000 rows × 22 columns**, **0 missing cells**, **4,000 unique `order_id` values**.

## 5. Feature Engineering Audit (`build_features`)

- **Distance bands (`distance_band`):** Binned `delivery_distance_km` (observed range `0.4` to `14.0` km) using manually chosen edges `[0.0, 3.0, 6.0, 10.0, inf]` with `include_lowest=True` and right-closed intervals (`[0.0, 3.0]`, `(3.0, 6.0]`, `(6.0, 10.0]`, `(10.0, inf)`), producing `0-3 km` (1,525 orders), `3-6 km` (1,725), `6-10 km` (654), and `10+ km` (96) with zero missing assignments and full coverage for any unseen nonnegative distance.
- **Ordinal encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding would be wrong because it sorts `Basic`, `Gold`, `Silver` (`0, 1, 2`), falsely placing `Gold` between `Basic` and `Silver`. Defining the explicit mapping preserves the monotonic business hierarchy `Basic < Silver < Gold` for linear and distance-based models.
- **Scaling deferred to modelling (leakage prevention):** Scaling numeric features inside `build_features` would leak test-set means and standard deviations into training whenever scaling is computed across all 4,000 rows; deferring `StandardScaler` to the Part B training pipeline keeps test statistics strictly out of the fitted transformation. As a known simplification prescribed by the brief, the Part A imputation medians, IQR fences, and Part B customer segmentation use all rows in the dataset.
- **Feature output (`data/processed/orders_features.csv`):** **4,000 rows × 44 columns**, **0 missing cells**.
