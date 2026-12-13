# Exploratory Data Analysis (EDA) Findings

**Command run:** `.\.venv\Scripts\python.exe -m src.data`  
**Sample used:** Deduplicated orders (**N = 4,000** unique orders across **1,048** customers; overall refund rate **10.675%**, **427** refund requests). For `restaurant_rating`, pre-imputation non-null observations (**N = 3,835**) are used so imputed medians do not distort distribution summaries.

## (a) Five-Number Summaries and Skewness

| Column | N | Min | Q1 | Median | Q3 | Max | Sample Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 4000 | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.5939 |
| `delivery_distance_km` | 4000 | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.0649 |
| `actual_delivery_min` | 4000 | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.5992 |
| `restaurant_rating` | 3835 | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 | -0.1368 |

**Most skewed column:** `order_value_inr` is by far the most skewed column (absolute sample skewness `12.5939` vs `2.5992` for `actual_delivery_min`), because log-normal order-value variation combined with 8 injected extreme outliers between `4,500` and `9,000 INR` produces a long upper tail far above the `311.0 INR` median.

## (b) 1.5 × IQR Outlier Counts

Using `lower_fence = Q1 - 1.5 × IQR` and `upper_fence = Q3 + 1.5 × IQR` on the deduplicated sample:

| Column | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Below Lower | Above Upper | Total Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 245.0 | 429.0 | 184.0 | -31.00 | 705.00 | 0 | 410 | 410 |
| `delivery_distance_km` | 2.4 | 5.4 | 3.0 | -2.10 | 9.90 | 0 | 105 | 105 |
| `actual_delivery_min` | 39.0 | 59.0 | 20.0 | 9.00 | 89.00 | 0 | 105 | 105 |
| `restaurant_rating` | 3.7 | 4.4 | 0.7 | 2.65 | 5.45 | 12 | 0 | 12 |

## (c) Numeric Correlations with `refund_requested` (Sorted by `|correlation|`)

Computed on deduplicated orders (`N = 4,000`, pairwise complete for `restaurant_rating` and `customer_age`), excluding `refund_requested` self-correlation (`1.0000`):

| Rank | Numeric Feature | Pearson Correlation | Absolute Correlation |
| ---: | --- | ---: | ---: |
| 1 | `actual_delivery_min` | 0.3323 | 0.3323 |
| 2 | `restaurant_rating` | -0.1226 | 0.1226 |
| 3 | `order_hour` | 0.0784 | 0.0784 |
| 4 | `items_count` | 0.0503 | 0.0503 |
| 5 | `avg_order_value_inr` | 0.0366 | 0.0366 |
| 6 | `orders_last_90d` | -0.0364 | 0.0364 |
| 7 | `customer_tenure_days` | -0.0175 | 0.0175 |
| 8 | `delivery_distance_km` | 0.0161 | 0.0161 |
| 9 | `promised_eta_min` | 0.0143 | 0.0143 |
| 10 | `customer_age` | -0.0074 | 0.0074 |
| 11 | `order_value_inr` | 0.0032 | 0.0032 |

`actual_delivery_min` (`+0.3323`) and `restaurant_rating` (`-0.1226`) show the strongest linear associations with refund requests, while raw `order_value_inr` (`+0.0032`) has almost zero linear correlation with refunds.

## (d) Refund Rates by Category (Deduplicated Orders, N=4,000)

### By `city_tier`

| `city_tier` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Tier-2 | 817 | 107 | 13.0967% |
| Metro | 3183 | 320 | 10.0534% |

### By `payment_mode`

| `payment_mode` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Cash on Delivery | 694 | 84 | 12.1037% |
| Wallet | 406 | 46 | 11.3300% |
| Card | 743 | 80 | 10.7672% |
| UPI | 2157 | 217 | 10.0603% |

### By `weather`

| `weather` | Orders | Refunds | Refund Rate (%) |
| --- | ---: | ---: | ---: |
| Rain | 770 | 113 | 14.6753% |
| Clear | 3230 | 314 | 9.7214% |

Rainy weather (`14.68%` vs `9.72%` clear) and Tier-2 cities (`13.10%` vs `10.05%` Metro) show higher refund rates, consistent with delivery delays driving refund complaints.
