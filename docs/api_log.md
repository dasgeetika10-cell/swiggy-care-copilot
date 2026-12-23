# Part F API Request Log & Batch vs. Real-Time Benchmark

## 1. Local Server Startup & Health Check

**Exact startup command:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

At startup, FastAPI's `lifespan` hook warms `model_v2.pkl`, `segmenter.pkl`, `customer_segments.csv`, `high_value_fences.json`, `orders_clean.csv`, `policy_chunks.jsonl`, `all-MiniLM-L6-v2`, and `ticket_mlp_v1.pt` once in memory.

### `GET /health` — HTTP `200` (`149.05 ms`)
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

---

## 2. `POST /predict-risk` Real HTTP Calls

### Call 1 — Known high-risk order (`ORD000266`) — HTTP `200` (`401.00 ms`)
**Request JSON:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
**Response JSON:**
```json
{
  "risk_probability": 0.7988817095756531,
  "threshold": 0.2,
  "is_high_risk": true
}
```

### Call 2 — Unseen customer (`C9999`), `%d-%m-%Y` date, omitted `order_id` & `is_high_value_order`, `18.5 km` — HTTP `200` (`450.30 ms`)
**Request JSON:**
```json
{
  "customer_id": "C9999",
  "order_date": "15-03-2026",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 18.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```
**Response JSON:**
```json
{
  "risk_probability": 0.8252226114273071,
  "threshold": 0.2,
  "is_high_risk": true
}
```

### Call 3 — Low-risk order (`ORD000002`) — HTTP `200` (`78.98 ms`)
**Request JSON:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
**Response JSON:**
```json
{
  "risk_probability": 0.09085819125175476,
  "threshold": 0.2,
  "is_high_risk": false
}
```

### Call 4 (Invalid payload rejection) — zero ETA, zero items, negative distance — HTTP `422` (`53.37 ms`)
**Request JSON:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 406,
  "delivery_distance_km": -1.0,
  "promised_eta_min": 0,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
**Response JSON:**
```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "items_count"],
      "msg": "Input should be greater than or equal to 1",
      "input": 0,
      "ctx": {"ge": 1}
    },
    {
      "type": "greater_than_equal",
      "loc": ["body", "delivery_distance_km"],
      "msg": "Input should be greater than or equal to 0",
      "input": -1.0,
      "ctx": {"ge": 0.0}
    },
    {
      "type": "greater_than",
      "loc": ["body", "promised_eta_min"],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {"gt": 0}
    }
  ]
}
```

### Call 4b (Non-finite float rejection) — `order_value_inr = NaN` / `Infinity` / `1e309` — HTTP `422` (`16.48 ms` / `3.53 ms` / `3.48 ms`)
All three non-finite JSON values are rejected safely with HTTP `422` (`_sanitize_validation_value` replaces `NaN`/`inf` with `"nan"`/`"inf"` before JSON serialization, e.g. `{"detail": [{"type": "finite_number", "loc": ["body", "order_value_inr"], "msg": "Input should be a finite number", "input": "nan"}]}`).

---

## 3. `POST /triage` Real HTTP Calls

### Call 1 — Late delivery ticket — HTTP `200` (`59.77 ms`)
**Request JSON:**
```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```
**Response JSON:**
```json
{
  "category": "late_delivery",
  "confidence": 0.9157683849334717
}
```

### Call 2 — Payment failure ticket — HTTP `200` (`68.91 ms`)
**Request JSON:**
```json
{
  "ticket_text": "upi transaction stuck and money was debited from my bank"
}
```
**Response JSON:**
```json
{
  "category": "payment_failure",
  "confidence": 0.9340929985046387
}
```

### Call 3 (Invalid payload rejection) — blank `ticket_text` — HTTP `422` (`16.16 ms`)
**Request JSON:**
```json
{
  "ticket_text": "   "
}
```
**Response JSON:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "ticket_text"],
      "msg": "Value error, ticket_text must not be blank",
      "input": "   ",
      "ctx": {"error": "ticket_text must not be blank"}
    }
  ]
}
```

---

## 4. `POST /ask` Real HTTP Calls (Session Isolation & Validation)

Note the two kinds of rejection below: a blank `session_id` returns HTTP `422` because the request fails schema validation before reaching the agent, whereas an unknown order ID (`ORD999999`) returns HTTP `200` because `/ask` received a valid request and the agent politely replied that it could not find the order.

### Call 1 — Introduce user in `sess-a` — HTTP `200` (`109.49 ms`)
**Request JSON:**
```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "sess-a"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-a",
  "answer": "Hello Aarav from Pune! I have saved your details and am ready to help with your order or policy questions. [MEMORY]",
  "trace": []
}
```

### Call 2 — Verify session isolation in `sess-b` — HTTP `200` (`60.69 ms`)
**Request JSON:**
```json
{
  "message": "What is my name?",
  "session_id": "sess-b"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-b",
  "answer": "Your name is unknown, and the order you complained about is none. [MEMORY]",
  "trace": []
}
```

### Call 3 — Order delay & P01 compensation check in `sess-a` — HTTP `200` (`131.20 ms`)
**Request JSON:**
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "sess-a"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-a",
  "answer": "Order ORD000266 arrived 104 minutes after the promised 30-minute ETA (134 minutes actual). Under late delivery compensation, you receive INR 100 wallet credit. [P01]",
  "trace": [
    {
      "thought": "Explicit well-formed order ID ORD000266 detected (wrong_or_missing_item); verify order details.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 verified; apply P01 late-delivery compensation rules.",
      "action": "check_delay_compensation",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ]
}
```

### Call 4 — Unknown well-formed order (`ORD999999`) polite refusal — HTTP `200` (`83.46 ms`)
**Request JSON:**
```json
{
  "message": "ORD999999 never reached me",
  "session_id": "sess-a"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-a",
  "answer": "I could not find order ORD999999 in our records. Please double-check the order ID and try again.",
  "trace": [
    {
      "thought": "Explicit well-formed order ID ORD999999 detected (late_delivery); verify order details.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD999999"},
      "observation": {"error": "Order ORD999999 was not found."}
    }
  ]
}
```

### Call 5 — Policy question with explicit order ID (`ORD000266`) — HTTP `200` (`63.38 ms`)
**Request JSON:**
```json
{
  "message": "How long does a card refund take for ORD000266?",
  "session_id": "sess-c"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-c",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Explicit well-formed order ID ORD000266 detected (refund_status); verify order details.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 verified; apply P01 late-delivery compensation rules.",
      "action": "check_delay_compensation",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Order ORD000266 verified; search policy handbook to answer policy question.",
      "action": "search_policy",
      "action_input": {"query": "How long does a card refund take for ORD000266?"},
      "observation": {
        "query": "How long does a card refund take for ORD000266?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.7002276204732902
          },
          {
            "chunk_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.4792932393115475
          },
          {
            "chunk_id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.43892201462434455
          }
        ]
      }
    }
  ]
}
```

### Call 6 — Refund risk inquiry (`ORD000266`) with `[MODEL]` attribution — HTTP `200` (`125.61 ms`)
**Request JSON:**
```json
{
  "message": "What is the refund risk for ORD000266?",
  "session_id": "sess-d"
}
```
**Response JSON:**
```json
{
  "session_id": "sess-d",
  "answer": "Model model_v2 predicts refund risk probability 0.7989 for order ORD000266 (threshold 0.20, high_risk=True). Under P01, the delivery delay is 104 minutes with INR 100 wallet credit. Under P12, high-risk orders receive human review before any automatic rejection. [MODEL]",
  "trace": [
    {
      "thought": "Explicit well-formed order ID ORD000266 detected (refund_status); verify order details.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 verified; apply P01 late-delivery compensation rules.",
      "action": "check_delay_compensation",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Refund risk requested for ORD000266; score with champion model_v2.",
      "action": "predict_refund_risk",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7988817095756531,
        "threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

### Call 7 (Invalid payload rejection) — blank `session_id` — HTTP `422` (`15.52 ms`)
**Request JSON:**
```json
{
  "message": "hello",
  "session_id": "   "
}
```
**Response JSON:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "session_id"],
      "msg": "Value error, session_id must not be blank",
      "input": "   ",
      "ctx": {"error": "session_id must not be blank"}
    }
  ]
}
```

---

## 5. Batch vs. Real-Time Prediction Benchmark (`src.predict`)

**Command run:** `.\.venv\Scripts\python.exe -m src.predict`  
**Environment:** CPU-only (`Intel64 Family 6 Model 158 Stepping 10, GenuineIntel`, 8 logical cores). `warm_up()` preloaded `model_v2.pkl`, `segmenter.pkl`, `customer_segments.csv`, and `high_value_fences.json` once before timing began.

The examples above time local HTTP requests. The table below times the Python prediction functions with the models already loaded. Batch timing includes reading and writing the CSV.

| Mode | Orders Scored | Total Time (ms) | Mean Time per Order (ms) |
| --- | ---: | ---: | ---: |
| Real-time (`predict_one`, 100 warm calls) | 100 | 7,589.00 | 75.8900 |
| Batch (`predict_batch`, incl. CSV read & write) | 4,000 | 401.14 | 0.1003 |

- **Probability parity (`25` representative orders, `rtol=0.0`):**
  - In-memory `predict_batch` vs. `predict_one`: max `|diff| = 0.000e+00` (`<= 1e-9` required).
  - Re-read `data/processed/orders_predictions.csv` vs. in-memory `predict_batch`: max `|diff| = 8.674e-17` (`<= 1e-6` required).

- Use batch scoring to build a nightly review queue from recently delivered orders.
- Use single-order scoring during a care chat when an agent needs the risk flag for one order.
- Batch scoring spreads the processing work across many orders, while single-order scoring returns a result without waiting for a batch.
