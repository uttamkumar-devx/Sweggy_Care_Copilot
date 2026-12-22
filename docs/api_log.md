# API request log, timings and batch versus real-time (Part F)

This file records real requests sent to the local FastAPI service in `app.py`.
The server ran on localhost only (127.0.0.1, port 8000) on Windows 11 with
Python 3.11.9. A small `httpx` client sent each request and timed it with
`time.perf_counter()`; the reported time is the full round trip from sending
the request to reading the response, in milliseconds. All JSON below is the
actual response body, unchanged.

## Start command

Run this from the repository root:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

## GET /health (check before the POST calls)

Time: **3.12 ms**, status **200**.

Request: `GET /health`

Response:

```json
{
  "status": "ok",
  "model_version": "v2",
  "model_file": "models\\model_v2.pkl",
  "model_loaded": true,
  "ticket_model_version": "ticket_mlp_v1",
  "risk_threshold": 0.2
}
```

## POST /predict-risk

Uses the Part B champion model v2 and `RISK_THRESHOLD = 0.2`.
`risk_flag` is true when `risk_probability >= 0.2`.
The orders are real rows from `data/processed/orders_clean.csv`.

| # | Input | Status | Time (ms) | Result |
| --- | --- | --- | --- | --- |
| 1 | `ORD000266` (valid) | 200 | 122.43 | probability 0.8080620765686035, flag true |
| 2 | `ORD000001` (valid) | 200 | 51.12 | probability 0.16468362510204315, flag false |
| 3 | `ORD001627` (valid) | 200 | 42.47 | probability 0.24087758362293243, flag true |
| 4 | `ORD000266` without `customer_id` (invalid) | 422 | 4.16 | rejected with `Invalid request` |

The first call is slower because it warms the model and feature setup; later
calls take about 42 to 51 ms.

### Pair 1 - valid order ORD000266 (status 200, 122.43 ms)

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "08-05-2026",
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

Response:

```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.8080620765686035,
  "risk_threshold": 0.2,
  "risk_flag": true,
  "model_version": "v2"
}
```

### Pair 2 - valid order ORD000001 (status 200, 51.12 ms)

Request:

```json
{
  "order_id": "ORD000001",
  "customer_id": "C0304",
  "order_date": "15-02-2026",
  "order_hour": 21,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 334,
  "delivery_distance_km": 2.4,
  "promised_eta_min": 31,
  "actual_delivery_min": 60,
  "restaurant_rating": 3.8,
  "customer_age": 30.0,
  "customer_tenure_days": 978,
  "orders_last_90d": 18,
  "avg_order_value_inr": 283,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000001",
  "risk_probability": 0.16468362510204315,
  "risk_threshold": 0.2,
  "risk_flag": false,
  "model_version": "v2"
}
```

### Pair 3 - valid order ORD001627 (status 200, 42.47 ms)

Request:

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "16-03-2026",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```

Response:

```json
{
  "order_id": "ORD001627",
  "risk_probability": 0.24087758362293243,
  "risk_threshold": 0.2,
  "risk_flag": true,
  "model_version": "v2"
}
```

### Pair 4 - invalid request, missing customer_id (status 422, 4.16 ms)

Request (same order as pair 1, with `customer_id` removed):

```json
{
  "order_id": "ORD000266",
  "order_date": "08-05-2026",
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

Response:

```json
{
  "error": "Invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

## POST /triage

Uses the Part C classifier `ticket_mlp_v1` (sentence embeddings + PyTorch
network). The first call loads the embedding model and the network, so it is
slow (2,523.32 ms). Later calls take about 17 to 19 ms.

| # | Input | Status | Time (ms) | Result |
| --- | --- | --- | --- | --- |
| 1 | "my order has not arrived and it is late" | 200 | 2523.32 | late_delivery, confidence 0.8651022911071777 |
| 2 | "I was charged twice for my payment but the order did not go through" | 200 | 18.97 | payment_failure, confidence 0.8992992043495178 |
| 3 | "The app freezes whenever I open the cart" | 200 | 17.42 | app_or_account, confidence 0.9258453845977783 |
| 4 | blank text `"   "` (invalid) | 422 | 3.04 | rejected with `Invalid request` |

### Pair 1 - valid late delivery ticket (status 200, 2523.32 ms)

Request:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.8651022911071777,
  "model_version": "ticket_mlp_v1"
}
```

### Pair 2 - valid payment ticket (status 200, 18.97 ms)

Request:

```json
{
  "text": "I was charged twice for my payment but the order did not go through"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.8992992043495178,
  "model_version": "ticket_mlp_v1"
}
```

### Pair 3 - valid app ticket (status 200, 17.42 ms)

Request:

```json
{
  "text": "The app freezes whenever I open the cart"
}
```

Response:

```json
{
  "category": "app_or_account",
  "confidence": 0.9258453845977783,
  "model_version": "ticket_mlp_v1"
}
```

### Pair 4 - invalid request, blank text (status 422, 3.04 ms)

Request:

```json
{
  "text": "   "
}
```

Response:

```json
{
  "error": "Invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be blank",
      "type": "value_error"
    }
  ]
}
```

## POST /ask

Uses the Part E agent `run_agent` with one `Memory` object per `session_id`.
Pairs 1 to 3 use the same session `log-ask-1`, so pair 2 shows the remembered
order without an order ID in the message.

| # | Input (session `log-ask-1`) | Status | Time (ms) | Result |
| --- | --- | --- | --- | --- |
| 1 | "My order ORD000266 was very late." | 200 | 99.42 | delay 104 min, INR 100, P01; tools: get_order_details, check_delay_compensation, predict_refund_risk; rule R2 |
| 2 | "Will I get any compensation for it?" | 200 | 53.07 | uses remembered order ORD000266; tools: get_order_details, check_delay_compensation; rule R3 |
| 3 | "How long does a card refund take?" | 200 | 89.33 | cites P02 (score 0.7222); tool: search_policy; rule R7 |
| 4 | empty message `""` with session `log-ask-invalid` (invalid) | 422 | 1.85 | rejected with `Invalid request` |

### Pair 1 - valid order message, first turn in the session (status 200, 99.42 ms)

Request:

```json
{
  "session_id": "log-ask-1",
  "message": "My order ORD000266 was very late."
}
```

Response:

```json
{
  "session_id": "log-ask-1",
  "answer": "Order ORD000266 had a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Policy P01 gives INR 100 compensation. [P01]",
  "trace": [
    {
      "thought": "Valid order ID ORD000266 found (ticket class late_delivery); look up the order details.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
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
      "thought": "Order found; apply policy P01 for late-delivery compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Valid order ID with an existing order; also score refund risk with model v2.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8080620765686035,
        "risk_threshold": 0.2,
        "risk_flag": true
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "plan": {
    "rule": "R2",
    "thought": "Message has the valid order ID ORD000266; use the order tools."
  },
  "refused": false
}
```

### Pair 2 - valid follow-up without an order ID, same session (status 200, 53.07 ms)

Request:

```json
{
  "session_id": "log-ask-1",
  "message": "Will I get any compensation for it?"
}
```

Response:

```json
{
  "session_id": "log-ask-1",
  "answer": "Order ORD000266 had a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Policy P01 gives INR 100 compensation. [P01]",
  "trace": [
    {
      "thought": "No order ID in the message, but it asks about lateness or compensation and memory has last order ORD000266; look it up.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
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
      "thought": "Remembered order found; apply policy P01 for late-delivery compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ],
  "plan": {
    "rule": "R3",
    "thought": "No order ID; use the remembered order ORD000266 from key facts."
  },
  "refused": false
}
```

### Pair 3 - valid policy question, same session (status 200, 89.33 ms)

Request:

```json
{
  "session_id": "log-ask-1",
  "message": "How long does a card refund take?"
}
```

Response:

```json
{
  "session_id": "log-ask-1",
  "answer": "Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID, no memory cue and ticket class refund_status; treat as a policy question and search the handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was placed.",
            "score": 0.7221833914792252
          },
          {
            "chunk_id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer\nreceives a 50 INR wallet credit. When it arrives 60 minutes or more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.",
            "score": 0.37895639955517824
          },
          {
            "chunk_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed\nautomatically within 48 hours. If the reversal has not appeared after 48 hours,\nthe customer should contact care with the transaction reference.",
            "score": 0.3723878711012947
          }
        ]
      }
    }
  ],
  "tools_called": [
    "search_policy"
  ],
  "plan": {
    "rule": "R7",
    "thought": "Policy question or issue report; search the policy handbook."
  },
  "refused": false
}
```

### Pair 4 - invalid request, empty message (status 422, 1.85 ms)

Request:

```json
{
  "session_id": "log-ask-invalid",
  "message": ""
}
```

Response:

```json
{
  "error": "Invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

## Batch versus real-time timing

`python -m src.predict` check output (run after the HTTP log, same machine):

```text
Batch vs single max difference (20 orders): 0.000e+00
Re-read CSV max difference: 0.000e+00
100 predict_one calls: total 3.6602 s, average 36.60 ms per call
One predict_batch call (4,000 orders): total 0.0852 s, 0.0213 ms per order
Batch vs real-time checks passed.
```

| Mode | Function | Calls / orders | Total time | Time per order |
| --- | --- | --- | --- | --- |
| Real-time (one record) | `predict_one` | 100 calls | 3.6602 s | 36.60 ms per call |
| Batch (whole file) | `predict_batch` | 4,000 orders in one call | 0.0852 s | 0.0213 ms per order |

Agreement: for 20 orders the in-memory probabilities from `predict_batch`
match `predict_one` with a largest difference of **0.000e+00** (limit 1e-9),
and the re-read CSV matches with a largest difference of **0.000e+00**
(limit 1e-6). The batch call reads the CSV, builds features, scores all 4,000
orders and writes the output CSV. The timing run warms the model before the
100 calls and uses the same first 100 orders.

## Care use cases: which mode to use and why

- **Real-time (`predict_one`)** is for live care: each `POST /predict-risk`
  call and each `predict_refund_risk` tool call in the agent, where a customer
  or agent is waiting for one order's result now. It takes about 37 ms per
  order, which is fast enough to sit inside a chat reply.
- **Batch (`predict_batch`)** is for the proactive care list. A nightly job
  scores all 4,000 orders in one pass (about 0.09 s, 0.0213 ms per order) and
  writes `order_id, risk_probability, risk_flag` for the team to review the
  next morning before complaints arrive.
- Batch is about 1,700 times faster per order because it loads the model and
  builds features once for the whole file instead of once per order.
- Live chat messages (the `/ask` endpoint), ticket routing (`/triage`) and
  single-order lookups must use real-time mode; only the whole-file scoring
  job and scheduled risk reports should use batch mode.
