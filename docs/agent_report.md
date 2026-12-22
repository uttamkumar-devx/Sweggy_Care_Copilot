# Agent report (Part E)

## Part E Step 1 - Tools (src/tools.py)

All four tools are plain Python functions in `src/tools.py` with docstrings.
Each returns a dictionary. Bad order IDs return an `{"error": ...}`
dictionary and never raise an exception.

### Tool contracts

| Tool | Input | Return keys | Error behaviour |
| --- | --- | --- | --- |
| `get_order_details(order_id)` | Order ID (ORD + 6 digits) | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level | {"error": ...} for malformed (not ORD + 6 digits) or not found |
| `check_delay_compensation(order_id)` | Order ID | delay_min, compensation_inr, policy_id (P01) | {"error": ...} from get_order_details |
| `predict_refund_risk(order_id)` | Order ID | order_id, risk_probability, risk_threshold, risk_flag (bool) | {"error": ...} from get_order_details |
| `search_policy(query)` | Policy question text | query, results (top 3, each chunk_id, text, score) | {"error": ...} for an empty or non-string query |

All reads use files already built in earlier parts:

- `data/processed/orders_clean.csv` (Part A) for order details and risk features.
- `src.predict.predict_one` (Part A `build_features` + `make_model_matrix`,
  then `models/model_v2.pkl`) for refund risk. The flag uses the Part B
  threshold `RISK_THRESHOLD = 0.2`.
- `src.rag.retrieve` (Part D section store) for the top 3 policy chunks.

### Example: `get_order_details("ORD000266")`

```json
{
  "order_id": "ORD000266",
  "city": "Bengaluru",
  "payment_mode": "UPI",
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "delay_min": 104,
  "order_value_inr": 406,
  "membership_level": "Gold"
}
```

The delay is computed as `actual_delivery_min - promised_eta_min` = 134 - 30 =
104 minutes. Malformed IDs (must match `ORD` followed by **exactly six
digits**) and unknown IDs return an error key:

| Call | Bad input | Returned error (no exception raised) |
| --- | --- | --- |
| `get_order_details("ORD00026")` | 5 digits, malformed | Malformed order ID 'ORD00026': expected ORD followed by exactly 6 digits (for example ORD000266). |
| `get_order_details("not-an-id")` | not an order ID | Malformed order ID 'not-an-id': expected ORD followed by exactly 6 digits (for example ORD000266). |
| `get_order_details("ORD999999")` | well formed but missing | Order ID not found: ORD999999. |
| `check_delay_compensation("ORD999999")` | missing order | Order ID not found: ORD999999. |
| `predict_refund_risk("ORD00026")` | malformed order | Malformed order ID 'ORD00026': expected ORD followed by exactly 6 digits (for example ORD000266). |
| `search_policy("   ")` | blank query | Query must be a non-empty string. |

### Example: `check_delay_compensation` applies P01 exactly

Policy P01: delay of 30 minutes or more gives INR 50; delay of 60 minutes or
more gives INR 100; otherwise INR 0. The five scenario orders include both
boundary cases (30 minutes gives INR 50; 29 minutes gives INR 0).

| Order | delay_min | Compensation | Policy | Expected | Note |
| --- | --- | --- | --- | --- | --- |
| ORD000266 | 104 | INR 100 | P01 | match | scenario 1: 60+ minutes |
| ORD000047 | 58 | INR 50 | P01 | match | scenario 2: 30 to 59 minutes |
| ORD000009 | 30 | INR 50 | P01 | match | scenario 3: exact 30-minute boundary |
| ORD000001 | 29 | INR 0 | P01 | match | scenario 4: exact 29 minutes, below limit |
| ORD000002 | 8 | INR 0 | P01 | match | scenario 5: well below limit |

Each result also includes `"policy_id": "P01"`. Malformed or missing IDs
return the error from `get_order_details`.

### Example: `predict_refund_risk` uses champion model v2

| Order | Risk probability | Threshold | risk_flag |
| --- | --- | --- | --- |
| ORD000266 | 0.8081 | 0.20 | True |
| ORD000002 | 0.0913 | 0.20 | False |

`predict_refund_risk("ORD000266")` returns
`risk_probability = 0.8081`, above the threshold
0.2, so `risk_flag = True`. `ORD000002` has probability
0.0913, below the threshold, so `risk_flag = False`.
The threshold is in the returned dictionary as `risk_threshold`.

### Example: `search_policy`

Call: `search_policy("How long do UPI refunds take?")`

| Rank | Policy chunk | Cosine score | Text preview |
| --- | --- | --- | --- |
| 1 | P02 | 0.7656 | ## P02 - Refund Timelines Approved refunds go back to the original payment metho... |
| 2 | P01 | 0.4370 | ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more aft... |
| 3 | P12 | 0.4345 | ## P12 - Escalation A ticket that stays unresolved for 48 hours is escalated to ... |

The tool returns `{"query": ..., "results": [...]}` with the three results in
descending score order; the top result is P02 (Refund Timelines).
