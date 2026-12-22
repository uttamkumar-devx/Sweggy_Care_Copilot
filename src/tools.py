"""Part E Step 1: the four care-agent tools.

Part E split:
    Step 1 (this file): get_order_details, check_delay_compensation,
        predict_refund_risk and search_policy.
    Step 2 (src/memory.py + src/agent.py): memory and the agent loop.
    Step 3: scripted session, scenario evaluation, single versus several
        agents, and the complete docs/agent_report.md.

Run from the repository root:
    python -m src.tools

Reads:
    data/processed/orders_clean.csv
    models/model_v2.pkl (through src.predict.predict_one)
    data/processed/policy_chunks_store.jsonl (through src.rag.retrieve)

Writes:
    docs/agent_report.md (appends Step 1; keeps other sections)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_PATH = Path("data/processed/orders_clean.csv")
REPORT_PATH = Path("docs/agent_report.md")
STEP1_MARKER = "## Part E Step 1 - Tools (src/tools.py)"

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
POLICY_DELAY_ID = "P01"
POLICY_DELAY_30_MIN = 50
POLICY_DELAY_60_MIN = 100
DELAY_30_LIMIT = 30
DELAY_60_LIMIT = 60
TOP_K_POLICY = 3

_orders_cache: pd.DataFrame | None = None


def _load_orders() -> pd.DataFrame:
    """Load the cleaned orders table once with order_id as text."""
    global _orders_cache
    if _orders_cache is None:
        if not ORDERS_PATH.exists():
            raise FileNotFoundError(f"Cleaned orders file not found: {ORDERS_PATH}")
        _orders_cache = pd.read_csv(ORDERS_PATH, dtype={"order_id": str})
    return _orders_cache


def _validate_order_id(order_id) -> str | None:
    """Return an error text when the order ID is not ORD plus six digits."""
    if not isinstance(order_id, str):
        return "Malformed order ID: expected a string matching ORD followed by exactly 6 digits."
    if not ORDER_ID_RE.fullmatch(order_id.strip()):
        return (
            f"Malformed order ID {order_id!r}: expected ORD followed by "
            "exactly 6 digits (for example ORD000266)."
        )
    return None


def _find_order_row(order_id: str) -> pd.Series | None:
    orders = _load_orders()
    matches = orders.loc[orders["order_id"] == order_id]
    if matches.empty:
        return None
    return matches.iloc[0]


def get_order_details(order_id: str) -> dict:
    """Look up one order in data/processed/orders_clean.csv.

    Args:
        order_id: Order identifier in the form ORD followed by exactly six
            digits (for example "ORD000266").

    Returns:
        A dictionary with keys order_id, city, payment_mode,
        promised_eta_min, actual_delivery_min, delay_min, order_value_inr
        and membership_level when the order exists. Returns {"error": ...}
        when the ID is malformed or not found; it never raises for bad input.
    """
    error = _validate_order_id(order_id)
    if error:
        return {"error": error}
    order_id = order_id.strip()
    row = _find_order_row(order_id)
    if row is None:
        return {"error": f"Order ID not found: {order_id}."}
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": int(actual - promised),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to one order exactly.

    P01 rule: delay of 30 minutes or more gives INR 50; delay of 60 minutes
    or more gives INR 100; otherwise INR 0.

    Args:
        order_id: Order identifier in the form ORD plus six digits.

    Returns:
        A dictionary with keys delay_min, compensation_inr and policy_id
        ("P01"). Returns {"error": ...} when the order ID is malformed or not
        found (the error comes from get_order_details).
    """
    details = get_order_details(order_id)
    if "error" in details:
        return {"error": details["error"]}
    delay = int(details["delay_min"])
    if delay >= DELAY_60_LIMIT:
        amount = POLICY_DELAY_60_MIN
    elif delay >= DELAY_30_LIMIT:
        amount = POLICY_DELAY_30_MIN
    else:
        amount = 0
    return {
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": POLICY_DELAY_ID,
    }


def predict_refund_risk(order_id: str) -> dict:
    """Score one order's refund risk with the Part B champion model v2.

    The order is looked up in data/processed/orders_clean.csv, its Part A
    features and customer segment are built by src.predict.predict_one, and
    models/model_v2.pkl gives the refund probability.

    Args:
        order_id: Order identifier in the form ORD plus six digits.

    Returns:
        A dictionary with keys order_id, risk_probability,
        risk_threshold and risk_flag (True when the probability is at or
        above RISK_THRESHOLD). Returns {"error": ...} for a malformed or
        missing order ID.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return {"error": details["error"]}
    order_id = order_id.strip()
    row = _find_order_row(order_id)
    if row is None:
        return {"error": f"Order ID not found: {order_id}."}
    order_dict = row.drop(labels=["refund_requested"], errors="ignore").to_dict()
    probability = float(predict_one(order_dict))
    threshold = float(RISK_THRESHOLD)
    return {
        "order_id": order_id,
        "risk_probability": probability,
        "risk_threshold": threshold,
        "risk_flag": bool(probability >= threshold),
    }


def search_policy(query: str) -> dict:
    """Search the care policy handbook with the Part D retrieval.

    Args:
        query: Free-text policy question (for example "How long do UPI
            refunds take?").

    Returns:
        A dictionary with keys query and results. results is the list of the
        top 3 policy chunks from src.rag.retrieve, each with keys chunk_id
        (the policy ID), text and score, in descending score order. Returns
        {"error": ...} when the query is not a non-empty string.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "Query must be a non-empty string."}
    query = query.strip()
    results = retrieve(query, k=TOP_K_POLICY)
    if not results:
        return {"error": "No policy chunks found in the retrieval store."}
    return {"query": query, "results": results}


# ------------------------------------------------------------------ reporting
def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def write_step1_report(step1_md: str, path: Path = REPORT_PATH) -> None:
    """Keep other sections and replace any old Step 1 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# Agent report (Part E)\n\n"
    marker_at = text.find(STEP1_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step1_md, encoding="utf-8")


def main() -> None:
    # ------------------------------------------------------------- tool checks
    tools = {
        "get_order_details": get_order_details,
        "check_delay_compensation": check_delay_compensation,
        "predict_refund_risk": predict_refund_risk,
        "search_policy": search_policy,
    }
    for name, func in tools.items():
        assert func.__doc__ and len(func.__doc__.strip()) > 20, f"{name} needs a docstring"

    # get_order_details: found order keys and values.
    detail = get_order_details("ORD000266")
    detail_keys = [
        "order_id",
        "city",
        "payment_mode",
        "promised_eta_min",
        "actual_delivery_min",
        "delay_min",
        "order_value_inr",
        "membership_level",
    ]
    assert list(detail) == detail_keys, f"Unexpected keys: {list(detail)}"
    assert detail["delay_min"] == 134 - 30 == 104
    assert detail["city"] == "Bengaluru" and detail["payment_mode"] == "UPI"

    malformed_5 = get_order_details("ORD00026")
    malformed_text = get_order_details("not-an-id")
    malformed_lower = get_order_details("ord000266")
    missing = get_order_details("ORD999999")
    for bad in (malformed_5, malformed_text, malformed_lower, missing):
        assert set(bad) == {"error"} and bad["error"], f"Expected error dict, got {bad}"
    assert "Malformed" in malformed_5["error"]
    assert "not found" in missing["error"].lower()

    # check_delay_compensation: P01 boundaries 30 and 29, 60 and 58, and errors.
    delay_cases = [
        ("ORD000266", 104, 100, "scenario 1: 60+ minutes"),
        ("ORD000047", 58, 50, "scenario 2: 30 to 59 minutes"),
        ("ORD000009", 30, 50, "scenario 3: exact 30-minute boundary"),
        ("ORD000001", 29, 0, "scenario 4: exact 29 minutes, below limit"),
        ("ORD000002", 8, 0, "scenario 5: well below limit"),
    ]
    delay_check_rows = []
    for order_id, expected_delay, expected_inr, note in delay_cases:
        result = check_delay_compensation(order_id)
        expected = {
            "delay_min": expected_delay,
            "compensation_inr": expected_inr,
            "policy_id": "P01",
        }
        assert result == expected, f"{order_id}: {result} != {expected}"
        delay_check_rows.append(
            [order_id, expected_delay, f"INR {expected_inr}", result["policy_id"], "match", note]
        )
    delay_error = check_delay_compensation("ORD999999")
    assert set(delay_error) == {"error"}
    delay_malformed = check_delay_compensation("ORD00026")
    assert set(delay_malformed) == {"error"}

    # predict_refund_risk: keys, threshold flag, and bad IDs.
    risk_high = predict_refund_risk("ORD000266")
    assert list(risk_high) == [
        "order_id",
        "risk_probability",
        "risk_threshold",
        "risk_flag",
    ]
    assert 0.0 <= risk_high["risk_probability"] <= 1.0
    assert risk_high["risk_threshold"] == float(RISK_THRESHOLD) == 0.2
    assert risk_high["risk_flag"] == (risk_high["risk_probability"] >= RISK_THRESHOLD)
    risk_low = predict_refund_risk("ORD000002")
    assert risk_low["risk_flag"] is False
    assert risk_high["risk_flag"] is True
    assert set(predict_refund_risk("ORD00026")) == {"error"}
    assert set(predict_refund_risk("ORD999999")) == {"error"}

    # search_policy: dictionary with top-3 chunk results, sorted descending.
    policy_search = search_policy("How long do UPI refunds take?")
    assert set(policy_search) == {"query", "results"}
    policy_results = policy_search["results"]
    assert len(policy_results) == 3
    policies_scores = [item["score"] for item in policy_results]
    assert policies_scores == sorted(policies_scores, reverse=True)
    assert policy_results[0]["chunk_id"] == "P02"
    assert all(set(item) == {"chunk_id", "text", "score"} for item in policy_results)
    assert set(search_policy("   ")) == {"error"}
    assert set(search_policy("")) == {"error"}

    # ------------------------------------------------------------- report text
    tool_rows = [
        [
            "`get_order_details(order_id)`",
            "Order ID (ORD + 6 digits)",
            "order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level",
            '{"error": ...} for malformed (not ORD + 6 digits) or not found',
        ],
        [
            "`check_delay_compensation(order_id)`",
            "Order ID",
            "delay_min, compensation_inr, policy_id (P01)",
            '{"error": ...} from get_order_details',
        ],
        [
            "`predict_refund_risk(order_id)`",
            "Order ID",
            "order_id, risk_probability, risk_threshold, risk_flag (bool)",
            '{"error": ...} from get_order_details',
        ],
        [
            "`search_policy(query)`",
            "Policy question text",
            "query, results (top 3, each chunk_id, text, score)",
            '{"error": ...} for an empty or non-string query',
        ],
    ]
    tool_table_md = md_table(
        ["Tool", "Input", "Return keys", "Error behaviour"], tool_rows
    )

    delay_table_md = md_table(
        ["Order", "delay_min", "Compensation", "Policy", "Expected", "Note"],
        delay_check_rows,
    )
    validation_rows = [
        ["`get_order_details(\"ORD00026\")`", "5 digits, malformed", malformed_5["error"]],
        ["`get_order_details(\"not-an-id\")`", "not an order ID", malformed_text["error"]],
        ["`get_order_details(\"ORD999999\")`", "well formed but missing", missing["error"]],
        ["`check_delay_compensation(\"ORD999999\")`", "missing order", delay_error["error"]],
        ["`predict_refund_risk(\"ORD00026\")`", "malformed order", predict_refund_risk("ORD00026")["error"]],
        ["`search_policy(\"   \")`", "blank query", search_policy("   ")["error"]],
    ]
    validation_table_md = md_table(
        ["Call", "Bad input", "Returned error (no exception raised)"], validation_rows
    )

    policy_rows = [
        [rank, item["chunk_id"], f"{item['score']:.4f}", " ".join(item["text"].split())[:80] + "..."]
        for rank, item in enumerate(policy_results, start=1)
    ]
    policy_table_md = md_table(
        ["Rank", "Policy chunk", "Cosine score", "Text preview"], policy_rows
    )
    risk_rows = [
        [
            "ORD000266",
            f"{risk_high['risk_probability']:.4f}",
            f"{risk_high['risk_threshold']:.2f}",
            str(risk_high["risk_flag"]),
        ],
        [
            "ORD000002",
            f"{risk_low['risk_probability']:.4f}",
            f"{risk_low['risk_threshold']:.2f}",
            str(risk_low["risk_flag"]),
        ],
    ]
    risk_table_md = md_table(
        ["Order", "Risk probability", "Threshold", "risk_flag"], risk_rows
    )

    step1_md = f"""{STEP1_MARKER}

All four tools are plain Python functions in `src/tools.py` with docstrings.
Each returns a dictionary. Bad order IDs return an `{{"error": ...}}`
dictionary and never raise an exception.

### Tool contracts

{tool_table_md}

All reads use files already built in earlier parts:

- `data/processed/orders_clean.csv` (Part A) for order details and risk features.
- `src.predict.predict_one` (Part A `build_features` + `make_model_matrix`,
  then `models/model_v2.pkl`) for refund risk. The flag uses the Part B
  threshold `RISK_THRESHOLD = {RISK_THRESHOLD}`.
- `src.rag.retrieve` (Part D section store) for the top 3 policy chunks.

### Example: `get_order_details("ORD000266")`

```json
{json.dumps(detail, indent=2)}
```

The delay is computed as `actual_delivery_min - promised_eta_min` = 134 - 30 =
104 minutes. Malformed IDs (must match `ORD` followed by **exactly six
digits**) and unknown IDs return an error key:

{validation_table_md}

### Example: `check_delay_compensation` applies P01 exactly

Policy P01: delay of 30 minutes or more gives INR 50; delay of 60 minutes or
more gives INR 100; otherwise INR 0. The five scenario orders include both
boundary cases (30 minutes gives INR 50; 29 minutes gives INR 0).

{delay_table_md}

Each result also includes `"policy_id": "P01"`. Malformed or missing IDs
return the error from `get_order_details`.

### Example: `predict_refund_risk` uses champion model v2

{risk_table_md}

`predict_refund_risk("ORD000266")` returns
`risk_probability = {risk_high['risk_probability']:.4f}`, above the threshold
{RISK_THRESHOLD}, so `risk_flag = True`. `ORD000002` has probability
{risk_low['risk_probability']:.4f}, below the threshold, so `risk_flag = False`.
The threshold is in the returned dictionary as `risk_threshold`.

### Example: `search_policy`

Call: `search_policy("How long do UPI refunds take?")`

{policy_table_md}

The tool returns `{{"query": ..., "results": [...]}}` with the three results in
descending score order; the top result is P02 (Refund Timelines).
"""
    write_step1_report(step1_md)

    print("get_order_details('ORD000266'):", detail)
    print("Malformed ORD00026:", malformed_5)
    print("Missing ORD999999:", missing)
    print("Delay compensation cases:")
    for row in delay_check_rows:
        print(f"  {row[0]}: delay={row[1]}, INR={row[2]}, policy={row[3]} ({row[5]})")
    print("Risk ORD000266:", risk_high)
    print("Risk ORD000002:", risk_low)
    print("search_policy top-3:", [(item["chunk_id"], round(item["score"], 4)) for item in policy_results])
    print("Saved:", REPORT_PATH)

    # Acceptance checks for Step 1.
    assert all(callable(func) and func.__doc__ for func in tools.values())
    assert set(detail) == set(detail_keys)
    assert set(delay_error) == {"error"} and set(delay_malformed) == {"error"}
    assert risk_high["risk_flag"] == (risk_high["risk_probability"] >= RISK_THRESHOLD)
    assert policy_results[0]["chunk_id"] == "P02"
    assert REPORT_PATH.exists()
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert STEP1_MARKER in report_text
    print("Step 1 acceptance checks passed.")


if __name__ == "__main__":
    main()
