"""Part E Step 2b: the care agent loop (src/agent.py).

Part E split:
    Step 1 (src/tools.py): get_order_details, check_delay_compensation,
        predict_refund_risk and search_policy.
    Step 2 (src/memory.py + this file): conversation memory, run_agent with
        the four stages Perceive -> Reason -> Act -> Observe, validation
        behaviour, the rule table and the Step 2 report section.
    Step 3: scripted 12-turn session transcript, scenario evaluation,
        single versus several agents, and the complete docs/agent_report.md.

Run from the repository root:
    python -m src.agent

Reads:
    src/tools.py, src/memory.py, src/llm.py, src/text.py
Writes:
    docs/agent_report.md (appends Step 2; keeps Step 1)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.llm import MIN_SCORE, build_prompt, cited_policy, mock_llm
from src.memory import DEFAULT_RECALL_K, MAX_CONTEXT_TOKENS, Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

REPORT_PATH = Path("docs/agent_report.md")
STEP2_MARKER = "## Part E Step 2 - Memory and agent loop (src/memory.py, src/agent.py)"
STEP3_MARKER = "## Part E Step 3 - Scripted session, scenarios and agent design"

ORDER_TOKEN_RE = re.compile(r"\bORD\d+\b")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

TOOL_FUNCS = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}
TRACE_KEYS = {"thought", "action", "action_input", "observation"}

# Rule-table keyword lists (documented in docs/agent_report.md).
COMPENSATION_KEYWORDS = (
    "late",
    "delay",
    "delayed",
    "compensation",
    "compensate",
    "wallet credit",
    "credit",
)
RECALL_PHRASES = (
    "what did i ask",
    "asked earlier",
    "ask earlier",
    "earlier ask",
    "previous question",
    "recall",
    "what did i say",
)
FACT_PHRASES = (
    "remind me",
    "my name",
    "which order",
    "who am i",
)
GREETING_WORDS = {"hi", "hello", "hey", "namaste"}
QUESTION_WORDS = {
    "what",
    "how",
    "can",
    "do",
    "does",
    "did",
    "is",
    "are",
    "will",
    "where",
    "when",
    "which",
    "why",
    "who",
    "could",
    "should",
    "may",
}

EMPTY_REFUSAL = "Please write a message so I can help with your order or a policy question."
GREETING_ANSWER = (
    "Hello. I can help with orders, compensation, refunds and policy questions. "
    "What would you like to know?"
)

SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    {
        "number": 1,
        "message": "ORD000266 was so late, what do I get?",
        "kind": "compensation",
        "expected_delay": 104,
        "expected_inr": 100,
        "expected_policy": "P01",
        "expected": "delay 104, INR 100, policy P01",
    },
    {
        "number": 2,
        "message": "Order ORD000047 arrived late",
        "kind": "compensation",
        "expected_delay": 58,
        "expected_inr": 50,
        "expected_policy": "P01",
        "expected": "delay 58, INR 50, policy P01",
    },
    {
        "number": 3,
        "message": "ORD000009 reached after a long wait",
        "kind": "compensation",
        "expected_delay": 30,
        "expected_inr": 50,
        "expected_policy": "P01",
        "expected": "delay 30, INR 50, policy P01",
    },
    {
        "number": 4,
        "message": "ORD000001 was a bit late",
        "kind": "compensation",
        "expected_delay": 29,
        "expected_inr": 0,
        "expected_policy": "P01",
        "expected": "delay 29, INR 0",
    },
    {
        "number": 5,
        "message": "ORD000002 was fine, just checking the status",
        "kind": "compensation",
        "expected_delay": 8,
        "expected_inr": 0,
        "expected_policy": "P01",
        "expected": "delay 8, INR 0",
    },
    {
        "number": 6,
        "message": "ORD999999 never reached me",
        "kind": "not_found",
        "expected": "order not found; only get_order_details called, then polite refusal",
    },
    {
        "number": 7,
        "message": "Where is ORD00026?",
        "kind": "malformed",
        "expected": "malformed ID rejected; no tool called",
    },
    {
        "number": 8,
        "message": "How long does a card refund take?",
        "kind": "policy",
        "expected_policy": "P02",
        "expected": "no order ID; search_policy used; P02 cited",
    },
]

SINGLE_VS_SEVERAL = """- We built one agent (`run_agent`) because a care message needs at most one order lookup, one policy search and one mock-LLM answer; one loop is easy to read, test and debug.
- One agent also keeps all session state in one `Memory` object (buffer, key facts, vector memory), so there is no network call between parts that can fail or add delay.
- I would split the agent when the work grows past one request, for example when the policy handbook becomes too large for one retriever and needs its own index, evaluation and refusal threshold.
- Other split conditions are write actions on orders (refunds, cancellations) that need separate permissions and audit logs, customer profiles that need long-term storage and privacy rules, or a human escalation queue with its own service-level targets.
- If I split it, I would use a Triage agent that perceives and validates the message (text, order ID, ticket class, polite refusal) and hands the message, order ID (or none), ticket class and confidence to the next agents.
- An Order agent would own the three order tools (`get_order_details`, `check_delay_compensation`, `predict_refund_risk`) and hand back the order details, delay, INR compensation, policy ID and risk probability.
- A Policy agent would own `search_policy` and the Part D retriever and hand back the top-3 policy chunks with scores, or a refusal when the top-1 score is below MIN_SCORE.
- A Memory agent would own key facts, the buffer view and vector recall and hand back the facts sentence, the recalled turn number with its similarity score, and the buffer view.
- The Observe step (or an Answer agent) would combine those chunks and call `mock_llm`; every hand-off would use the same trace keys (thought, action, action_input, observation) plus the shared context chunks."""


# ------------------------------------------------------------------- perceive
def perceive(message) -> dict:
    """Stage 1 Perceive: raw text, any order ID token and ticket category.

    The order ID token is found with ``\bORD\d+\b`` so a malformed token such
    as ORD00026 is still seen and can be rejected in Reason. The ticket
    category and confidence come from the Part C classifier
    ``src.text.classify_ticket``.
    """
    raw = "" if message is None else str(message)
    match = ORDER_TOKEN_RE.search(raw)
    order_token = match.group(0) if match else None
    order_id_valid = bool(order_token and ORDER_ID_RE.fullmatch(order_token))
    text = raw.strip()
    category = None
    confidence = 0.0
    if text:
        try:
            category, confidence = classify_ticket(text)
        except ValueError:
            category, confidence = "unknown", 0.0
    return {
        "text": raw,
        "message": text,
        "order_id": order_token,
        "order_id_valid": order_id_valid,
        "category": category,
        "category_confidence": round(float(confidence), 4),
    }


# --------------------------------------------------------------------- reason
def malformed_refusal(token: str) -> str:
    """Polite refusal text for a malformed order ID token."""
    return (
        f"The order ID {token} is not valid. A valid order ID is ORD followed by "
        "exactly 6 digits (for example ORD000266). Please check the ID and try again."
    )


def not_found_refusal(order_id: str) -> str:
    """Polite refusal text for a well-formed order ID that is not in the table."""
    return f"I could not find order {order_id}. Please check the order ID and try again."


def _is_greeting(message: str) -> bool:
    """True when the message is only a greeting (no question, no order ID)."""
    lower = message.lower().strip()
    words = lower.split()
    if not words:
        return False
    first = words[0].strip(",.!")
    if first not in GREETING_WORDS:
        return False
    if "?" in lower or "order" in lower or ORDER_TOKEN_RE.search(message):
        return False
    if any(word.strip(",.!?") in QUESTION_WORDS for word in words):
        return False
    return True


def _step(thought: str, action: str, action_input: dict, stop_on_error: bool = False) -> dict:
    return {
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "stop_on_error": stop_on_error,
    }


def _plan(rule: str, thought: str, steps: list[dict], refusal: str | None = None) -> dict:
    return {"rule": rule, "thought": thought, "steps": steps, "refusal": refusal}


def reason(perception: dict, session: Memory) -> dict:
    """Stage 2 Reason: validate the input and choose tools with the rule table.

    Rules in priority order (first match wins):

    - R0 empty or whitespace-only message: refuse, call no tool.
    - R1 an ORD token is present but is not ORD plus exactly 6 digits:
      refuse, call no tool.
    - R2 a well-formed order ID is in the message: call get_order_details;
      when the order exists also call check_delay_compensation and
      predict_refund_risk; when it is not found refuse with only the one
      get_order_details call.
    - R3 no order ID, the message asks about lateness or compensation, and
      key facts hold a last order ID: call get_order_details and
      check_delay_compensation on the remembered order.
    - R4 the message asks what was said earlier: memory.recall (no tool).
    - R5 the message asks for remembered facts: memory.key_facts (no tool).
    - R6 greeting only: no tool, short greeting reply.
    - R7 any other message (policy question or issue report): call
      search_policy; refuse when the top-1 score is below MIN_SCORE.
    """
    message = perception["message"]
    lower = message.lower()
    category = perception["category"]

    if not message:
        return _plan(
            "R0",
            "Message is empty or whitespace only; refuse and call no tool.",
            [],
            refusal=EMPTY_REFUSAL,
        )

    token = perception["order_id"]
    if token and not perception["order_id_valid"]:
        return _plan(
            "R1",
            f"Order ID token {token!r} is malformed (must be ORD plus exactly 6 digits); refuse and call no tool.",
            [],
            refusal=malformed_refusal(token),
        )

    if perception["order_id_valid"]:
        order_id = token
        steps = [
            _step(
                f"Valid order ID {order_id} found (ticket class {category}); look up the order details.",
                "get_order_details",
                {"order_id": order_id},
                stop_on_error=True,
            ),
            _step(
                "Order found; apply policy P01 for late-delivery compensation.",
                "check_delay_compensation",
                {"order_id": order_id},
            ),
            _step(
                "Valid order ID with an existing order; also score refund risk with model v2.",
                "predict_refund_risk",
                {"order_id": order_id},
            ),
        ]
        return _plan(
            "R2",
            f"Message has the valid order ID {order_id}; use the order tools.",
            steps,
        )

    remembered = session.last_order_id
    if any(word in lower for word in COMPENSATION_KEYWORDS) and remembered:
        steps = [
            _step(
                f"No order ID in the message, but it asks about lateness or compensation and memory has last order {remembered}; look it up.",
                "get_order_details",
                {"order_id": remembered},
                stop_on_error=True,
            ),
            _step(
                "Remembered order found; apply policy P01 for late-delivery compensation.",
                "check_delay_compensation",
                {"order_id": remembered},
            ),
        ]
        return _plan(
            "R3",
            f"No order ID; use the remembered order {remembered} from key facts.",
            steps,
        )

    if any(phrase in lower for phrase in RECALL_PHRASES):
        steps = [
            _step(
                "The customer asks about an earlier question; recall the most similar past user turns from vector memory.",
                "memory.recall",
                {"query": message, "k": DEFAULT_RECALL_K},
            )
        ]
        return _plan(
            "R4",
            "Message asks what was said earlier; use vector-memory recall.",
            steps,
        )

    if any(phrase in lower for phrase in FACT_PHRASES):
        steps = [
            _step(
                "The customer asks about remembered facts; read key facts (name, city, last order).",
                "memory.key_facts",
                {},
            )
        ]
        return _plan(
            "R5",
            "Message asks for remembered facts; use key facts.",
            steps,
        )

    if _is_greeting(message):
        return _plan("R6", "Greeting only; no tool needed.", [])

    steps = [
        _step(
            f"No order ID, no memory cue and ticket class {category}; treat as a policy question and search the handbook.",
            "search_policy",
            {"query": message},
        )
    ]
    return _plan(
        "R7",
        "Policy question or issue report; search the policy handbook.",
        steps,
    )


# ------------------------------------------------------------------------ act
def act(plan: dict, session: Memory) -> list[dict]:
    """Stage 3 Act: run the planned steps and record one trace entry per action.

    Each trace entry has exactly the keys thought, action, action_input and
    observation. Memory actions are recorded with action names
    ``memory.recall`` and ``memory.key_facts``; they are not tools.
    """
    trace: list[dict] = []
    for step in plan["steps"]:
        action = step["action"]
        if action == "memory.recall":
            observation = session.recall(**step["action_input"])
        elif action == "memory.key_facts":
            observation = session.facts()
        else:
            observation = TOOL_FUNCS[action](**step["action_input"])
        trace.append(
            {
                "thought": step["thought"],
                "action": action,
                "action_input": step["action_input"],
                "observation": observation,
            }
        )
        if (
            step.get("stop_on_error")
            and isinstance(observation, dict)
            and "error" in observation
        ):
            break
    if not trace:
        trace.append(
            {
                "thought": plan["thought"],
                "action": "none",
                "action_input": {},
                "observation": {"result": "no tool called"},
            }
        )
    return trace


# -------------------------------------------------------------------- observe
def order_compensation_text(detail: dict, compensation: dict) -> str:
    """One-sentence Context chunk from the order details and P01 result."""
    return (
        f"Order {detail['order_id']} had a delay of {compensation['delay_min']} minutes "
        f"(promised {detail['promised_eta_min']} minutes, "
        f"actual {detail['actual_delivery_min']} minutes). "
        f"Policy {compensation['policy_id']} gives INR {compensation['compensation_inr']} compensation."
    )


def observe(
    perception: dict,
    plan: dict,
    trace: list[dict],
    session: Memory,
    recalled: list[dict],
) -> dict:
    """Stage 4 Observe: put tool/memory results in Context and call mock_llm.

    The prompt always carries the key facts, the recalled turns and the
    buffer view (through ``session.history_text``), plus the first Context
    chunk that mock_llm turns into the answer.
    """
    message = perception["message"]
    history_text = session.history_text(query=message, recalled=recalled)
    rule = plan["rule"]
    chunks: list = []
    refused = False

    if rule in ("R0", "R1"):
        chunks = [{"source": "CARE", "text": plan["refusal"]}]
        refused = True
    elif rule in ("R2", "R3"):
        lookup = trace[0]["observation"]
        if isinstance(lookup, dict) and "error" in lookup:
            order_id = plan["steps"][0]["action_input"]["order_id"]
            chunks = [{"source": "CARE", "text": not_found_refusal(order_id)}]
            refused = True
        else:
            compensation = trace[1]["observation"]
            chunks.append(
                {"source": "P01", "text": order_compensation_text(lookup, compensation)}
            )
            if rule == "R2" and len(trace) >= 3:
                risk = trace[2]["observation"]
                if isinstance(risk, dict) and "error" not in risk:
                    chunks.append(
                        {
                            "source": "RISK",
                            "text": (
                                f"Refund risk for {lookup['order_id']}: probability "
                                f"{risk['risk_probability']:.4f}, threshold "
                                f"{risk['risk_threshold']:.2f}, risk_flag {risk['risk_flag']}."
                            ),
                        }
                    )
    elif rule == "R4":
        recalled_items = trace[0]["observation"]
        if recalled_items:
            top = recalled_items[0]
            chunks = [
                {
                    "source": "MEMORY",
                    "text": (
                        f"Earlier at turn {top['turn']} you asked: {top['text']} "
                        f"(recalled turn {top['turn']}, similarity {top['score']:.4f})."
                    ),
                }
            ]
        else:
            chunks = [
                {"source": "CARE", "text": "I do not have an earlier question in memory yet."}
            ]
            refused = True
    elif rule == "R5":
        chunks = [{"source": "MEMORY", "text": session.facts_text()}]
    elif rule == "R6":
        chunks = [{"source": "CARE", "text": GREETING_ANSWER}]
    else:  # R7
        search = trace[0]["observation"]
        results = search.get("results", []) if isinstance(search, dict) else []
        top_score = results[0]["score"] if results else -1.0
        if results and top_score >= MIN_SCORE:
            chunks = results
        else:
            refused = True

    prompt = build_prompt(message, chunks, history_text)
    answer = mock_llm(prompt)
    return {
        "answer": answer,
        "prompt": prompt,
        "chunks": chunks,
        "refused": refused,
    }


# ------------------------------------------------------------------ run_agent
def run_agent(message: str, session: Memory | None = None) -> dict:
    """Run one agent turn through Perceive, Reason, Act and Observe.

    Args:
        message: The customer's raw message text.
        session: A Memory instance for this conversation. When None, a fresh
            Memory is created and used for this one message.

    Returns:
        A dictionary with keys answer (str), trace (list of dictionaries,
        each with thought, action, action_input and observation), perceive,
        plan, tools_called (list of tool names in call order), refused (bool)
        and memory (buffer tokens, dropped older turns, recalled turns and
        key facts used for this turn). After the answer is built, the user
        message and the answer are appended to the session memory.
    """
    if session is None:
        session = Memory()
    perception = perceive(message)
    view_before = session.history_view()
    recalled = (
        session.recall(perception["message"], k=DEFAULT_RECALL_K)
        if perception["message"]
        else []
    )
    plan = reason(perception, session)
    trace = act(plan, session)
    observed = observe(perception, plan, trace, session, recalled)
    tools_called = [entry["action"] for entry in trace if entry["action"] in TOOL_FUNCS]
    memory_used = {
        "buffer_tokens": view_before["tokens"],
        "dropped_turns": view_before["dropped_turns"],
        "buffer_view_turns": len(view_before["turns"]),
        "recalled": recalled,
        "key_facts": session.facts(),
    }
    session.add_turn(perception["message"], observed["answer"])
    return {
        "answer": observed["answer"],
        "trace": trace,
        "perceive": perception,
        "plan": {"rule": plan["rule"], "thought": plan["thought"]},
        "tools_called": tools_called,
        "refused": observed["refused"],
        "memory": memory_used,
    }


# --------------------------------------------------------------- report writer
def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def write_step2_report(step2_md: str, path: Path = REPORT_PATH) -> None:
    """Keep other sections and replace any old Step 2 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# Agent report (Part E)\n\n"
    marker_at = text.find(STEP2_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step2_md, encoding="utf-8")


def write_step3_report(step3_md: str, path: Path = REPORT_PATH) -> None:
    """Keep Steps 1-2 and replace any old Step 3 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# Agent report (Part E)\n\n"
    marker_at = text.find(STEP3_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step3_md, encoding="utf-8")


def main() -> None:
    # ------------------------------------------------------ memory unit checks
    mem = Memory()
    assert mem.get_fact("name") is None
    assert mem.get_fact("city", "unknown") == "unknown"
    assert mem.last_order_id is None
    mem.add_turn("Hi, I am Aarav from Pune.", "Hello Aarav.")
    assert mem.buffer[0] == {"role": "user", "text": "Hi, I am Aarav from Pune."}
    assert mem.buffer[1] == {"role": "AI", "text": "Hello Aarav."}
    assert mem.key_facts == {"name": "Aarav", "city": "Pune"}
    assert MAX_CONTEXT_TOKENS == 150

    # -------------------------------------------------- scripted 12-turn session
    session = Memory()
    session_rows: list[dict] = []
    for number, message in enumerate(SCRIPTED_TURNS, start=1):
        result = run_agent(message, session)
        assert all(set(entry) == TRACE_KEYS for entry in result["trace"])
        assert result["memory"]["buffer_tokens"] <= MAX_CONTEXT_TOKENS
        assert all("error" not in entry["observation"] for entry in result["trace"] if isinstance(entry["observation"], dict))
        session_rows.append({"turn": number, "message": message, "result": result})

    row_by_turn = {row["turn"]: row for row in session_rows}
    # Turn 3: answered from the remembered order without an order ID.
    turn3 = row_by_turn[3]["result"]
    assert turn3["plan"]["rule"] == "R3"
    assert turn3["tools_called"] == ["get_order_details", "check_delay_compensation"]
    assert "ORD000266" in turn3["answer"]
    assert "104" in turn3["answer"] and "INR 100" in turn3["answer"]
    assert turn3["answer"].endswith("[P01]")
    # Turn 4: refund timeline cites P02.
    turn4 = row_by_turn[4]["result"]
    assert turn4["tools_called"] == ["search_policy"] and turn4["answer"].endswith("[P02]")
    # Turn 11: answered from key facts after older turns were dropped.
    turn11 = row_by_turn[11]["result"]
    assert turn11["plan"]["rule"] == "R5"
    assert turn11["tools_called"] == []
    assert turn11["trace"][0]["action"] == "memory.key_facts"
    assert "Aarav" in turn11["answer"] and "ORD000266" in turn11["answer"]
    assert turn11["answer"].endswith("[MEMORY]")
    assert turn11["memory"]["dropped_turns"] > 0
    # Turn 12: answered from vector recall of turn 6.
    turn12 = row_by_turn[12]["result"]
    assert turn12["plan"]["rule"] == "R4"
    assert turn12["tools_called"] == []
    assert turn12["trace"][0]["action"] == "memory.recall"
    assert "turn 6" in turn12["answer"].lower()
    assert "registered mobile number" in turn12["answer"]
    assert "similarity" in turn12["answer"]
    assert turn12["memory"]["recalled"][0]["turn"] == 6
    assert turn12["answer"].endswith("[MEMORY]")
    # Other turns use the policy search path.
    for number in (5, 6, 7, 8, 9, 10):
        row = row_by_turn[number]["result"]
        assert row["tools_called"] == ["search_policy"], f"Turn {number}: {row['tools_called']}"
    assert row_by_turn[1]["result"]["plan"]["rule"] == "R6"
    assert row_by_turn[2]["result"]["plan"]["rule"] == "R2"

    # Session end state: every turn kept in buffer and vector memory.
    assert len(session.buffer) == 24
    assert len(session.vector_memory) == 12
    assert session.key_facts == {
        "name": "Aarav",
        "city": "Pune",
        "last_order_id": "ORD000266",
    }

    # Buffer guard table (before each turn is added) and recall table.
    buffer_rows = []
    for row in session_rows:
        memory = row["result"]["memory"]
        buffer_rows.append(
            [
                row["turn"],
                memory["buffer_tokens"],
                memory["buffer_view_turns"],
                memory["dropped_turns"],
                "yes" if memory["dropped_turns"] > 0 else "no",
            ]
        )
    assert any(row[4] == "yes" for row in buffer_rows if row[0] == 11)
    assert all(row[1] <= MAX_CONTEXT_TOKENS for row in buffer_rows)

    recall_rows = [
        [
            item["turn"],
            item["text"],
            f"{item['score']:.4f}",
        ]
        for item in turn12["memory"]["recalled"]
    ]

    # ------------------------------------------------------ validation cases
    validation_inputs = [
        ("Where is ORD00026?", "malformed order ID"),
        ("   ", "empty / whitespace-only message"),
        ("ORD999999 never reached me", "well-formed ID, not in orders table"),
    ]
    validation_cases = []
    for text, label in validation_inputs:
        fresh = Memory()
        result = run_agent(text, fresh)
        validation_cases.append({"label": label, "text": text, "result": result})
    malformed_case, empty_case, missing_case = validation_cases
    assert malformed_case["result"]["plan"]["rule"] == "R1"
    assert malformed_case["result"]["tools_called"] == []
    assert all(entry["action"] == "none" for entry in malformed_case["result"]["trace"])
    assert malformed_case["result"]["refused"] is True
    assert "ORD00026" in malformed_case["result"]["answer"]
    assert empty_case["result"]["plan"]["rule"] == "R0"
    assert empty_case["result"]["tools_called"] == []
    assert empty_case["result"]["refused"] is True
    assert "Please write a message" in empty_case["result"]["answer"]
    assert missing_case["result"]["plan"]["rule"] == "R2"
    assert missing_case["result"]["tools_called"] == ["get_order_details"]
    assert len(missing_case["result"]["trace"]) == 1
    assert missing_case["result"]["refused"] is True
    assert "could not find order ORD999999" in missing_case["result"]["answer"]

    validation_rows = []
    for case in validation_cases:
        result = case["result"]
        tools_text = ", ".join(result["tools_called"]) if result["tools_called"] else "none"
        validation_rows.append(
            [
                case["label"],
                f"`{case['text']!r}`",
                tools_text,
                len(result["trace"]),
                result["answer"],
            ]
        )
    validation_table_md = md_table(
        ["Case", "Input", "Tools called", "Trace entries", "Answer (polite refusal)"],
        validation_rows,
    )

    # Quick single-message tool checks (the full scenario table is Step 3).
    order_case = run_agent("ORD000266 was so late, what do I get?", Memory())
    assert order_case["plan"]["rule"] == "R2"
    assert order_case["tools_called"] == [
        "get_order_details",
        "check_delay_compensation",
        "predict_refund_risk",
    ]
    assert "104" in order_case["answer"] and "INR 100" in order_case["answer"]
    policy_case = run_agent("How long does a card refund take?", Memory())
    assert policy_case["tools_called"] == ["search_policy"]
    assert policy_case["answer"].endswith("[P02]")
    out_of_scope = run_agent("What is the capital of Australia?", Memory())
    assert out_of_scope["tools_called"] == ["search_policy"]
    assert out_of_scope["refused"] is True
    assert out_of_scope["answer"] == "No policy found for this question."

    # -------------------------------------------------------------- report
    rule_rows = [
        [
            "R0",
            1,
            "Message is empty or whitespace only",
            "No tool. Polite refusal: 'Please write a message so I can help with your order or a policy question.'",
        ],
        [
            "R1",
            2,
            "An `ORD` token is found by `\\bORD\\d+\\b`, but it is not `ORD` plus exactly 6 digits",
            "No tool. Polite refusal that names the bad ID and shows the ORD + 6 digits format.",
        ],
        [
            "R2",
            3,
            "A well-formed order ID is in the message (whatever the ticket class)",
            "`get_order_details`; if found also `check_delay_compensation` and `predict_refund_risk`; if not found, polite refusal after the single `get_order_details` call.",
        ],
        [
            "R3",
            4,
            "No order ID, message has a lateness/compensation word, and key facts hold a last order ID",
            "`get_order_details` and `check_delay_compensation` on the remembered order.",
        ],
        [
            "R4",
            5,
            "Message asks what was said earlier (`RECALL_PHRASES`)",
            "`memory.recall(query, k=2)` (not a tool); the recalled turn is the first Context chunk tagged `[MEMORY]`.",
        ],
        [
            "R5",
            6,
            "Message asks for remembered facts (`FACT_PHRASES`)",
            "`memory.key_facts` (not a tool); the key-facts sentence is the first Context chunk tagged `[MEMORY]`.",
        ],
        [
            "R6",
            7,
            "Greeting only: first word hi/hello/hey/namaste, no question word, no order ID",
            "No tool. Short greeting reply tagged `[CARE]`.",
        ],
        [
            "R7",
            8,
            "Any other message: no order ID, no memory cue, not a greeting",
            "`search_policy(message)`; the top 3 policy chunks are the Context. Refuse with 'No policy found for this question.' when the top-1 score is below MIN_SCORE = 0.20.",
        ],
    ]
    rule_table_md = md_table(
        ["Rule", "Priority", "Condition (code)", "Action and answer"], rule_rows
    )

    memory_rows = [
        [
            "Conversation buffer",
            "`self.buffer` list",
            "One dictionary `{\"role\": \"user\" or \"AI\", \"text\": ...}` per turn. It holds every turn of the session.",
        ],
        [
            "Key facts",
            "`self.key_facts` dict",
            "Updated each user turn: name from 'I am <Name>' or 'My name is <Name>', city from 'from <City>', and the last order ID mentioned. Every read goes through `get_fact` / `.get()` with a default.",
        ],
        [
            "Vector memory",
            "`self.vector_memory` list",
            "Each user turn is embedded with `all-MiniLM-L6-v2` (`src.text.embed_texts`) and stored with its user turn number (1 to 12 for the scripted session).",
        ],
        [
            "Recall",
            "`recall(query, k=2)`",
            "Embeds the query, computes cosine similarity (`src.rag.cosine_sim`) against each stored user turn, and returns the k best turns with keys turn, text, score.",
        ],
        [
            "Context-window guard",
            "`MAX_CONTEXT_TOKENS = 150`, `history_for_prompt()`",
            "Tokens are approximated as whitespace-separated words (`count_tokens`). The buffer view keeps the most recent turns that fit; older turns are dropped from the view only and stay in the vector memory and key facts.",
        ],
        [
            "Prompt use",
            "`history_text()`",
            "Formats key facts, recalled turns and the buffer view as the history string passed to `build_prompt`, so every prompt carries all three.",
        ],
    ]
    memory_table_md = md_table(
        ["Component", "Code", "What it stores and how it is used"], memory_rows
    )

    key_fact_rows = [
        ["1", "Hi, I am Aarav from Pune.", "`name` = Aarav, `city` = Pune (no order yet)"],
        ["2", "My order ORD000266 was very late.", "`last_order_id` = ORD000266"],
        [
            "3",
            "Will I get any compensation for it?",
            "Key facts supply ORD000266 (R3); reads use `.get()` with defaults",
        ],
    ]
    key_fact_table_md = md_table(
        ["Turn", "User message", "Key facts after the turn"], key_fact_rows
    )

    buffer_table_md = md_table(
        [
            "Turn",
            "Buffer tokens in prompt view",
            "Turns shown",
            "Older turns dropped",
            "Dropped?",
        ],
        buffer_rows,
    )
    recall_table_md = md_table(
        ["Recalled turn", "Past user message", "Cosine similarity"], recall_rows
    )

    trace3_json = json.dumps(turn3["trace"], indent=2)
    trace_missing_json = json.dumps(missing_case["result"]["trace"], indent=2)

    keywords_text = (
        f"- Lateness/compensation words (`COMPENSATION_KEYWORDS`): "
        f"{', '.join(repr(w) for w in COMPENSATION_KEYWORDS)}.\n"
        f"- Recall phrases (`RECALL_PHRASES`): "
        f"{', '.join(repr(w) for w in RECALL_PHRASES)}.\n"
        f"- Fact phrases (`FACT_PHRASES`): "
        f"{', '.join(repr(w) for w in FACT_PHRASES)}.\n"
        f"- Greeting words (`GREETING_WORDS`): "
        f"{', '.join(sorted(GREETING_WORDS))}; a greeting must not contain a "
        "question word, the word 'order' or an order ID."
    )

    recall_top = turn12["memory"]["recalled"][0]
    step2_md = f"""{STEP2_MARKER}

All Step 2 code is in `src/memory.py` (memory) and `src/agent.py` (agent
loop, validation, rule table). Memory has three parts and one guard.

### Memory (`src/memory.py`)

{memory_table_md}

Key facts in the scripted session:

{key_fact_table_md}

The scripted session ends with `key_facts = {json.dumps(session.key_facts)}`.
Every read in the code uses `get_fact(key, default)` (which calls
`self.key_facts.get(key, default)`), so a missing fact never raises an error.

**Vector memory recall (turn 12).** The query is
'{SCRIPTED_TURNS[11]}'. The two most similar past user turns are:

{recall_table_md}

The top match is user turn {recall_top['turn']} with similarity
{recall_top['score']:.4f}; turn 12's answer uses it as the first Context
chunk tagged `[MEMORY]`.

**Context-window guard.** `MAX_CONTEXT_TOKENS = 150`, counting tokens as
whitespace-separated words. The table shows the buffer view used in each
turn's prompt (before the current turn and answer are added). The view never
exceeds 150 words and older turns are dropped from the view by turn 11 and
12, while all 12 user turns remain in the vector memory and the key facts are
unchanged.

{buffer_table_md}

### Agent loop (`src/agent.py`)

`run_agent(message, session)` runs the four stages in order and returns the
answer plus the trace. `session` is a `Memory` instance; a fresh `Memory` is
created when it is `None`.

1. **Perceive** (`perceive`): builds the input dictionary with the raw text,
   the order ID token found by the regular expression `\\bORD\\d+\\b`
   (`order_id`, `order_id_valid`), and the ticket class and confidence from
   `src.text.classify_ticket` (`category`, `category_confidence`).
2. **Reason** (`reason`): validates the input and chooses actions by the rule
   table below. The short `Thought` text for each action is stored in the
   trace.
3. **Act** (`act`): calls the chosen tools in order and records one trace
   entry per action.
4. **Observe** (`observe`): puts the tool results (or memory chunks) into the
   Context section of `build_prompt`, includes the key facts, recalled turns
   and buffer view as the history, and calls `mock_llm` for the answer. The
   answer uses only the first Context chunk. After the answer is built, the
   user message and answer are appended to the session memory.

Every trace entry has exactly the keys `thought`, `action`, `action_input`
and `observation` (the Thought, Action, Observation pattern).

### Rule table (matches the code in `reason`)

Rules are checked in priority order; the first match wins.

{rule_table_md}

{keywords_text}

**About the ticket class.** Part C's classifier has six service queues
(app_or_account, food_quality, late_delivery, payment_failure, refund_status,
wrong_or_missing_item) and no policy-question class. The class label is
recorded in Perceive and in the trace Thought, but it does not choose tools.
A valid order ID in the message (R2) or a remembered order (R3) always calls
`get_order_details` and `check_delay_compensation` whatever the class label.
A message that reaches R7 calls `search_policy` whatever its class label.

### Example trace: turn 3 (remembered order, no order ID in the message)

Input: `{SCRIPTED_TURNS[2]}`

Rule R3 runs because the message asks about compensation and key facts hold
`last_order_id = ORD000266`.

```json
{trace3_json}
```

The first Context chunk is tagged `[P01]`:
`{turn3['answer']}`

### Validation behaviour

{validation_table_md}

For `ORD999999` the trace has exactly one entry:

```json
{trace_missing_json}
```

All three cases are refused politely. The malformed ID and the empty message
call no tool at all. The unknown well-formed ID calls `get_order_details`
once, which returns the not-found error, and then no other tool is called
before the refusal.

### How to run

```bash
python -m src.memory
python -m src.agent
```

The next section (Step 3) has the full 12-turn transcript, the eight-scenario
table and the single-versus-several-agents discussion.
"""
    write_step2_report(step2_md)

    print("Validation cases:")
    for row in validation_rows:
        print(f"  {row[0]}: tools={row[2]}, actions={row[3]}, answer={row[4]}")
    print("Turn 3 answer:", turn3["answer"])
    print("Turn 11 answer:", turn11["answer"])
    print("Turn 12 answer:", turn12["answer"])
    print(f"Turn 11 buffer view drops {turn11['memory']['dropped_turns']} older turns")
    print(f"Recall top turn for turn 12: {recall_top['turn']} ({recall_top['score']:.4f})")

    # Acceptance checks for Step 2.
    assert all(entry["action"] in set(TOOL_FUNCS) | {"memory.recall", "memory.key_facts", "none"} for row in session_rows for entry in row["result"]["trace"])
    assert order_case["tools_called"] == ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    assert policy_case["answer"].endswith("[P02]")
    assert out_of_scope["answer"] == "No policy found for this question."
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert "## Part E Step 1 - Tools (src/tools.py)" in report_text
    assert STEP2_MARKER in report_text
    assert "Rule table" in report_text
    assert "Validation behaviour" in report_text
    print("Step 2 acceptance checks passed.")

    # ------------------------------------------------- Step 3: transcript table
    transcript_rows = []
    for row in session_rows:
        result = row["result"]
        memory = result["memory"]
        tools_text = ", ".join(result["tools_called"]) if result["tools_called"] else "none"
        dropped = memory["dropped_turns"]
        dropped_text = f"yes ({dropped} turns)" if dropped else "no (0)"
        recalled_text = "; ".join(
            f"turn {item['turn']} ({item['score']:.4f})" for item in memory["recalled"]
        ) or "none"
        transcript_rows.append(
            [
                row["turn"],
                row["message"],
                result["answer"],
                tools_text,
                memory["buffer_tokens"],
                dropped_text,
                recalled_text,
            ]
        )
    transcript_table_md = md_table(
        [
            "Turn",
            "User text",
            "Answer",
            "Tools called",
            "Buffer tokens",
            "Older turns dropped from view",
            "Recalled turns (top 2)",
        ],
        transcript_rows,
    )
    max_buffer_row = max(buffer_rows, key=lambda item: item[1])
    assert len(transcript_rows) == 12
    supplier_rows = [
        [
            "3",
            "Order ORD000266 used for the compensation tools",
            "Key facts: `last_order_id` = ORD000266 (learned in turn 2; read with `.get()` in rule R3)",
        ],
        [
            "11",
            "Customer name Aarav and last order ORD000266",
            "Key facts: `name`, `city`, `last_order_id` (kept after 14 buffer entries were dropped from the view)",
        ],
        [
            "12",
            "Earlier question from turn 6 and similarity 0.5552",
            "Vector memory: `recall(..., k=2)` matched the stored embedding of turn 6 in `vector_memory`",
        ],
        [
            "4-10",
            "Policy answers with a [Pxx] tag",
            "Not memory: `search_policy` top-3 chunks from Part D retrieval",
        ],
    ]
    supplier_table_md = md_table(
        ["Turn", "What the answer needed", "Memory component that supplied it"],
        supplier_rows,
    )

    # ------------------------------------------------ Step 3: scenario table
    scenario_results = []
    for scenario in SCENARIOS:
        result = run_agent(scenario["message"], Memory())
        kind = scenario["kind"]
        delay = inr = policy = None
        cited = None
        match = False
        if kind == "compensation":
            comp = next(
                entry["observation"]
                for entry in result["trace"]
                if entry["action"] == "check_delay_compensation"
            )
            delay = comp["delay_min"]
            inr = comp["compensation_inr"]
            policy = comp["policy_id"]
            match = (
                delay == scenario["expected_delay"]
                and inr == scenario["expected_inr"]
                and policy == scenario["expected_policy"]
            )
            result_text = f"delay {delay} min, INR {inr}, policy {policy}"
            assert match, f"Scenario {scenario['number']}: {result_text}"
            assert result["tools_called"] == [
                "get_order_details",
                "check_delay_compensation",
                "predict_refund_risk",
            ]
            assert f"delay of {delay} minutes" in result["answer"]
            assert f"INR {inr} compensation" in result["answer"]
            assert result["answer"].endswith("[P01]")
        elif kind == "not_found":
            error = result["trace"][0]["observation"].get("error", "")
            assert result["tools_called"] == ["get_order_details"]
            assert len(result["trace"]) == 1
            assert "not found" in error.lower()
            assert result["refused"] is True
            assert "I could not find order ORD999999" in result["answer"]
            result_text = f"not found: {error} Refused politely."
            match = True
        elif kind == "malformed":
            assert result["tools_called"] == []
            assert result["plan"]["rule"] == "R1"
            assert all(entry["action"] == "none" for entry in result["trace"])
            assert result["refused"] is True
            result_text = "malformed ID rejected; no tool called; refused politely"
            match = True
        elif kind == "policy":
            cited = cited_policy(result["answer"])
            results = result["trace"][0]["observation"].get("results", [])
            top_id = results[0]["chunk_id"] if results else None
            top_score = results[0]["score"] if results else 0.0
            assert result["tools_called"] == ["search_policy"]
            assert top_id == scenario["expected_policy"]
            assert cited == scenario["expected_policy"]
            result_text = f"search_policy top-1 {top_id} ({top_score:.4f}); cited [{cited}]"
            match = True
        else:
            raise AssertionError(f"Unknown scenario kind: {kind}")
        scenario_results.append(
            {
                "scenario": scenario,
                "result": result,
                "result_text": result_text,
                "match": match,
            }
        )

    scenario_table_rows = []
    for item in scenario_results:
        scenario = item["scenario"]
        result = item["result"]
        tools_text = ", ".join(result["tools_called"]) if result["tools_called"] else "none"
        scenario_table_rows.append(
            [
                scenario["number"],
                f"`{scenario['message']}`",
                result["plan"]["rule"],
                tools_text,
                item["result_text"],
                scenario["expected"],
                "yes" if item["match"] else "no",
            ]
        )
    scenario_table_md = md_table(
        [
            "#",
            "Message",
            "Rule",
            "Tools called",
            "Compensation / result",
            "Expected",
            "Match",
        ],
        scenario_table_rows,
    )
    assert all(item["match"] for item in scenario_results)
    assert len(scenario_results) == 8
    assert malformed_case["result"]["tools_called"] == []

    single_vs_several_lines = [line for line in SINGLE_VS_SEVERAL.splitlines() if line.strip()]
    assert 6 <= len(single_vs_several_lines) <= 10, len(single_vs_several_lines)

    step3_md = f"""{STEP3_MARKER}

All Step 3 checks run in `src/agent.py` (`python -m src.agent`). The scripted
session uses one `Memory` object; the eight scenarios each use a fresh
`Memory` object.

### Task 5 - Scripted 12-turn session

Rules R0-R7, the agent loop and memory are the same as Step 2. The table is
the full transcript: user text, answer, tools called, buffer size in words
(tokens approximated as whitespace-separated words, before the current turn
is added), whether older turns were dropped from the buffer view, and the
top-2 recalled turns by cosine similarity.

{transcript_table_md}

**Checks from the transcript.**

- All 12 turns are present. The buffer view never exceeds 150 words (max
  {max_buffer_row[1]} at turn {max_buffer_row[0]}).
- Older turns are dropped from the buffer view from turn 6 onward; by turn 11,
  {turn11['memory']['dropped_turns']} older buffer entries (user and AI
  messages) are dropped from the view. The vector memory still holds all 12
  user turns at the end of the session, and the key facts are unchanged.
- Turn 3 (no order ID): Rule R3 uses the remembered order. Answer:
  `{turn3['answer']}` (delay 104 minutes, INR 100, order ORD000266).
- Turn 11: Rule R5 answers from key facts after older turns were dropped.
  Answer: `{turn11['answer']}` (names Aarav and ORD000266).
- Turn 12: Rule R4 uses vector memory recall of turn 6. Answer:
  `{turn12['answer']}` (names turn 6 and the similarity score).
- Turn 4 cites [P02] for the UPI refund timeline.

**Memory component that supplied each key turn.**

{supplier_table_md}

### Task 6 - Eight single-message scenarios

Each scenario is one message in a fresh session. The table lists the rule,
tools called, compensation amount where relevant, expected value and match.

{scenario_table_md}

All eight scenarios match their expected value: scenarios 1-3 give delay 104 /
INR 100 / P01, delay 58 / INR 50 / P01 and delay 30 / INR 50 / P01 (the exact
30-minute boundary gives INR 50); scenario 4 (29 minutes, just below the
limit) and scenario 5 (8 minutes) give INR 0; scenario 6 calls only
`get_order_details`, which returns the not-found error, then the polite
refusal; scenario 7 calls no tool; scenario 8 uses `search_policy` and cites
P02.

### Task 7 - Single agent or several

{SINGLE_VS_SEVERAL}

### How to run

```bash
python -m src.agent
```
"""
    write_step3_report(step3_md)

    print("Saved:", REPORT_PATH)
    print("Scenarios:")
    for row in scenario_table_rows:
        print(f"  {row[0]}: {row[4]} | expected: {row[5]} | match: {row[6]}")

    # Acceptance checks for Step 3.
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert STEP2_MARKER in report_text and STEP3_MARKER in report_text
    assert transcript_table_md in report_text
    assert scenario_table_md in report_text
    assert "Single agent or several" in report_text
    assert f"delay of 104 minutes" in turn3["answer"] and "INR 100" in turn3["answer"]
    assert "ORD000266" in turn3["answer"]
    assert "Aarav" in turn11["answer"] and "ORD000266" in turn11["answer"]
    assert "turn 6" in turn12["answer"].lower() and "registered mobile number" in turn12["answer"]
    assert "similarity" in turn12["answer"]
    assert all(row[1] <= MAX_CONTEXT_TOKENS for row in buffer_rows)
    assert any(row[0] == 11 and row[3] > 0 for row in buffer_rows)
    print("Step 3 acceptance checks passed.")


if __name__ == "__main__":
    main()
