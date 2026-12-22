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

## Part E Step 2 - Memory and agent loop (src/memory.py, src/agent.py)

All Step 2 code is in `src/memory.py` (memory) and `src/agent.py` (agent
loop, validation, rule table). Memory has three parts and one guard.

### Memory (`src/memory.py`)

| Component | Code | What it stores and how it is used |
| --- | --- | --- |
| Conversation buffer | `self.buffer` list | One dictionary `{"role": "user" or "AI", "text": ...}` per turn. It holds every turn of the session. |
| Key facts | `self.key_facts` dict | Updated each user turn: name from 'I am <Name>' or 'My name is <Name>', city from 'from <City>', and the last order ID mentioned. Every read goes through `get_fact` / `.get()` with a default. |
| Vector memory | `self.vector_memory` list | Each user turn is embedded with `all-MiniLM-L6-v2` (`src.text.embed_texts`) and stored with its user turn number (1 to 12 for the scripted session). |
| Recall | `recall(query, k=2)` | Embeds the query, computes cosine similarity (`src.rag.cosine_sim`) against each stored user turn, and returns the k best turns with keys turn, text, score. |
| Context-window guard | `MAX_CONTEXT_TOKENS = 150`, `history_for_prompt()` | Tokens are approximated as whitespace-separated words (`count_tokens`). The buffer view keeps the most recent turns that fit; older turns are dropped from the view only and stay in the vector memory and key facts. |
| Prompt use | `history_text()` | Formats key facts, recalled turns and the buffer view as the history string passed to `build_prompt`, so every prompt carries all three. |

Key facts in the scripted session:

| Turn | User message | Key facts after the turn |
| --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | `name` = Aarav, `city` = Pune (no order yet) |
| 2 | My order ORD000266 was very late. | `last_order_id` = ORD000266 |
| 3 | Will I get any compensation for it? | Key facts supply ORD000266 (R3); reads use `.get()` with defaults |

The scripted session ends with `key_facts = {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}`.
Every read in the code uses `get_fact(key, default)` (which calls
`self.key_facts.get(key, default)`), so a missing fact never raises an error.

**Vector memory recall (turn 12).** The query is
'What did I ask earlier about changing my number?'. The two most similar past user turns are:

| Recalled turn | Past user message | Cosine similarity |
| --- | --- | --- |
| 6 | How do I change my registered mobile number? | 0.5552 |
| 11 | Remind me which order I complained about and what is my name? | 0.3059 |

The top match is user turn 6 with similarity
0.5552; turn 12's answer uses it as the first Context
chunk tagged `[MEMORY]`.

**Context-window guard.** `MAX_CONTEXT_TOKENS = 150`, counting tokens as
whitespace-separated words. The table shows the buffer view used in each
turn's prompt (before the current turn and answer are added). The view never
exceeds 150 words and older turns are dropped from the view by turn 11 and
12, while all 12 user turns remain in the vector memory and the key facts are
unchanged.

| Turn | Buffer tokens in prompt view | Turns shown | Older turns dropped | Dropped? |
| --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | no |
| 2 | 24 | 2 | 0 | no |
| 3 | 51 | 4 | 0 | no |
| 4 | 79 | 6 | 0 | no |
| 5 | 134 | 8 | 0 | no |
| 6 | 149 | 8 | 2 | yes |
| 7 | 141 | 6 | 6 | yes |
| 8 | 127 | 6 | 8 | yes |
| 9 | 131 | 6 | 10 | yes |
| 10 | 138 | 6 | 12 | yes |
| 11 | 142 | 6 | 14 | yes |
| 12 | 120 | 6 | 16 | yes |

### Agent loop (`src/agent.py`)

`run_agent(message, session)` runs the four stages in order and returns the
answer plus the trace. `session` is a `Memory` instance; a fresh `Memory` is
created when it is `None`.

1. **Perceive** (`perceive`): builds the input dictionary with the raw text,
   the order ID token found by the regular expression `\bORD\d+\b`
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

| Rule | Priority | Condition (code) | Action and answer |
| --- | --- | --- | --- |
| R0 | 1 | Message is empty or whitespace only | No tool. Polite refusal: 'Please write a message so I can help with your order or a policy question.' |
| R1 | 2 | An `ORD` token is found by `\bORD\d+\b`, but it is not `ORD` plus exactly 6 digits | No tool. Polite refusal that names the bad ID and shows the ORD + 6 digits format. |
| R2 | 3 | A well-formed order ID is in the message (whatever the ticket class) | `get_order_details`; if found also `check_delay_compensation` and `predict_refund_risk`; if not found, polite refusal after the single `get_order_details` call. |
| R3 | 4 | No order ID, message has a lateness/compensation word, and key facts hold a last order ID | `get_order_details` and `check_delay_compensation` on the remembered order. |
| R4 | 5 | Message asks what was said earlier (`RECALL_PHRASES`) | `memory.recall(query, k=2)` (not a tool); the recalled turn is the first Context chunk tagged `[MEMORY]`. |
| R5 | 6 | Message asks for remembered facts (`FACT_PHRASES`) | `memory.key_facts` (not a tool); the key-facts sentence is the first Context chunk tagged `[MEMORY]`. |
| R6 | 7 | Greeting only: first word hi/hello/hey/namaste, no question word, no order ID | No tool. Short greeting reply tagged `[CARE]`. |
| R7 | 8 | Any other message: no order ID, no memory cue, not a greeting | `search_policy(message)`; the top 3 policy chunks are the Context. Refuse with 'No policy found for this question.' when the top-1 score is below MIN_SCORE = 0.20. |

- Lateness/compensation words (`COMPENSATION_KEYWORDS`): 'late', 'delay', 'delayed', 'compensation', 'compensate', 'wallet credit', 'credit'.
- Recall phrases (`RECALL_PHRASES`): 'what did i ask', 'asked earlier', 'ask earlier', 'earlier ask', 'previous question', 'recall', 'what did i say'.
- Fact phrases (`FACT_PHRASES`): 'remind me', 'my name', 'which order', 'who am i'.
- Greeting words (`GREETING_WORDS`): hello, hey, hi, namaste; a greeting must not contain a question word, the word 'order' or an order ID.

**About the ticket class.** Part C's classifier has six service queues
(app_or_account, food_quality, late_delivery, payment_failure, refund_status,
wrong_or_missing_item) and no policy-question class. The class label is
recorded in Perceive and in the trace Thought, but it does not choose tools.
A valid order ID in the message (R2) or a remembered order (R3) always calls
`get_order_details` and `check_delay_compensation` whatever the class label.
A message that reaches R7 calls `search_policy` whatever its class label.

### Example trace: turn 3 (remembered order, no order ID in the message)

Input: `Will I get any compensation for it?`

Rule R3 runs because the message asks about compensation and key facts hold
`last_order_id = ORD000266`.

```json
[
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
]
```

The first Context chunk is tagged `[P01]`:
`Order ORD000266 had a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Policy P01 gives INR 100 compensation. [P01]`

### Validation behaviour

| Case | Input | Tools called | Trace entries | Answer (polite refusal) |
| --- | --- | --- | --- | --- |
| malformed order ID | `'Where is ORD00026?'` | none | 1 | The order ID ORD00026 is not valid. A valid order ID is ORD followed by exactly 6 digits (for example ORD000266). Please check the ID and try again. [CARE] |
| empty / whitespace-only message | `'   '` | none | 1 | Please write a message so I can help with your order or a policy question. [CARE] |
| well-formed ID, not in orders table | `'ORD999999 never reached me'` | get_order_details | 1 | I could not find order ORD999999. Please check the order ID and try again. [CARE] |

For `ORD999999` the trace has exactly one entry:

```json
[
  {
    "thought": "Valid order ID ORD999999 found (ticket class late_delivery); look up the order details.",
    "action": "get_order_details",
    "action_input": {
      "order_id": "ORD999999"
    },
    "observation": {
      "error": "Order ID not found: ORD999999."
    }
  }
]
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

Step 3 adds the full 12-turn transcript, the eight-scenario table and the
single-versus-several-agents discussion.
