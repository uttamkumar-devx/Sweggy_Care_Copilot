"""Part D Step 3: grounded prompt, deterministic mock LLM and answer().

Part D split:
    Steps 1-2 (src/rag.py): chunkers, embeddings, cosine_sim, store,
        retrieve, and retrieval evaluation.
    Step 3 (this file): build_prompt, prompts/system_prompt.md, mock_llm,
        answer(query) with MIN_SCORE, the hallucination check, and the
        RAG versus fine-tuning section in docs/rag_report.md.

Run from the repository root:
    python -m src.llm

Reads:
    prompts/system_prompt.md
    data/processed/policy_chunks_store.jsonl (through src.rag.retrieve)

Writes:
    docs/rag_report.md (appends Step 3; keeps Steps 1 and 2)
"""
from __future__ import annotations

import re
from pathlib import Path

from src.rag import (
    LABELLED_QUESTIONS,
    REPORT_PATH,
    STEP2_MARKER,
    retrieve,
)

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")
STEP3_MARKER = "## Part D Step 3 - Prompt, mock LLM, grounded answers and hallucination check"

# Chosen from evidence (see docs/rag_report.md): in-scope top-1 scores are
# 0.2763 to 0.6623; out-of-scope top-1 scores are 0.0207 to 0.1381.
MIN_SCORE = 0.20
TOP_K = 3
INSUFFICIENT_TAG = "INSUFFICIENT"
INSUFFICIENT_ANSWER = "No policy found for this question."
MAX_ANSWER_WORDS = 80

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


# ------------------------------------------------------------- prompt builder
def _load_static_prompt() -> str:
    if not SYSTEM_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Prompt file not found: {SYSTEM_PROMPT_PATH}")
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _normalise_tag(value) -> str:
    tag = str(value).strip().strip("[]").strip().upper()
    return tag if tag else "CONTEXT"


def chunk_source(chunk) -> str:
    """Return the source tag for a chunk: policy ID, MEMORY, or tool tag."""
    if isinstance(chunk, dict):
        for key in ("source", "policy_id", "chunk_id", "tag"):
            if chunk.get(key):
                return _normalise_tag(chunk[key])
        return "CONTEXT"
    return "CONTEXT"


def _chunk_text(chunk) -> str:
    if isinstance(chunk, dict):
        for key in ("text", "content", "observation"):
            if chunk.get(key) is not None:
                return " ".join(str(chunk[key]).split())
        return " ".join(str(chunk).split())
    return " ".join(str(chunk).split())


def _format_history(history) -> str:
    """Format conversation history as plain lines for the prompt."""
    if not history:
        return "(none)"
    if isinstance(history, str):
        return history.strip() or "(none)"
    if isinstance(history, dict):
        lines = [f"{key}: {value}" for key, value in history.items() if value not in (None, "")]
        return "\n".join(lines) if lines else "(none)"
    lines = []
    for turn in history:
        if isinstance(turn, dict):
            role = str(turn.get("role", "user"))
            text = turn.get("text", turn.get("content", ""))
            lines.append(f"{role}: {' '.join(str(text).split())}")
        else:
            lines.append(" ".join(str(turn).split()))
    return "\n".join(lines) if lines else "(none)"


def build_prompt(query: str, chunks, history) -> str:
    """Return one prompt string with Goal, Context, Constraint, Format, Example.

    The static instructions come from prompts/system_prompt.md. Each context
    chunk is one line prefixed with its source tag in square brackets:
    a policy ID such as [P02], [MEMORY] for Part E memory chunks, or a tool
    tag. An empty chunk list marks the context as insufficient.
    """
    static = _load_static_prompt()
    anchor = static.find("Constraint:")
    if anchor == -1:
        raise ValueError("prompts/system_prompt.md must contain a 'Constraint:' section")
    goal_block = static[:anchor].strip()
    tail_block = static[anchor:].strip()

    if chunks:
        context_lines = [
            f"[{chunk_source(chunk)}] {_chunk_text(chunk)}" for chunk in chunks
        ]
    else:
        context_lines = [
            f"[{INSUFFICIENT_TAG}] No policy context passed the minimum cosine score."
        ]
    context_block = "\n".join(context_lines)
    history_text = _format_history(history)

    return (
        f"{goal_block}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:\n{query.strip()}\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"{tail_block}"
    )


# ------------------------------------------------------------------ mock LLM
def _parse_context_chunks(prompt: str) -> list[tuple[str, str]]:
    """Parse the tagged chunk lines of the first Context section in a prompt."""
    lines = prompt.splitlines()
    in_context = False
    seen_goal = False
    parsed: list[tuple[str, str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped == "Goal:":
            seen_goal = True
            continue
        if seen_goal and stripped == "Context:":
            in_context = True
            continue
        if not in_context:
            continue
        if not stripped:
            if parsed:
                break
            continue
        if not stripped.startswith("["):
            break
        match = re.match(r"^\[([^\]]+)\]\s*(.*)$", stripped)
        if match:
            parsed.append((match.group(1).strip(), match.group(2).strip()))
    return parsed


def _first_chunk_text(raw: str) -> str:
    """Flatten the first chunk into plain answer text (no markdown heading)."""
    text = raw.strip()
    if text.startswith("#"):
        text = re.sub(r"^#+\s*", "", text)
        text = re.sub(r"^P\d{2}\s*[-:]\s*", "", text)
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        if len(lines) >= 2:
            title = lines[0].rstrip(":")
            text = f"{title}: " + " ".join(lines[1:])
        else:
            text = " ".join(lines)
    return " ".join(text.split())


def mock_llm(prompt: str) -> str:
    """Deterministic offline stand-in for a language model.

    Parses the Context section, takes only the first context chunk, and
    returns its text (under 80 words) ending with the chunk's tag in square
    brackets: [P05] for a policy chunk, [MEMORY] for a Part E memory chunk.
    Returns exactly 'No policy found for this question.' when the prompt
    marks the context as insufficient. Pure Python; no network calls.
    """
    chunks = _parse_context_chunks(prompt)
    if not chunks:
        return INSUFFICIENT_ANSWER
    tag, raw_text = chunks[0]
    if _normalise_tag(tag) == INSUFFICIENT_TAG:
        return INSUFFICIENT_ANSWER
    text = _first_chunk_text(raw_text)
    if not text:
        return INSUFFICIENT_ANSWER
    words = text.split()
    max_content_words = MAX_ANSWER_WORDS - 2  # leave room for the tag and stay under 80
    if len(words) > max_content_words:
        words = words[: max_content_words - 1] + ["..."]
    return " ".join(words) + f" [{_normalise_tag(tag)}]"


# ----------------------------------------------------------------- answer()
def answer(query: str, history=None, k: int = TOP_K) -> str:
    """Retrieve policies for a question and return a grounded mock answer.

    Retrieves the top k section chunks, refuses (empty context) when the
    top-1 cosine score is below MIN_SCORE, otherwise builds the prompt from
    the top chunks and returns mock_llm's answer.
    """
    results = retrieve(query, k=k)
    top_score = results[0]["score"] if results else -1.0
    if top_score < MIN_SCORE:
        prompt = build_prompt(query, [], history)
    else:
        prompt = build_prompt(query, results, history)
    return mock_llm(prompt)


def cited_policy(ans: str) -> str | None:
    """Return the last [Pxx] citation in an answer, or None."""
    matches = re.findall(r"\[(P\d{2})\]", ans)
    return matches[-1] if matches else None


# --------------------------------------------------------------- report writer
def write_step3_report(step3_md: str, path: Path = REPORT_PATH) -> None:
    """Keep Steps 1-2 and replace any old Step 3 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# RAG report (Part D)\n\n"
    marker_at = text.find(STEP3_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step3_md, encoding="utf-8")


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def main() -> None:
    # ---------------------------------------------------------- task 5 checks
    static_prompt = _load_static_prompt()
    for label in ("Goal:", "Constraint:", "Format:", "Example:"):
        assert label in static_prompt, f"Static prompt is missing {label}"

    sample_query = "How long do UPI refunds take?"
    sample_results = retrieve(sample_query, k=TOP_K)
    sample_history = [
        {"role": "user", "text": "Hi, I am Aarav from Pune."},
        {"role": "AI", "text": "Hello Aarav. How can I help?"},
    ]
    sample_prompt = build_prompt(sample_query, sample_results, sample_history)
    for label in ("Goal:", "Context:", "Constraint:", "Format:", "Example:"):
        assert label in sample_prompt, f"Prompt is missing section {label}"
    positions = [sample_prompt.find(label) for label in ("Goal:", "Context:", "Constraint:", "Format:", "Example:")]
    assert positions == sorted(positions), "Prompt sections must appear in order"
    assert "[P02]" in sample_prompt
    assert sample_prompt.count("Question:") >= 3  # 2 examples + current question
    assert "No policy found for this question." in sample_prompt

    sample_answer = mock_llm(sample_prompt)
    assert mock_llm(sample_prompt) == sample_answer, "mock_llm must be deterministic"
    assert sample_answer == answer(sample_query)
    assert sample_answer.endswith("[P02]")
    assert cited_policy(sample_answer) == "P02"
    assert len(sample_answer.split()) < MAX_ANSWER_WORDS

    # Memory chunk placed first must end with [MEMORY].
    memory_chunk = {
        "source": "MEMORY",
        "text": "Customer name: Aarav. City: Pune. Last order: ORD000266.",
    }
    memory_prompt = build_prompt(
        "Remind me which order I complained about and what is my name?",
        [memory_chunk] + sample_results,
        sample_history,
    )
    memory_answer = mock_llm(memory_prompt)
    assert memory_answer.endswith("[MEMORY]")
    assert "Aarav" in memory_answer and "ORD000266" in memory_answer
    assert memory_answer == mock_llm(memory_prompt)
    assert "UPI refunds" not in memory_answer  # only the first chunk is used

    # Insufficient context: empty chunk list marks the prompt and gives exact refusal.
    refusal_prompt = build_prompt("What is the capital of Australia?", [], [])
    assert f"[{INSUFFICIENT_TAG}]" in refusal_prompt
    assert mock_llm(refusal_prompt) == INSUFFICIENT_ANSWER
    assert "Context:" in refusal_prompt and "Example:" in refusal_prompt

    # ---------------------------------------------------------- task 6
    evaluation = []
    for number, question, correct in LABELLED_QUESTIONS:
        top = retrieve(question, k=TOP_K)[0]
        ans = answer(question)
        cited = cited_policy(ans)
        refused = ans == INSUFFICIENT_ANSWER
        evaluation.append(
            {
                "number": number,
                "scope": "in-scope",
                "question": question,
                "top_id": top["chunk_id"],
                "top_score": top["score"],
                "expected": correct,
                "answer": ans,
                "cited": cited,
                "refused": refused,
                "correct_id": (not refused) and cited == correct,
            }
        )
    for offset, question in enumerate(OUT_OF_SCOPE_QUESTIONS, start=1):
        top = retrieve(question, k=TOP_K)[0]
        ans = answer(question)
        evaluation.append(
            {
                "number": f"OOS{offset}",
                "scope": "out-of-scope",
                "question": question,
                "top_id": top["chunk_id"],
                "top_score": top["score"],
                "expected": "refuse",
                "answer": ans,
                "cited": cited_policy(ans),
                "refused": ans == INSUFFICIENT_ANSWER,
                "correct_id": False,
            }
        )

    in_scope = [row for row in evaluation if row["scope"] == "in-scope"]
    out_scope = [row for row in evaluation if row["scope"] == "out-of-scope"]
    assert len(in_scope) == 12 and len(out_scope) == 3
    in_min = min(row["top_score"] for row in in_scope)
    in_max = max(row["top_score"] for row in in_scope)
    out_min = min(row["top_score"] for row in out_scope)
    out_max = max(row["top_score"] for row in out_scope)
    assert out_max < MIN_SCORE < in_min, "MIN_SCORE must sit between OOS max and in-scope min"

    correct_ids = [row["number"] for row in in_scope if row["correct_id"]]
    wrong_ids = [
        (row["number"], row["expected"], row["cited"])
        for row in in_scope
        if not row["correct_id"] and not row["refused"]
    ]
    refused_in_scope = [row["number"] for row in in_scope if row["refused"]]
    refused_out_scope = [row["number"] for row in out_scope if row["refused"]]
    assert len(correct_ids) + len(wrong_ids) + len(refused_in_scope) == 12
    assert len(refused_out_scope) == 3
    assert all(row["refused"] == (row["answer"] == INSUFFICIENT_ANSWER) for row in evaluation)
    assert all(row["top_score"] < MIN_SCORE for row in out_scope)

    hallucination_rows = []
    for row in evaluation:
        result_text = (
            "correct policy ID"
            if row["correct_id"]
            else ("correctly refused" if row["scope"] == "out-of-scope" and row["refused"] else f"wrong ID (expected {row['expected']})")
        )
        hallucination_rows.append(
            [
                row["number"],
                row["scope"],
                row["question"],
                f"{row['top_id']} ({row['top_score']:.4f})",
                row["expected"],
                row["answer"],
                result_text,
            ]
        )
    hallucination_table_md = md_table(
        [
            "#",
            "Scope",
            "Query",
            "Top-1 chunk (score)",
            "Correct policy",
            "Answer from answer(query)",
            "Result",
        ],
        hallucination_rows,
    )
    wrong_summary = (
        "; ".join(f"Q{num} cites [{cited}] instead of [{exp}]" for num, exp, cited in wrong_ids)
        if wrong_ids
        else "none"
    )

    sample_prompt_md = sample_prompt
    step3_md = f"""{STEP3_MARKER}

All Step 3 code is in `src/llm.py`; the static prompt text is in
`prompts/system_prompt.md`.

### Prompt builder and the static system prompt

`build_prompt(query, chunks, history)` returns one prompt string with the
five labelled sections in this order: **Goal**, **Context**, **Constraint**,
**Format**, **Example**. I also add the current **Question** and
**Conversation history** blocks after the Context so the prompt carries the
conversation (Part E needs this). The static part (Goal, Constraint, Format
and the two worked Example questions) is saved in `prompts/system_prompt.md`;
`build_prompt` reads that file and inserts the dynamic Context.

- **Context tags:** every chunk is one line prefixed with its source tag in
  square brackets. A policy chunk gets its policy ID, for example `[P02]`.
  A memory chunk from Part E gets `[MEMORY]` (pass `source` or `chunk_id` as
  `MEMORY`). Tool-result chunks can use their own tag.
- **Worked examples:** one answers a failed-UPI question and cites `[P05]`;
  one refuses the out-of-scope question 'What is the capital of Australia?'
  with exactly `No policy found for this question.`
- **Insufficient context:** when `chunks` is empty, Context contains
  `[{INSUFFICIENT_TAG}] No policy context passed the minimum cosine score.`
  so the prompt marks the context as insufficient.

Example prompt built for '{sample_query}' with a short history:

```text
{sample_prompt_md}
```

### Deterministic mock LLM

`mock_llm(prompt)` is pure Python and calls no network service. It parses the
first Context section and uses only the **first** context chunk:

1. If the Context is missing, empty, or tagged `INSUFFICIENT`, it returns
   exactly `No policy found for this question.`
2. Otherwise it cleans the first chunk text into a short answer (Markdown
   heading removed, whitespace collapsed, cut to stay under 80 words) and
   ends with the chunk's source tag in square brackets: the policy ID such as
   `[{cited_policy(sample_answer)}]`, or `[MEMORY]` for a Part E memory chunk
   placed first.
3. The same prompt always gives the same output. Check:
   `mock_llm(sample_prompt)` = `mock_llm(sample_prompt)` = '{sample_answer}'.
   For a memory chunk placed first, the answer ends with `[MEMORY]`:
   '{memory_answer}'.

### `answer(query)` and the choice of MIN_SCORE

`answer(query)` retrieves the top 3 section chunks with `retrieve`, reads the
top-1 cosine score, and compares it with **MIN_SCORE = {MIN_SCORE:.2f}**. If
the top-1 score is below MIN_SCORE, it builds the prompt with an empty
context (insufficient marker) and returns the refusal. Otherwise it builds
the prompt from the top 3 chunks and returns `mock_llm(prompt)`.

Evidence for MIN_SCORE: the 12 in-scope questions have top-1 scores from
**{in_min:.4f}** to **{in_max:.4f}**, and the 3 out-of-scope questions have
top-1 scores from **{out_min:.4f}** to **{out_max:.4f}**. The highest
out-of-scope score ({out_max:.4f}, the laptop question) is well below the
lowest in-scope score ({in_min:.4f}, the cold-biryani question). I set
MIN_SCORE = {MIN_SCORE:.2f}, inside that gap: it is above every out-of-scope
score and below every in-scope score.

### Hallucination check

All 15 queries are scored with the same MIN_SCORE = {MIN_SCORE:.2f} and the
same `answer(query)` function.

{hallucination_table_md}

**Summary.** MIN_SCORE = {MIN_SCORE:.2f}. In-scope: **{len(correct_ids)}/12**
return the correct policy ID; **{len(wrong_ids)}** return a wrong policy ID
({wrong_summary}); **{len(refused_in_scope)}/12** in-scope questions are
wrongly refused. Out-of-scope: **{len(refused_out_scope)}/3** are correctly
refused with exactly `No policy found for this question.` The two wrong
in-scope policy IDs are the same retrieval top-1 misses found in Step 2
(Q1 and Q12); the prompt and refusal logic did not add any new errors. The
refusal threshold works because every out-of-scope score is below MIN_SCORE
and every in-scope score is above it.

### RAG versus fine-tuning

- A care policy handbook changes often: the late-delivery limits (30 and 60
  minutes), fee amounts, refund timelines and membership rules are business
  settings that can change at any time.
- With retrieval, the handbook stays as plain text. When a threshold changes,
  I edit `data/raw/policies.md`, rebuild the section store and the next
  answer uses the new number. No model training is needed.
- Fine-tuning would write the old numbers into model weights. Every policy
  change would need new training examples and a retrain, and the model could
  still mix old and new rules.
- Retrieval also gives a source tag such as `[P02]` for every answer, so the
  customer and care team can check the exact policy text.
- Retrieval supports an honest refusal: when the best cosine score is below
  MIN_SCORE, `answer` returns `No policy found for this question.` instead of
  inventing an answer.
- Fine-tuning does not give a clean "no policy matches" signal, so an
  out-of-scope question such as a laptop recommendation can get a confident
  but wrong reply.
- A trained model is better for the Part C ticket classifier
  (`classify_ticket`): it maps messy free-text tickets to one of six fixed
  queues by learning patterns from 900 labelled tickets, and no policy passage
  contains that routing decision.
- The Part B refund-risk model is also a trained model (it predicts a
  probability from order features), while retrieval is the right tool here
  because the answer must quote the current written policy.
"""
    write_step3_report(step3_md)

    print("Sample prompt answer:", sample_answer)
    print("Memory answer:", memory_answer)
    print(f"MIN_SCORE={MIN_SCORE:.2f}; in-scope top-1 range {in_min:.4f}-{in_max:.4f}; out-of-scope {out_min:.4f}-{out_max:.4f}")
    print(f"In-scope correct policy ID: {len(correct_ids)}/12; wrong IDs: {wrong_ids}; refused in-scope: {refused_in_scope}")
    print(f"Out-of-scope correctly refused: {len(refused_out_scope)}/3")
    print("Saved:", REPORT_PATH)

    # Acceptance checks for Step 3.
    assert all(sample_prompt.count(label) >= 1 for label in ("Goal:", "Context:", "Constraint:", "Format:", "Example:"))
    assert SYSTEM_PROMPT_PATH.exists() and SYSTEM_PROMPT_PATH.stat().st_size > 0
    assert sample_answer == mock_llm(build_prompt(sample_query, sample_results, sample_history))
    assert memory_answer == mock_llm(memory_prompt) and memory_answer.endswith("[MEMORY]")
    assert mock_llm(refusal_prompt) == INSUFFICIENT_ANSWER
    assert len(hallucination_rows) == 15
    assert len(refused_out_scope) == 3
    assert all(row["refused"] for row in out_scope)
    assert all(row["answer"] == INSUFFICIENT_ANSWER for row in out_scope)
    assert 0.0 <= MIN_SCORE <= 1.0 and out_max < MIN_SCORE < in_min
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert STEP2_MARKER in report_text and STEP3_MARKER in report_text
    assert "RAG versus fine-tuning" in report_text
    assert "MIN_SCORE" in report_text and "No policy found for this question." in report_text
    print("Step 3 acceptance checks passed.")


if __name__ == "__main__":
    main()
