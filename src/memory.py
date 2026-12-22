"""Part E Step 2a: customer conversation memory (src/memory.py).

The Memory class has three parts plus a context-window guard:

    - Conversation buffer: a list of dictionaries with keys ``role``
      ("user" or "AI") and ``text``. It holds every turn.
    - Key facts: a dictionary updated each turn with the customer's name
      ("I am <Name>" or "My name is <Name>"), city ("from <City>") and the
      last order ID mentioned. All reads use ``.get()`` with a default so a
      missing fact never raises an error.
    - Vector memory: each user turn is embedded with the same
      all-MiniLM-L6-v2 model used in Parts C and D and stored with its user
      turn number. ``recall(query, k=2)`` returns the k most similar past
      turns by cosine similarity.
    - Context-window guard: MAX_CONTEXT_TOKENS = 150, approximating tokens
      as whitespace-separated words. ``history_for_prompt()`` returns the most
      recent turns that fit within that limit. Older turns are dropped from
      the buffer view only; they stay in the vector memory and key facts.

Run from the repository root:
    python -m src.memory
"""
from __future__ import annotations

import re

import numpy as np

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150
DEFAULT_RECALL_K = 2

NAME_RE = re.compile(r"(?:[Ii] am|[Mm]y name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"(?:[Ff]rom|[Ll]ive in|[Bb]ased in)\s+([A-Z][a-zA-Z]+)")
ORDER_ID_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text: str) -> int:
    """Approximate tokens as the number of whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """Conversation buffer, key facts and vector memory for one session."""

    def __init__(self) -> None:
        self.buffer: list[dict] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict] = []
        self.user_turns: int = 0

    # ------------------------------------------------------ buffer and facts
    def add_user(self, text: str) -> int:
        """Add one user turn, update key facts, embed it and return its turn number.

        Turn numbers count user turns only (1 for the first user message).
        """
        text = str(text).strip()
        self.user_turns += 1
        turn = self.user_turns
        self.buffer.append({"role": "user", "text": text})
        self._update_key_facts(text)
        vector = embed_texts([text])[0]
        self.vector_memory.append(
            {
                "turn": turn,
                "text": text,
                "vector": np.asarray(vector, dtype=np.float32),
            }
        )
        return turn

    def add_ai(self, text: str) -> None:
        """Append one AI answer to the conversation buffer."""
        self.buffer.append({"role": "AI", "text": str(text).strip()})

    def add_turn(self, user_text: str, ai_text: str) -> int:
        """Append one full turn (user then AI) and return the user turn number."""
        turn = self.add_user(user_text)
        self.add_ai(ai_text)
        return turn

    def _update_key_facts(self, text: str) -> None:
        """Update name, city and last order ID when the user message has them."""
        name_match = NAME_RE.search(text)
        if name_match:
            self.key_facts["name"] = name_match.group(1)
        city_match = CITY_RE.search(text)
        if city_match:
            self.key_facts["city"] = city_match.group(1)
        orders = ORDER_ID_RE.findall(text)
        if orders:
            self.key_facts["last_order_id"] = orders[-1]

    def get_fact(self, key: str, default=None):
        """Read one key fact with a default; a missing fact never raises."""
        return self.key_facts.get(key, default)

    @property
    def last_order_id(self) -> str | None:
        """The last order ID mentioned by the user, or None."""
        return self.get_fact("last_order_id")

    def facts(self) -> dict:
        """Return a copy of the key-facts dictionary."""
        return dict(self.key_facts)

    def facts_text(self) -> str:
        """Return key facts as one short sentence for the prompt and answer."""
        return (
            f"Customer name: {self.get_fact('name', 'not given')}. "
            f"City: {self.get_fact('city', 'not given')}. "
            f"Last order: {self.get_fact('last_order_id', 'none')}."
        )

    # ---------------------------------------------------------- vector memory
    def recall(self, query: str, k: int = DEFAULT_RECALL_K) -> list[dict]:
        """Return the k most similar past user turns by cosine similarity.

        Each result is a dictionary with keys turn, text and score, sorted by
        descending score. Returns an empty list for an empty query or an
        empty vector memory.
        """
        query = str(query).strip()
        if not query or not self.vector_memory:
            return []
        query_vector = np.asarray(embed_texts([query])[0], dtype=np.float32)
        scored = [
            {
                "turn": entry["turn"],
                "text": entry["text"],
                "score": float(cosine_sim(query_vector, entry["vector"])),
            }
            for entry in self.vector_memory
        ]
        scored.sort(key=lambda item: (-item["score"], item["turn"]))
        return scored[: max(int(k), 0)]

    # ------------------------------------------------- context-window guard
    def history_view(self) -> dict:
        """Return the recent buffer turns that fit in MAX_CONTEXT_TOKENS.

        Newer turns are kept first; when the next older turn would push the
        total over the limit, that turn and all older turns are dropped from
        this view. They are still in ``self.vector_memory`` and
        ``self.key_facts``.
        """
        selected: list[dict] = []
        total = 0
        for turn in reversed(self.buffer):
            tokens = count_tokens(turn["text"])
            if total + tokens > MAX_CONTEXT_TOKENS:
                break
            selected.append(turn)
            total += tokens
        selected.reverse()
        return {
            "turns": selected,
            "tokens": total,
            "dropped_turns": len(self.buffer) - len(selected),
        }

    def history_for_prompt(self) -> list[dict]:
        """Return the most recent turns that fit within MAX_CONTEXT_TOKENS."""
        return self.history_view()["turns"]

    def history_text(self, query: str | None = None, recalled: list[dict] | None = None, k: int = DEFAULT_RECALL_K) -> str:
        """Format key facts, recalled turns and the buffer view as prompt text.

        The agent passes this string to ``build_prompt`` as the history, so
        the prompt always contains all three memory parts.
        """
        view = self.history_view()
        if recalled is None:
            recalled = self.recall(query, k=k) if query else []
        lines = ["Key facts:", self.facts_text(), "", "Recalled turns:"]
        if recalled:
            for item in recalled:
                lines.append(
                    f"Turn {item['turn']} (similarity {item['score']:.4f}): {item['text']}"
                )
        else:
            lines.append("(none)")
        lines.extend(
            [
                "",
                f"Buffer view ({view['tokens']} tokens, "
                f"{view['dropped_turns']} older turns dropped):",
            ]
        )
        if view["turns"]:
            for turn in view["turns"]:
                lines.append(f"{turn['role']}: {turn['text']}")
        else:
            lines.append("(none)")
        return "\n".join(lines)


def main() -> None:
    # Key facts reads use .get with defaults on a fresh memory.
    mem = Memory()
    assert mem.buffer == [] and mem.vector_memory == [] and mem.key_facts == {}
    assert mem.get_fact("name") is None
    assert mem.get_fact("city", "unknown") == "unknown"
    assert mem.last_order_id is None
    assert "Customer name: not given." in mem.facts_text()
    assert MAX_CONTEXT_TOKENS == 150

    # Turn 1 sets the name and city. Buffer entries have exactly role and text.
    turn = mem.add_turn("Hi, I am Aarav from Pune.", "Hello Aarav.")
    assert turn == 1
    assert mem.buffer[0] == {"role": "user", "text": "Hi, I am Aarav from Pune."}
    assert mem.buffer[1] == {"role": "AI", "text": "Hello Aarav."}
    assert mem.key_facts == {"name": "Aarav", "city": "Pune"}
    assert mem.last_order_id is None

    # Turn 2 records the last order ID.
    mem.add_turn("My order ORD000266 was very late.", "Thanks, I will check.")
    assert mem.last_order_id == "ORD000266"
    assert [entry["turn"] for entry in mem.vector_memory] == [1, 2]
    assert len(mem.vector_memory[0]["vector"]) == 384

    # Vector recall finds turn 2 for an order question.
    recalled = mem.recall("What happened to my order ORD000266?", k=2)
    assert len(recalled) == 2
    assert recalled[0]["turn"] == 2
    assert all(set(item) == {"turn", "text", "score"} for item in recalled)
    assert recalled[0]["score"] >= recalled[1]["score"]

    # Build ten more turns; recall must find the mobile-number turn.
    filler = [
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
    ]
    for text in filler:
        mem.add_turn(text, "Short answer for this turn with a few words in it.")
    recalled = mem.recall("What did I ask earlier about changing my number?", k=2)
    assert recalled[0]["turn"] == 6 and "mobile number" in recalled[0]["text"]
    assert recalled[0]["score"] >= recalled[1]["score"]

    # Context guard: the view stays under 150 tokens and drops older turns,
    # but the buffer, vector memory and key facts keep every turn.
    view = mem.history_view()
    assert view["tokens"] <= MAX_CONTEXT_TOKENS
    assert view["dropped_turns"] > 0
    assert len(mem.history_for_prompt()) == len(view["turns"])
    assert len(mem.buffer) == 2 * 11
    assert len(mem.vector_memory) == 11
    assert mem.key_facts == {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
    assert "Key facts:" in mem.history_text("What did I ask earlier?", recalled=recalled)
    assert "Buffer view (" in mem.history_text("What did I ask earlier?", recalled=recalled)

    print(f"Buffer entries: {len(mem.buffer)}; vector memory turns: {len(mem.vector_memory)}")
    print(f"Buffer view: {view['tokens']} tokens, dropped {view['dropped_turns']} older turns")
    print(f"Recall top turn: {recalled[0]['turn']} ({recalled[0]['score']:.4f})")
    print("Memory acceptance checks passed.")


if __name__ == "__main__":
    main()
