"""Part D: policy retrieval and grounded answers (RAG).

Part D split:
    Step 1 (this file): section and fixed-size chunkers, embeddings with
        all-MiniLM-L6-v2, manual cosine_sim checked against scikit-learn,
        plain-file section store, and retrieve(query, k=3, store=...).
    Step 2 (later): retrieval evaluation (12 labelled questions, hit@1 and
        hit@3 for both chunkers and a keyword baseline).
    Step 3 (later): build_prompt, prompts/system_prompt.md, mock_llm,
        answer(query), hallucination check, RAG versus fine-tuning.

Run from the repository root:
    python -m src.rag

Reads:
    data/raw/policies.md

Writes:
    data/processed/policy_chunks_store.jsonl
    docs/rag_report.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.text import EMBED_DIM, EMBED_MODEL_NAME, embed_texts

POLICIES_PATH = Path("data/raw/policies.md")
STORE_PATH = Path("data/processed/policy_chunks_store.jsonl")
REPORT_PATH = Path("docs/rag_report.md")

FIXED_CHUNK_SIZE = 200
TOP_K = 3
SECTION_HEADING_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.MULTILINE)
STEP1_MARKER = "## Part D Step 1 - Chunking, embeddings, cosine similarity and retrieval"


# ---------------------------------------------------------------- chunkers
def parse_section_chunks(text: str) -> list[dict]:
    """One chunk per policy section (P01 to P12), with the original text."""
    matches = list(SECTION_HEADING_RE.finditer(text))
    if not matches:
        raise ValueError("No policy sections found (expected lines like '## P01 - ...')")
    chunks = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        policy_id = match.group(1)
        title = match.group(2).strip()
        chunks.append(
            {
                "chunk_id": policy_id,
                "policy_id": policy_id,
                "title": title,
                "text": text[start:end].strip(),
                "start": start,
                "end": end,
            }
        )
    return chunks


def fixed_size_chunks(text: str, size: int = FIXED_CHUNK_SIZE) -> list[dict]:
    """Cut the whole handbook text into non-overlapping chunks of `size` chars."""
    chunks = []
    for i, start in enumerate(range(0, len(text), size), start=1):
        end = min(start + size, len(text))
        chunks.append(
            {
                "chunk_id": f"F{i:03d}",
                "start": start,
                "end": end,
                "text": text[start:end],
            }
        )
    return chunks


def cut_flags(text: str, start: int, end: int) -> dict[str, bool]:
    """Describe how a fixed-size cut lands relative to words and sentences."""
    chunk = text[start:end]
    stripped = chunk.rstrip()
    begins_mid_word = (
        start > 0 and text[start - 1].isalnum() and text[start:start + 1].isalnum()
    )
    ends_mid_word = (
        end < len(text) and text[end - 1:end].isalnum() and text[end:end + 1].isalnum()
    )
    ends_mid_sentence = (
        end < len(text)
        and bool(stripped)
        and stripped[-1] not in ".!?:"
        and text[end:end + 1] not in "\n"
        and not text[end:].lstrip().startswith("##")
    )
    begins_mid_sentence = (
        start > 0
        and not begins_mid_word
        and text[start:start + 1].islower()
    )
    return {
        "begins_mid_word": begins_mid_word,
        "ends_mid_word": ends_mid_word,
        "begins_mid_sentence": begins_mid_sentence,
        "ends_mid_sentence": ends_mid_sentence,
    }


def word_around(text: str, boundary: int) -> tuple[str, str, str]:
    """Return (whole word, left part, right part) for a word cut at boundary."""
    left = boundary
    while left > 0 and text[left - 1].isalnum():
        left -= 1
    right = boundary
    while right < len(text) and text[right].isalnum():
        right += 1
    return text[left:right], text[left:boundary], text[boundary:right]


def pick_boundary_examples(
    text: str, fixed_chunks: list[dict]
) -> list[tuple[dict, dict]]:
    """Pick three distinct chunks: end mid-sentence, end mid-word, start mid-word."""
    end_sentence = None
    end_word = None
    start_word = None
    flags_by_id = {}
    for chunk in fixed_chunks:
        flags = cut_flags(text, chunk["start"], chunk["end"])
        flags_by_id[chunk["chunk_id"]] = flags
        if end_sentence is None and flags["ends_mid_sentence"] and not flags["ends_mid_word"]:
            end_sentence = chunk
        if end_word is None and flags["ends_mid_word"]:
            end_word = chunk
    for chunk in fixed_chunks:
        flags = flags_by_id[chunk["chunk_id"]]
        if flags["begins_mid_word"] and chunk["chunk_id"] not in {
            end_sentence["chunk_id"] if end_sentence else None,
            end_word["chunk_id"] if end_word else None,
        }:
            start_word = chunk
            break
    picked = [c for c in (end_sentence, end_word, start_word) if c is not None]
    return [(chunk, flags_by_id[chunk["chunk_id"]]) for chunk in picked]


def describe_cut(text: str, chunk: dict, flags: dict) -> tuple[str, str]:
    """Return (cut type, what the cut does to meaning) for one boundary chunk."""
    start, end = chunk["start"], chunk["end"]
    cut_types = []
    notes = []
    effects = []
    if flags["ends_mid_word"]:
        word, left, right = word_around(text, end)
        cut_types.append("ends mid-word")
        notes.append(
            f"Ends inside the word '{word}': ends with '{left}', next chunk starts with '{right}'."
        )
        effects.append(
            f"The word '{word}' is broken into '{left}' and '{right}', so neither piece "
            "carries the full word meaning. The embedding model and a keyword matcher "
            "see broken text, and an answer built from one chunk can quote half a word."
        )
    if flags["begins_mid_word"]:
        word, left, right = word_around(text, start)
        cut_types.append("begins mid-word")
        notes.append(
            f"Begins inside the word '{word}': starts with '{right}', previous chunk ended with '{left}'."
        )
        effects.append(
            f"The chunk starts with the piece '{right}' of '{word}'. The word meaning is "
            "split between two chunks, so retrieval and grounded answers can miss it."
        )
    if flags["ends_mid_sentence"] and not flags["ends_mid_word"]:
        cut_types.append("ends mid-sentence")
        last_words = " ".join(chunk["text"].split()[-6:])
        notes.append(
            f"Ends in the middle of a sentence: the chunk ends with '... {last_words}' "
            "and the sentence continues in the next chunk."
        )
        effects.append(
            "The rule is split across two chunks, so no single chunk states it fully. "
            "Retrieval can return half the rule, and a grounded answer may miss a "
            "condition or number."
        )
    if flags["begins_mid_sentence"] and not flags["begins_mid_word"]:
        cut_types.append("begins mid-sentence")
        first_words = " ".join(chunk["text"].split()[:6])
        notes.append(
            f"Begins in the middle of a sentence: the chunk starts with '{first_words} ...' "
            "with no policy heading."
        )
        effects.append(
            "The chunk starts without its subject or policy heading, so its meaning is "
            "harder to match to a question."
        )
    cut_type = " and ".join(cut_types) if cut_types else "no word or sentence cut"
    explanation = " ".join(notes + effects) if notes else "This chunk does not cut a word or sentence."
    return cut_type, explanation


# ------------------------------------------------------- embeddings and cosine
def cosine_sim(a, b) -> float:
    """Cosine similarity from the dot product and the two vector magnitudes."""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    dot = float(np.dot(va, vb))
    magnitude = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if magnitude == 0.0:
        return 0.0
    return dot / magnitude


# ------------------------------------------------------------ section store
def save_store(entries: list[dict], path: Path = STORE_PATH) -> None:
    """Write the section store as JSON Lines: one entry per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            record = {
                "chunk_id": entry["chunk_id"],
                "policy_id": entry["policy_id"],
                "title": entry["title"],
                "text": entry["text"],
                "vector": [float(v) for v in entry["vector"]],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_store(path: Path = STORE_PATH) -> list[dict]:
    """Read the JSON Lines section store."""
    entries = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def retrieve(
    query: str,
    k: int = TOP_K,
    store: str | Path | list[dict] = STORE_PATH,
) -> list[dict]:
    """Return the top k section chunks by cosine similarity, highest score first.

    `store` can be the path to the saved section store or a loaded entry list.
    Each result has chunk_id, text and score.
    """
    entries = load_store(store) if isinstance(store, (str, Path)) else list(store)
    query_vector = embed_texts([query])[0]
    scored = [
        (entry, cosine_sim(query_vector, entry["vector"])) for entry in entries
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [
        {
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": float(score),
        }
        for entry, score in scored[:k]
    ]


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def write_step1_report(step1_md: str, path: Path = REPORT_PATH) -> None:
    """Keep earlier text and replace any old Step 1 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# RAG report (Part D)\n\n"
    marker_at = text.find(STEP1_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step1_md, encoding="utf-8")


def main() -> None:
    handbook = POLICIES_PATH.read_text(encoding="utf-8")

    # ---------------------------------------------------------- task 1
    section_chunks = parse_section_chunks(handbook)
    section_ids = [chunk["chunk_id"] for chunk in section_chunks]
    assert len(section_chunks) == 12, "Section chunker must return 12 chunks"
    assert section_ids == [f"P{i:02d}" for i in range(1, 13)]
    assert all(chunk["policy_id"] in chunk["text"][:8] for chunk in section_chunks)

    fixed_chunks = fixed_size_chunks(handbook)
    assert "".join(chunk["text"] for chunk in fixed_chunks) == handbook
    n_full = sum(1 for chunk in fixed_chunks if len(chunk["text"]) == FIXED_CHUNK_SIZE)
    last_size = len(fixed_chunks[-1]["text"])

    boundary_examples = pick_boundary_examples(handbook, fixed_chunks)
    assert len(boundary_examples) >= 3, "Need three real boundary-cut chunks"
    boundary_examples = boundary_examples[:3]
    assert len({chunk["chunk_id"] for chunk, _ in boundary_examples}) == 3
    boundary_info = []
    for chunk, flags in boundary_examples:
        cut_type, explanation = describe_cut(handbook, chunk, flags)
        boundary_info.append((chunk, cut_type, explanation))

    # ---------------------------------------------------------- task 2
    section_embeddings = embed_texts([chunk["text"] for chunk in section_chunks])
    fixed_embeddings = embed_texts([chunk["text"] for chunk in fixed_chunks])
    assert section_embeddings.shape[1] == EMBED_DIM == 384
    assert fixed_embeddings.shape[1] == EMBED_DIM == 384
    assert section_embeddings.shape == (len(section_chunks), 384)
    assert fixed_embeddings.shape == (len(fixed_chunks), 384)

    # Verify cosine_sim against scikit-learn on at least 20 vector pairs.
    all_vectors = np.vstack([section_embeddings, fixed_embeddings])
    n_vectors = len(all_vectors)
    pair_count = 30
    max_abs_diff = 0.0
    for i in range(pair_count):
        a = all_vectors[i % n_vectors]
        b = all_vectors[(i * 7 + 3) % n_vectors]
        manual = cosine_sim(a, b)
        library = float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])
        max_abs_diff = max(max_abs_diff, abs(manual - library))
    assert pair_count >= 20
    assert max_abs_diff <= 1e-6, f"cosine_sim differs from sklearn by {max_abs_diff}"
    same_vec_diff = abs(cosine_sim(all_vectors[0], all_vectors[0]) - 1.0)
    assert same_vec_diff <= 1e-6
    assert cosine_sim(np.ones(384), np.zeros(384)) == 0.0

    # ---------------------------------------------------------- task 3
    store_entries = []
    for chunk, vector in zip(section_chunks, section_embeddings):
        entry = dict(chunk)
        entry["vector"] = vector
        store_entries.append(entry)
    save_store(store_entries)
    loaded_entries = load_store()
    assert len(loaded_entries) == 12
    assert [entry["chunk_id"] for entry in loaded_entries] == section_ids
    for entry in loaded_entries:
        assert set(entry) >= {"chunk_id", "text", "vector"}
        assert len(entry["vector"]) == 384
        assert entry["text"]

    check_query = "How long does a refund take to reach my bank account?"
    results = retrieve(check_query, k=TOP_K)
    assert len(results) == TOP_K
    assert set(results[0]) == {"chunk_id", "text", "score"}
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["chunk_id"] == "P02"

    # ---------------------------------------------------------- report
    section_rows = [
        [chunk["chunk_id"], chunk["title"], len(chunk["text"])]
        for chunk in section_chunks
    ]
    section_table_md = md_table(
        ["Chunk ID", "Policy title", "Characters"], section_rows
    )
    fixed_stats = (
        f"The fixed-size chunker returns **{len(fixed_chunks)} chunks**: "
        f"{n_full} chunks of {FIXED_CHUNK_SIZE} characters and a last chunk of "
        f"{last_size} characters. Joining all chunks gives the original handbook "
        "text exactly."
    )
    boundary_rows = [
        [
            chunk["chunk_id"],
            f"{chunk['start']}-{chunk['end']}",
            cut_type,
        ]
        for chunk, cut_type, _ in boundary_info
    ]
    boundary_table_md = md_table(
        ["Chunk", "Character range", "How the cut lands"], boundary_rows
    )
    boundary_blocks = []
    for chunk, cut_type, explanation in boundary_info:
        boundary_blocks.append(
            f"**Chunk {chunk['chunk_id']}** (characters {chunk['start']} to "
            f"{chunk['end']}, {cut_type}):\n\n"
            f"```text\n{chunk['text']}\n```\n\n"
            f"What this does to meaning: {explanation}"
        )
    boundary_md = "\n\n".join(boundary_blocks)
    embedding_rows = [
        [
            "Section chunker",
            len(section_chunks),
            f"{section_embeddings.shape[0]} x {section_embeddings.shape[1]}",
            "yes",
        ],
        [
            "Fixed-size chunker (200 chars)",
            len(fixed_chunks),
            f"{fixed_embeddings.shape[0]} x {fixed_embeddings.shape[1]}",
            "yes",
        ],
    ]
    embedding_table_md = md_table(
        ["Chunker", "Chunks", "Embedding matrix", "384 columns asserted"],
        embedding_rows,
    )
    retrieve_rows = [
        [
            rank,
            result["chunk_id"],
            f"{result['score']:.4f}",
            " ".join(result["text"].split())[:90] + "...",
        ]
        for rank, result in enumerate(results, start=1)
    ]
    retrieve_table_md = md_table(
        ["Rank", "Chunk ID", "Cosine score", "Text preview"], retrieve_rows
    )

    step1_md = f"""{STEP1_MARKER}

All code for this step is in `src/rag.py`. The handbook
`data/raw/policies.md` has 12 policy sections, P01 to P12. Chunks are embedded
with the local model `{EMBED_MODEL_NAME}` (reusing `embed_texts` from
`src/text.py`), and embeddings are L2-normalised before storage.

### 1. Chunking

**Section chunker.** `parse_section_chunks(text)` finds each `## Pxx - Title`
heading and makes one chunk from that heading to the next heading. It returns
exactly **12 chunks**, one per policy section, and each chunk carries its
policy ID as `chunk_id` (P01 to P12). The chunk text is the original handbook
text of that section (heading plus body).

{section_table_md}

**Fixed-size chunker.** `fixed_size_chunks(text, size=200)` cuts the whole
handbook text into non-overlapping 200-character pieces. {fixed_stats}

Three real chunks from the fixed-size chunker where a cut lands in the middle
of a word or sentence:

{boundary_table_md}

{boundary_md}

These cuts are why a fixed character window is risky for a policy handbook:
numbers, conditions and words such as 'payment' can sit on a cut line, so one
chunk holds only part of the meaning. Section chunks keep each policy whole.

### 2. Embeddings and cosine similarity

{embedding_table_md}

`cosine_sim(a, b)` in `src/rag.py` is written from the formula:
cosine = (a . b) / (|a| x |b|), where `a . b` is the dot product and `|a|` is
the vector magnitude (L2 norm). If either magnitude is zero, it returns 0.0.

Verification: I compared `cosine_sim` with
`sklearn.metrics.pairwise.cosine_similarity` on **{pair_count} vector pairs**
(the requirement is at least 20). The **largest absolute difference is
{max_abs_diff:.3e}**, which is below the 1e-6 limit. Sanity checks also pass:
the similarity of a vector with itself is 1.0 (difference {same_vec_diff:.3e}),
and a zero vector gives 0.0.

### 3. Store and retrieve

The section-chunk store is saved to
`data/processed/policy_chunks_store.jsonl` as a plain JSON Lines file: one
JSON object per line, 12 lines. Every entry has `chunk_id` (the policy ID),
`policy_id`, `title`, the original `text`, and `vector` (384 numbers). No
vector-database library is used. `load_store()` reads the file back.

`retrieve(query, k=3, store=STORE_PATH)` embeds the query with the same
`{EMBED_MODEL_NAME}` model, scores every stored chunk with `cosine_sim`,
sorts by score in descending order, and returns the top `k` results. Each
result is a dict with `chunk_id`, `text` and `score`.

Example query: "{check_query}"

{retrieve_table_md}

The scores are in descending order and the top result is P02 (Refund
Timelines), which is the correct policy for this question.

Step 2 will add the retrieval evaluation for the 12 labelled questions:
hit@1 and hit@3 for the section chunker, the fixed-size chunker and a keyword
baseline.
"""
    write_step1_report(step1_md)
    print(f"Section chunks: {len(section_chunks)} -> {section_ids}")
    print(f"Fixed-size chunks: {len(fixed_chunks)} ({n_full} x 200 + last {last_size} chars)")
    print("Boundary examples:")
    for chunk, cut_type, _ in boundary_info:
        print(f"  {chunk['chunk_id']} [{chunk['start']}:{chunk['end']}] {cut_type}")
    print(f"Embedding shapes: section={section_embeddings.shape}, fixed={fixed_embeddings.shape}")
    print(f"cosine_sim check: pairs={pair_count}, max_abs_diff={max_abs_diff:.3e}")
    print(f"Store: {STORE_PATH} ({len(loaded_entries)} entries)")
    print(f"retrieve('{check_query}') top-{TOP_K}:")
    for rank, result in enumerate(results, start=1):
        print(f"  {rank}. {result['chunk_id']} score={result['score']:.4f}")
    print("Saved:", REPORT_PATH)

    # Acceptance checks for Step 1.
    assert len(section_chunks) == 12
    assert all(chunk["policy_id"] == chunk["chunk_id"] for chunk in section_chunks)
    assert len(fixed_chunks) == 15
    assert len(boundary_info) == 3
    assert any("mid-word" in cut_type for _, cut_type, _ in boundary_info)
    assert any("mid-sentence" in cut_type for _, cut_type, _ in boundary_info)
    assert max_abs_diff <= 1e-6 and pair_count >= 20
    assert STORE_PATH.exists() and len(loaded_entries) == 12
    assert results[0]["chunk_id"] == "P02"
    assert scores == sorted(scores, reverse=True)
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert STEP1_MARKER in report_text
    print("Step 1 acceptance checks passed.")


if __name__ == "__main__":
    main()
