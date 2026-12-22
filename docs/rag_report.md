# RAG report (Part D)

## Part D Step 1 - Chunking, embeddings, cosine similarity and retrieval

All code for this step is in `src/rag.py`. The handbook
`data/raw/policies.md` has 12 policy sections, P01 to P12. Chunks are embedded
with the local model `all-MiniLM-L6-v2` (reusing `embed_texts` from
`src/text.py`), and embeddings are L2-normalised before storage.

### 1. Chunking

**Section chunker.** `parse_section_chunks(text)` finds each `## Pxx - Title`
heading and makes one chunk from that heading to the next heading. It returns
exactly **12 chunks**, one per policy section, and each chunk carries its
policy ID as `chunk_id` (P01 to P12). The chunk text is the original handbook
text of that section (heading plus body).

| Chunk ID | Policy title | Characters |
| --- | --- | --- |
| P01 | Late Delivery Compensation | 303 |
| P02 | Refund Timelines | 276 |
| P03 | Missing or Wrong Items | 226 |
| P04 | Food Quality Complaints | 258 |
| P05 | Failed Payments with Amount Deducted | 266 |
| P06 | Cash on Delivery Rules | 205 |
| P07 | Order Cancellation | 260 |
| P08 | Promo Codes and Discounts | 205 |
| P09 | Account and Mobile Number Changes | 274 |
| P10 | App Problems | 221 |
| P11 | Gold Membership Benefits | 206 |
| P12 | Escalation | 229 |

**Fixed-size chunker.** `fixed_size_chunks(text, size=200)` cuts the whole
handbook text into non-overlapping 200-character pieces. The fixed-size chunker returns **15 chunks**: 14 chunks of 200 characters and a last chunk of 176 characters. Joining all chunks gives the original handbook text exactly.

Three real chunks from the fixed-size chunker where a cut lands in the middle
of a word or sentence:

| Chunk | Character range | How the cut lands |
| --- | --- | --- |
| F001 | 0-200 | ends mid-sentence |
| F002 | 200-400 | ends mid-word |
| F003 | 400-600 | ends mid-word and begins mid-word |

**Chunk F001** (characters 0 to 200, ends mid-sentence):

```text
# Care Policy Handbook

## P01 - Late Delivery Compensation
When an order arrives 30 minutes or more after the promised ETA, the customer
receives a 50 INR wallet credit. When it arrives 60 minutes or
```

What this does to meaning: Ends in the middle of a sentence: the chunk ends with '... When it arrives 60 minutes or' and the sentence continues in the next chunk. The rule is split across two chunks, so no single chunk states it fully. Retrieval can return half the rule, and a grounded answer may miss a condition or number.

**Chunk F002** (characters 200 to 400, ends mid-word):

```text
 more after the
promised ETA, the credit is 100 INR. Credits are added automatically within 24
hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

What this does to meaning: Ends inside the word 'payment': ends with 'paym', next chunk starts with 'ent'. The word 'payment' is broken into 'paym' and 'ent', so neither piece carries the full word meaning. The embedding model and a keyword matcher see broken text, and an answer built from one chunk can quote half a word.

**Chunk F003** (characters 400 to 600, ends mid-word and begins mid-word):

```text
ent method. Wallet refunds are
instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7
business days. Refund timelines start when the refund is approved, not when the
order was pl
```

What this does to meaning: Ends inside the word 'placed': ends with 'pl', next chunk starts with 'aced'. Begins inside the word 'payment': starts with 'ent', previous chunk ended with 'paym'. The word 'placed' is broken into 'pl' and 'aced', so neither piece carries the full word meaning. The embedding model and a keyword matcher see broken text, and an answer built from one chunk can quote half a word. The chunk starts with the piece 'ent' of 'payment'. The word meaning is split between two chunks, so retrieval and grounded answers can miss it.

These cuts are why a fixed character window is risky for a policy handbook:
numbers, conditions and words such as 'payment' can sit on a cut line, so one
chunk holds only part of the meaning. Section chunks keep each policy whole.

### 2. Embeddings and cosine similarity

| Chunker | Chunks | Embedding matrix | 384 columns asserted |
| --- | --- | --- | --- |
| Section chunker | 12 | 12 x 384 | yes |
| Fixed-size chunker (200 chars) | 15 | 15 x 384 | yes |

`cosine_sim(a, b)` in `src/rag.py` is written from the formula:
cosine = (a . b) / (|a| x |b|), where `a . b` is the dot product and `|a|` is
the vector magnitude (L2 norm). If either magnitude is zero, it returns 0.0.

Verification: I compared `cosine_sim` with
`sklearn.metrics.pairwise.cosine_similarity` on **30 vector pairs**
(the requirement is at least 20). The **largest absolute difference is
8.364e-08**, which is below the 1e-6 limit. Sanity checks also pass:
the similarity of a vector with itself is 1.0 (difference 0.000e+00),
and a zero vector gives 0.0.

### 3. Store and retrieve

The section-chunk store is saved to
`data/processed/policy_chunks_store.jsonl` as a plain JSON Lines file: one
JSON object per line, 12 lines. Every entry has `chunk_id` (the policy ID),
`policy_id`, `title`, the original `text`, and `vector` (384 numbers). No
vector-database library is used. `load_store()` reads the file back.

`retrieve(query, k=3, store=STORE_PATH)` embeds the query with the same
`all-MiniLM-L6-v2` model, scores every stored chunk with `cosine_sim`,
sorts by score in descending order, and returns the top `k` results. Each
result is a dict with `chunk_id`, `text` and `score`.

Example query: "How long does a refund take to reach my bank account?"

| Rank | Chunk ID | Cosine score | Text preview |
| --- | --- | --- | --- |
| 1 | P02 | 0.6341 | ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet ... |
| 2 | P05 | 0.4064 | ## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not co... |
| 3 | P01 | 0.3454 | ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the pro... |

The scores are in descending order and the top result is P02 (Refund
Timelines), which is the correct policy for this question.

Step 2 will add the retrieval evaluation for the 12 labelled questions:
hit@1 and hit@3 for the section chunker, the fixed-size chunker and a keyword
baseline.
