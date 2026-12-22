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

## Part D Step 2 - Retrieval evaluation

The 12 labelled in-scope questions from the brief are stored in
`LABELLED_QUESTIONS` in `src/rag.py`, each with its correct policy ID. Three
methods are scored: semantic retrieval over the 12 section chunks, semantic
retrieval over the fixed-size chunks, and a keyword baseline.

How each method is scored:

- **Section chunker (semantic):** hit if the returned policy ID (chunk ID)
  equals the correct policy ID.
- **Fixed-size chunker (semantic):** hit if a returned fixed chunk overlaps the
  text of the correct policy section (character ranges of the chunk and the
  section intersect), as the brief defines for fixed-size chunks.
- **Keyword baseline:** uses the 12 section chunks. The query and each chunk
  are lowercased, split into words and digits, and scikit-learn's
  `ENGLISH_STOP_WORDS` are removed. A chunk's score is the number of distinct
  query words it contains. Higher score ranks first; ties go to the earlier
  policy in handbook order (P01 first). Hit rules are the same as the section
  chunker.

### Hit@1 and hit@3 (counts out of 12 and percentages)

| Method | hit@1 | hit@1 % | hit@3 | hit@3 % |
| --- | --- | --- | --- | --- |
| Section chunker (semantic, 12 chunks) | 10/12 | 83.33% | 11/12 | 91.67% |
| Fixed-size chunker (semantic, 200 chars) | 10/12 | 83.33% | 11/12 | 91.67% |
| Keyword baseline (section chunks) | 5/12 | 41.67% | 8/12 | 66.67% |

### Top-1 result of each method for every question

| # | Question | Correct | Section chunker top-1 | Fixed-size chunker top-1 | Keyword top-1 |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (miss, 0.4460) | F005 (miss, 0.4105) | P04 (miss, score 2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (hit, 0.5340) | F003 (hit, 0.4818) | P05 (miss, score 1) |
| 3 | They forgot to include my raita | P03 | P03 (hit, 0.3080) | F004 (hit, 0.2740) | P01 (miss, score 0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (hit, 0.2763) | F005 (hit, 0.2488) | P04 (hit, score 1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (hit, 0.5190) | F006 (hit, 0.4708) | P02 (miss, score 2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (hit, 0.5507) | F008 (hit, 0.4994) | P01 (miss, score 1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (hit, 0.4088) | F009 (hit, 0.4781) | P07 (hit, score 3) |
| 8 | Can I use two coupons together? | P08 | P08 (hit, 0.4246) | F010 (hit, 0.3796) | P01 (miss, score 0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (hit, 0.4905) | F011 (hit, 0.3646) | P09 (hit, score 2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (hit, 0.5306) | F013 (hit, 0.4110) | P10 (hit, score 1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (hit, 0.6623) | F008 (miss, 0.4840) | P11 (hit, score 4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (miss, 0.3322) | F015 (hit, 0.3044) | P02 (miss, score 1) |

### Keyword failures and the vocabulary gap

Questions where the keyword baseline has the wrong top-1 (7 of 12). Five of
these are fixed by semantic section retrieval at top-1 (questions
2, 3, 5, 6, 8); for questions 1 and 12 the
semantic section top-1 also misses.

| # | Question | Correct | Keyword top-1 | Semantic section top-1 | Vocabulary gap (one phrase) |
| --- | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (score 2) | P04 (miss) | Question says 'food', 'reached', 'hour', 'wait'; P01 says 'order arrives', 'minutes', 'ETA'. 'food' and 'hour' match P04 (food complaints), so keywords pick P04. |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P05 (score 1) | P02 (hit) | Question says 'money', 'bank account', 'cancelling'; P02 says 'refunds', 'payment method', 'approved'. No content word is shared. |
| 3 | They forgot to include my raita | P03 | P01 (score 0) | P03 (hit) | Question says 'forgot to include', 'raita'; P03 says 'missing or incorrect item'. No word is shared (raita is not in the handbook); all scores are 0, so the tie picks P01. |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P02 (score 2) | P05 (hit) | Question says 'debited', 'UPI', 'went through'; P05 says 'deducted', 'money', 'confirmed'. 'UPI' also appears in P02 (UPI refunds), so P02 wins on count. |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P01 (score 1) | P06 (hit) | Question says 'pay', 'cash', 'rupee', 'order'; P06 says 'paid', 'cash', 'INR', 'orders'. Word forms differ, so 'cash' ties at 1 with three earlier policies that contain 'order'. |
| 8 | Can I use two coupons together? | P08 | P01 (score 0) | P08 (hit) | Question says 'coupons', 'two together'; P08 says 'promo code', 'combinable'. No content word is shared; all scores are 0, so the tie picks P01. |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P02 (score 1) | P03 (miss) | Question says 'solved', 'issue', 'days', 'talk'; P12 says 'ticket', 'unresolved', 'escalated', 'executive'. No content word is shared. |

### Semantic retrieval failures (hit@1)

Section chunker failures (hit@1 = 10/12). Question 1 still has P01 in
the top three, so section hit@3 = 11/12.

| # | Question | Correct | Top-1 | Likely reason |
| --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | The question describes a late order with 'food', 'reached', 'hour' and 'wait', words that also fit P04 food complaints. P04 scores 0.4460 and beats P01, which is still second (hit@3). |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | The question asks who to talk to after three days, but P12 uses 'ticket', 'unresolved', '48 hours', 'escalated' and 'senior care executive'. The embedding does not connect 'issue for three days' to 'unresolved 48 hours', so P12 falls outside the top three. |

Fixed-size chunker failures (hit@1 = 10/12, hit@3 = 11/12):

| # | Question | Correct | Top-1 | Likely reason |
| --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | F005 | F005 covers P04 (food quality), for the same reason as the section miss: 'food' and 'hour' fit P04. P01 is still in the top three through F001. |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | F008 | P11 is split mid-word across F013 ('...Gold members get free delive') and F014 ('ry on orders above 199 INR...'), and F008 (P06 Cash on Delivery, with 'Delivery' and 'orders') scores higher for 'pay delivery fee on small orders'. P11 is not in the fixed top three. |

### Reading the results

Semantic section retrieval has the best hit@1 (10/12) and hit@3
(11/12). The fixed-size chunker ties these counts, but its hits can
come from a boundary chunk that only overlaps a small part of a policy, and
question 11 shows its main weakness: a fixed cut splits P11 mid-word, so the
whole policy is not in one chunk and P11 drops out of the top three. The
keyword baseline has the lowest hit@1 (5/12) because exact word
matching misses synonyms and different word forms ('coupons' vs 'promo code',
'debited' vs 'deducted', 'raita' vs 'missing item').

Step 3 will add `build_prompt`, `prompts/system_prompt.md`, `mock_llm`,
`answer(query)` with `MIN_SCORE`, the hallucination check and the RAG versus
fine-tuning section.
