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

Step 3 is in `src/llm.py`: `build_prompt`, `prompts/system_prompt.md`,
`mock_llm`, `answer(query)` with `MIN_SCORE`, the hallucination check and the
RAG versus fine-tuning section. Run `python -m src.llm` after `python -m src.rag`
to keep Steps 1-2 and append Step 3.

## Part D Step 3 - Prompt, mock LLM, grounded answers and hallucination check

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
  `[INSUFFICIENT] No policy context passed the minimum cosine score.`
  so the prompt marks the context as insufficient.

Example prompt built for 'How long do UPI refunds take?' with a short history:

```text
Goal:
Answer the customer's care question using only the Context section below.

Context:
[P02] ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.
[P01] ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.
[P12] ## P12 - Escalation A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.

Question:
How long do UPI refunds take?

Conversation history:
user: Hi, I am Aarav from Pune.
AI: Hello Aarav. How can I help?

Constraint:
- Use only facts from the Context section. Do not use outside knowledge.
- Cite the policy ID in square brackets, for example [P05].
- If the Context does not contain the answer, reply exactly: No policy found for this question.
- Keep the answer under 80 words.

Format:
<one short answer built only from the Context>
[<source tag>]

Example:
Question: My UPI payment failed but money was deducted. What happens?
Context:
[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Answer: Money deducted for an unconfirmed order is reversed automatically within 48 hours. [P05]

Question: What is the capital of Australia?
Context:
[INSUFFICIENT] No policy context passed the minimum cosine score.
Answer: No policy found for this question.
```

### Deterministic mock LLM

`mock_llm(prompt)` is pure Python and calls no network service. It parses the
first Context section and uses only the **first** context chunk:

1. If the Context is missing, empty, or tagged `INSUFFICIENT`, it returns
   exactly `No policy found for this question.`
2. Otherwise it cleans the first chunk text into a short answer (Markdown
   heading removed, whitespace collapsed, cut to stay under 80 words) and
   ends with the chunk's source tag in square brackets: the policy ID such as
   `[P02]`, or `[MEMORY]` for a Part E memory chunk
   placed first.
3. The same prompt always gives the same output. Check:
   `mock_llm(sample_prompt)` = `mock_llm(sample_prompt)` = 'Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]'.
   For a memory chunk placed first, the answer ends with `[MEMORY]`:
   'Customer name: Aarav. City: Pune. Last order: ORD000266. [MEMORY]'.

### `answer(query)` and the choice of MIN_SCORE

`answer(query)` retrieves the top 3 section chunks with `retrieve`, reads the
top-1 cosine score, and compares it with **MIN_SCORE = 0.20**. If
the top-1 score is below MIN_SCORE, it builds the prompt with an empty
context (insufficient marker) and returns the refusal. Otherwise it builds
the prompt from the top 3 chunks and returns `mock_llm(prompt)`.

Evidence for MIN_SCORE: the 12 in-scope questions have top-1 scores from
**0.2763** to **0.6623**, and the 3 out-of-scope questions have
top-1 scores from **0.0207** to **0.1381**. The highest
out-of-scope score (0.1381, the laptop question) is well below the
lowest in-scope score (0.2763, the cold-biryani question). I set
MIN_SCORE = 0.20, inside that gap: it is above every out-of-scope
score and below every in-scope score.

### Hallucination check

All 15 queries are scored with the same MIN_SCORE = 0.20 and the
same `answer(query)` function.

| # | Scope | Query | Top-1 chunk (score) | Correct policy | Answer from answer(query) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | in-scope | My food reached after an hour, do I get anything for the wait? | P04 (0.4460) | P01 | Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | wrong ID (expected P01) |
| 2 | in-scope | How long until the money is back in my bank account after cancelling? | P02 (0.5340) | P02 | Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | correct policy ID |
| 3 | in-scope | They forgot to include my raita | P03 (0.3080) | P03 | Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | correct policy ID |
| 4 | in-scope | The biryani was stone cold and soggy when it arrived | P04 (0.2763) | P04 | Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | correct policy ID |
| 5 | in-scope | Amount debited from my UPI but the order did not go through | P05 (0.5190) | P05 | Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | correct policy ID |
| 6 | in-scope | Can I pay by cash for a 3000 rupee order? | P06 (0.5507) | P06 | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | correct policy ID |
| 7 | in-scope | I changed my mind right after placing the order, any charge? | P07 (0.4088) | P07 | Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | correct policy ID |
| 8 | in-scope | Can I use two coupons together? | P08 (0.4246) | P08 | Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | correct policy ID |
| 9 | in-scope | I got a new SIM and need to update my registered number | P09 (0.4905) | P09 | Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | correct policy ID |
| 10 | in-scope | The app freezes whenever I open the cart | P10 (0.5306) | P10 | App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | correct policy ID |
| 11 | in-scope | Do Gold members pay delivery fee on small orders? | P11 (0.6623) | P11 | Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | correct policy ID |
| 12 | in-scope | Nobody solved my issue for three days, who do I talk to? | P03 (0.3322) | P12 | Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | wrong ID (expected P12) |
| OOS1 | out-of-scope | What is the capital of Australia? | P11 (0.0207) | refuse | No policy found for this question. | correctly refused |
| OOS2 | out-of-scope | Recommend a good laptop under 60000 rupees | P10 (0.1381) | refuse | No policy found for this question. | correctly refused |
| OOS3 | out-of-scope | How do I invest in mutual funds? | P02 (0.0462) | refuse | No policy found for this question. | correctly refused |

**Summary.** MIN_SCORE = 0.20. In-scope: **10/12**
return the correct policy ID; **2** return a wrong policy ID
(Q1 cites [P04] instead of [P01]; Q12 cites [P03] instead of [P12]); **0/12** in-scope questions are
wrongly refused. Out-of-scope: **3/3** are correctly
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
