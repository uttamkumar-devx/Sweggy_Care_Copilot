Goal:
Answer the customer's care question using only the Context section below.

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
