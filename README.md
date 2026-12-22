# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an offline, free-to-run care assistant for a food-delivery
operation. It uses synthetic order and ticket data to:

- audit and clean orders, and build a feature table (Part A);
- group customers into segments and predict refund risk (Part B);
- clean ticket text and route each ticket to a category (Part C);
- retrieve and quote the right care policy for a question (Part D);
- run a tool-using care agent with a token-budget memory (Part E);
- serve the system through a local FastAPI service (Part F).

All money values are in INR. All data is synthetic and no real customer data is used.
No paid API, cloud service, or external LLM is needed. The "LLM" is a deterministic
plain-Python `mock_llm` function, and the only model download is the free
`all-MiniLM-L6-v2` sentence-embedding model from Hugging Face, cached locally.

## Setup

Use Python 3.11 (tested with 3.11.9) on Windows, macOS, or Linux.

```bash
python -m venv .venv
```

Windows (Git Bash):

```bash
source .venv/Scripts/activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install the pinned packages:

```bash
pip install -r requirements.txt
```

## How to reproduce

Run these commands from the repository root, in this order. Each step writes the
files named in the comments.

```bash
python src/generate_data.py        # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data                 # docs/data_audit.md, docs/eda_findings.md, data/processed/orders_clean.csv
python -m src.features             # data/processed/orders_features.csv
python -m src.segments             # data/processed/customer_segments.csv, orders_model.csv, models/segmenter.pkl
python -m src.train                # models/model_v1.pkl, models/model_v2.pkl, docs/modelling_report.md
python -m src.text                 # models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, docs/text_report.md
python -m src.rag                  # policy chunk store, docs/rag_report.md (Steps 1-2)
python -m src.llm                  # grounded prompt checks, docs/rag_report.md (Step 3)
python -m src.tools                # agent tools checks, docs/agent_report.md (Step 1)
python -m src.memory               # memory unit checks (buffer, key facts, recall, 150-word guard)
python -m src.agent                # agent loop, 12-turn session and 8 scenarios, docs/agent_report.md (Steps 2-3)
python -m src.predict              # batch vs real-time agreement + timing checks (Part F)
uvicorn app:app --host 127.0.0.1 --port 8000   # local API (docs at /docs)
```

Raw files under `data/raw/` are written only by `src/generate_data.py` with seed 2604.
Never edit them by hand. All cleaning writes new files to `data/processed/`.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── app.py                      # FastAPI service (Part F)
├── data/
│   ├── raw/                    # generated orders.csv, tickets.csv, policies.md
│   └── processed/              # cleaned and feature tables
├── notebooks/                  # optional exploration
├── src/
│   ├── generate_data.py        # synthetic data generator (unchanged)
│   ├── data.py                 # reading, audit, cleaning
│   ├── features.py             # feature engineering
│   ├── segments.py             # customer segmentation
│   ├── train.py                # refund-risk models
│   ├── predict.py              # model loading and prediction
│   ├── text.py                 # ticket text cleaning and classifier
│   ├── rag.py                  # policy retrieval
│   ├── llm.py                  # deterministic mock LLM and prompt builder
│   ├── tools.py                # agent tools
│   ├── memory.py               # conversation memory
│   └── agent.py                # care agent loop
├── models/                     # saved models and model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used

| Item | Version |
| --- | --- |
| OS | Windows 11 |
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| NLTK | 3.10.4 |
| joblib | 1.6.0 |
| PyTorch (CPU) | 2.16.0 |
| sentence-transformers | 6.3.0 |
| FastAPI | 0.168.3 |
| uvicorn | 0.58.0 |
| pydantic | 2.14.4 |
| httpx | 0.29.0 |

The brief's reference generator run used NumPy 2.5.5 and pandas 3.1.1. With the
versions above, the generated raw files have the same shapes and counts as the
brief: orders 4,080 rows x 21 columns (4,000 unique, 1,048 customers, 80 exact
duplicates), tickets 900 rows (150 per category), policies.md 12 sections.

## Results summary

All numbers below are copied from the reports in `docs/`.

| Part | Model / method | Metric | Result | Source |
| --- | --- | --- | --- | --- |
| B | Champion: XGBoost (tuned) | Test ROC AUC | 0.7862 | `docs/modelling_report.md`, Part B Step 2 |
| B | Champion (threshold 0.50) | Test precision / recall / F1 | 1.0000 / 0.2118 / 0.3495 | `docs/modelling_report.md`, Part B Step 2 |
| B | Champion | 5-fold CV ROC AUC | 0.7713 | `docs/modelling_report.md`, Part B Step 2 |
| B | Champion at `RISK_THRESHOLD = 0.2` | Test precision / recall / F1 | 0.3670 / 0.4706 / 0.4124 | `docs/modelling_report.md`, Part B Step 2 |
| B | Champion at `RISK_THRESHOLD = 0.2` | Total test cost | INR 6,435 (69 FP x 15 + 45 FN x 120) | `docs/modelling_report.md`, Part B Step 2 |
| C | Classifier 1: TF-IDF + logistic regression | Test macro-F1 | 0.9500 | `docs/text_report.md`, Part C Step 1 |
| C | Classifier 2: sentence embeddings + PyTorch network | Test macro-F1 | 0.9667 | `docs/text_report.md`, Part C Step 2 |
| D | Section chunker (semantic retrieval) | hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) | `docs/rag_report.md`, Part D Step 2 |
| D | Fixed-size chunker (semantic, 200 chars) | hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) | `docs/rag_report.md`, Part D Step 2 |
| D | Keyword baseline | hit@1 / hit@3 | 5/12 (41.67%) / 8/12 (66.67%) | `docs/rag_report.md`, Part D Step 2 |

## Model card

### Intended use

This is a local, offline care assistant for a synthetic food-delivery operation.
It scores one order's refund risk (model v2), routes a ticket to one of six
categories (`ticket_mlp_v1`), answers policy questions from the care handbook
with a policy citation, and runs a tool-using agent that reads order details and
policy text. It is a learning project. It is not approved for real customer
decisions on Swiggy or any real platform, and it must run only on localhost.

### Data

All data is **synthetic**. `src/generate_data.py` (seed 2604, unchanged) writes:
4,080 raw order rows x 21 columns (80 exact duplicates, leaving 4,000 unique
orders), 1,048 customers, 900 tickets (150 per category), and a policy handbook
with 12 sections. No real customer information is used.

### Metrics

| Component | Key metrics |
| --- | --- |
| Refund-risk champion (XGBoost, tuned), threshold 0.50 | Test ROC AUC 0.7862; precision 1.0000; recall 0.2118; F1 0.3495; 5-fold CV ROC AUC 0.7713 |
| Champion at `RISK_THRESHOLD = 0.2` | Test precision 0.3670; recall 0.4706; F1 0.4124; total cost INR 6,435 (lowest of the four thresholds tested) |
| Ticket classifier 2 (embeddings + MLP) | Test macro-F1 0.9667; accuracy 0.9667 (classifier 1: macro-F1 0.9500) |
| Policy retrieval (section chunker) | hit@1 10/12 (83.33%); hit@3 11/12 (91.67%) |

### Fairness findings from Part B

The champion is checked on the 800-order test set at `RISK_THRESHOLD = 0.2` for
the two `city_tier` groups (`docs/modelling_report.md`, Part B Step 3):

| city_tier | Test orders | Positive orders | Share predicted risky | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1215 | 0.4478 | 0.3896 |
| Tier-2 | 166 | 18 | 0.1928 | 0.5556 | 0.3125 |

Demographic parity gap (share predicted risky): **0.0713**. Recall gap:
**0.1078**. Precision gap: **0.0771**. The report calls all three gaps
borderline and acceptable only as indicative results because Tier-2 has only
18 positive test orders. A mitigation is to collect more Tier-2 refund examples
and give the `city_tier` group a higher sample weight during training, then
re-measure gaps on a larger test set.

### Known limitations

- The data is synthetic, so the model learns the generator's patterns, not real
  delivery behaviour.
- Refunds are rare: 427 of 4,000 orders (10.675%), and only 85 positives are in
  the 800-order test set, so recall estimate is noisy.
- Tier-2 fairness results rest on 18 positive test orders only.
- The untuned random forest (gap 0.2630) and XGBoost (gap 0.2844) show
  overfitting; the tuned champion was chosen by cross-validation, not test
  score.
- `RISK_THRESHOLD = 0.2` was chosen using test-set labels and costs, the one
  test-set exception allowed for Part B; it is not a guarantee of the same
  cost on new orders.
- Policy retrieval misses 2 of 12 questions at top-1 (questions 1 and 12); the
  agent refuses below `MIN_SCORE = 0.20` and can miss a valid but weakly worded
  question.
- The ticket classifier makes 11 wrong test predictions, mostly on tickets
  with two complaints joined by "also".
- `mock_llm` is a deterministic paragraph picker, not a language model: it
  quotes the top chunk and cites its tag, but it does not paraphrase.
- The API keeps sessions in memory only. Restarting the server clears all
  `Memory` objects.

### Human-oversight rule

Orders flagged as high refund risk (`risk_flag = true`, probability >= 0.2)
must be reviewed by a human care executive before any automatic rejection.
This rule is in policy P12 (`data/raw/policies.md`) and is stated in
`docs/modelling_report.md` (Part B Step 2). The agent's tools are read-only:
no tool approves or rejects a refund, and no tool changes an order. Any decision
that rejects a refund, changes an account, or applies an exception goes to a
person. The `/ask` response keeps the full trace so a reviewer can see the
rule, thought and tool output behind each answer.

## Monitoring and retraining

Baselines come from the current reports and the 4,000 cleaned orders.

| # | Signal | Baseline | Retrain / review trigger |
| --- | --- | --- | --- |
| 1 | Refund rate | 10.675% (427 of 4,000 orders; test set 10.625%) | Weekly refund rate moves by more than 2 percentage points (below 8.675% or above 12.675%) for two consecutive weeks: retrain the risk model on the new labelled window and re-check the cost threshold. |
| 2 | Delivery delay distribution | Mean delay (actual minus promised) 14.412 minutes | Weekly mean delay moves by 5 minutes or more from 14.412 minutes for two consecutive weeks: retrain and re-evaluate the cost threshold, because `delay_min` and `delay_ratio` are top features. |
| 3 | Ticket category mix | 150 of 900 tickets per category (16.67% each) | Any category share moves by more than 5 percentage points over a month, or macro-F1 on a fresh labelled sample drops below 0.85 (the brief target): retrain `ticket_mlp_v1` and re-check the classifier comparison. |
| 4 | Share of orders flagged risky at threshold 0.2 | 13.6% (109 of 800 test orders: 69 false positives + 40 true positives) | Flagged share stays above 20% or below 8% for two weeks: re-check calibration and re-run the threshold cost table before changing the threshold. |
| 5 | Policy retrieval refusal / OOD score | In-scope top-1 scores 0.2763 to 0.6623; out-of-scope top-1 scores 0.0207 to 0.1381; `MIN_SCORE = 0.20` | An out-of-scope question scores 0.20 or more, or refusal on in-scope questions rises by 10 percentage points: re-index the handbook or re-tune `MIN_SCORE`. |

## Versioning

For this teaching repository the brief requires all work (code, data, models,
reports, logs) to be on `main`, so the small raw files and model binaries are
committed to Git. In a production setup the split would be:

| Store | Artefacts | Why |
| --- | --- | --- |
| Git | `app.py`, `src/`, `tools/`, `prompts/system_prompt.md`, `requirements.txt`, `README.md`, `docs/*.md`, `models/model_registry.md`, `.gitignore`, and the small raw text files in `data/raw/` | Text files that change line by line. Git gives review, blame and rollback for code and reports. |
| Data and model version control (for example DVC) | Large or changing data files (`data/processed/orders_clean.csv`, `orders_features.csv`, `orders_model.csv`, `customer_segments.csv`, `policy_chunks_store.jsonl`) and trained binaries (`models/model_v1.pkl`, `model_v2.pkl`, `segmenter.pkl`, `ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`) | Git stores every full copy of a binary, which bloats the repository. DVC keeps a small hash file in Git and stores the file in remote storage, so each data and model version is linked to a commit. |

A model trained on one data version cannot be reproduced from code alone.
The code fixes the logic and the seeds, but the fitted weights also depend on
the exact rows, labels and split that were used. If the data changes (new
orders, corrected labels, a different cleaning rule), the split, the segment
centres, the features and the learned weights change even when the code is
identical. Each model file therefore needs the data version hash and the code
commit: `models/model_registry.md` records the metadata, and DVC hashes would
record the exact data version.

## Responsible AI checklist

| # | Item | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Data representativeness | met | `data/raw/` generated by `src/generate_data.py` (seed 2604): 4,000 unique orders, 1,048 customers, 10 cities, 2 city tiers, 6 cuisines, 6 ticket categories with 150 tickets each, 12 policy sections; audit in `docs/data_audit.md`. Limitation: all data is synthetic and not real Swiggy data (see Overview and Model card). |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md` cleaning decisions: 80 exact duplicates removed; 195 missing `customer_age` filled with median 41.0; 169 missing `restaurant_rating` filled with median 4.1; IQR outliers listed in `docs/eda_findings.md` and extreme order values flagged with `is_high_value_order` (410 of 4,000), not deleted. |
| 3 | Bias evaluated on all groups | met | Fairness table for both `city_tier` groups (Metro and Tier-2) at `RISK_THRESHOLD = 0.2` in Part B Step 3 of `docs/modelling_report.md`; all three gaps reported; small Tier-2 sample (18 positives) stated as a limitation. `city_tier` is the only group attribute in the data. |
| 4 | Stability under cross-validation | met | 5-fold stratified CV table, mean and std (0.0215 to 0.0254), and training-CV gap table in Part B Step 2 of `docs/modelling_report.md`; overfitting of untuned forest and XGBoost is reported, not hidden. |
| 5 | Explainability | met | L1/L2 zero coefficients and random-forest impurity plus permutation importance in Part B Step 3 of `docs/modelling_report.md`; wrong-ticket causes in `docs/text_report.md`; policy citations in answers and full agent trace (rule, thought, tool output) in `docs/agent_report.md` and `/ask`. |
| 6 | Privacy | met | No real customer data: all data is synthetic (`README.md` Overview, `src/generate_data.py`). The service runs on localhost only; the only download is the free local `all-MiniLM-L6-v2` model. No phone, address or payment details are requested; `/ask` session memory lives only in process memory and is not written to disk. |
| 7 | Human oversight for high-risk decisions | met | High-risk orders (`risk_flag = true`) are reviewed by a human before any automatic rejection (`docs/modelling_report.md` Part B Step 2; policy P12 in `data/raw/policies.md`). Agent tools are read-only and never approve or reject a refund (`docs/agent_report.md` Part E Step 1; `src/tools.py`). |
| 8 | Continuous monitoring | met | `Monitoring and retraining` section above: five signals with baseline values and concrete retraining or review triggers, covering refund rate, delay distribution, ticket mix, flagged share and retrieval scores. |
