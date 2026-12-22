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
