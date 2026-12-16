# Swiggy Care Copilot

**Current status:** Parts A–D are complete; Parts E–F are planned.

## Overview

Swiggy Care Copilot is a local Python system built on synthetic food-delivery care data. Currently Parts A–D are implemented (raw generation, audit/EDA, cleaning, feature engineering, customer segmentation, refund-risk modelling/inference, ticket classification, and grounded policy RAG); Parts E–F are planned to:
1. Combine order tools, policy retrieval, and bounded session memory in a single agent (`Part E`), and
2. Serve predictions, ticket triage, and grounded policy Q&A over a local FastAPI service (`Part F`).

All data is synthetic and runs entirely locally on CPU with no paid APIs or external services.

## Setup

Create and activate a virtual environment, then install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How to reproduce

Run the commands below in order from the repository root:

```powershell
.\.venv\Scripts\python.exe src/generate_data.py
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.segments
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict
.\.venv\Scripts\python.exe -m src.text
.\.venv\Scripts\python.exe -m src.rag
.\.venv\Scripts\python.exe -m src.llm
```

(Additional commands for Parts E–F will be appended as each Part is implemented.)

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                          # Part A health scaffold (Part F API planned)
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md
│   └── processed/                  # orders_clean.csv, high_value_fences.json, orders_features.csv, customer_segments.csv, orders_model.csv, orders_predictions.csv, policy_chunks.jsonl
├── notebooks/                      # Exploration notebooks (01–05: Part A & Part B, optional)
├── src/
│   ├── __init__.py
│   ├── generate_data.py            # Part A (unchanged generator)
│   ├── data.py                     # Part A (audit, EDA, cleaning)
│   ├── features.py                 # Part A (feature engineering)
│   ├── segments.py                 # Part B (customer segmentation)
│   ├── train.py                    # Part B (training, tuning, evaluation)
│   ├── predict.py                  # Parts B & F (single & batch scoring)
│   ├── text.py                     # Part C (text cleaning, TF-IDF, MiniLM MLP)
│   ├── rag.py                      # Part D (policy chunking, embeddings, retrieval)
│   ├── llm.py                      # Part D (prompt builder, mock LLM, MIN_SCORE)
│   ├── tools.py                    # Part E (planned)
│   ├── memory.py                   # Part E (planned)
│   └── agent.py                    # Part E (planned)
├── models/                         # segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D (static prompt sections & examples)
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    └── rag_report.md               # Part D (Parts E–F reports planned)
```

## Versions used

| Component | Version |
| --- | --- |
| Python | 3.13.7 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| scikit-learn | 1.8.0 |
| xgboost | 3.4.1 |
| joblib | 1.5.3 |
| nltk | 3.9.2 |
| torch | 2.12.0+cpu |
| sentence-transformers | 5.5.0 |
| fastapi | 0.128.5 |
| pydantic | 2.13.4 |
| uvicorn | 0.40.0 |
