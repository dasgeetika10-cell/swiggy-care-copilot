# Swiggy Care Copilot

**Current status:** Part A (repository setup, raw data generation, audit/EDA, cleaning, and feature engineering) is complete; Parts B–F are planned.

## Overview

Swiggy Care Copilot is a local Python system built on synthetic food-delivery care data. Currently Part A is implemented (raw generation, data audit, EDA, cleaning, and feature engineering); Parts B–F are planned to:
1. Flag delivered orders with high refund risk (`Part B`),
2. Route incoming customer care tickets into six operational categories (`Part C`),
3. Retrieve and quote the exact policy section from the care policy handbook using a deterministic mock LLM (`Part D`),
4. Combine order tools, policy retrieval, and bounded session memory in a single agent (`Part E`), and
5. Serve predictions, ticket triage, and grounded policy Q&A over a local FastAPI service (`Part F`).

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
```

(Additional commands for Parts B–F will be appended as each Part is implemented.)

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                          # Part A health scaffold (Part F API planned)
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md
│   └── processed/                  # orders_clean.csv, high_value_fences.json, orders_features.csv
├── notebooks/                      # Part A exploration notebooks (01–03, optional)
├── src/
│   ├── __init__.py
│   ├── generate_data.py            # Part A (unchanged generator)
│   ├── data.py                     # Part A (audit, EDA, cleaning)
│   ├── features.py                 # Part A (feature engineering)
│   ├── segments.py                 # Part B (planned)
│   ├── train.py                    # Part B (planned)
│   ├── predict.py                  # Parts B & F (planned)
│   ├── text.py                     # Part C (planned)
│   ├── rag.py                      # Part D (planned)
│   ├── llm.py                      # Part D (planned)
│   ├── tools.py                    # Part E (planned)
│   ├── memory.py                   # Part E (planned)
│   └── agent.py                    # Part E (planned)
├── models/                         # Parts B & C artifacts (planned)
├── prompts/                        # Part D system_prompt.md (planned)
└── docs/
    ├── data_audit.md               # Part A
    └── eda_findings.md             # Part A (Parts B–F reports planned)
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
