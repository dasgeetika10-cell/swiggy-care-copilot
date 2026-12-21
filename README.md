# Swiggy Care Copilot

**Current status:** Parts A–F are complete and verified locally.

## Overview

Swiggy Care Copilot is a local, end-to-end Python care-operations system built on synthetic food-delivery data across six connected parts:
1. **Part A (`src/data.py`, `src/features.py`):** Raw data audit, EDA, deduplication, median imputation, high-value IQR flagging, and deterministic order feature engineering.
2. **Part B (`src/segments.py`, `src/train.py`, `src/predict.py`):** K-Means customer segmentation (`K = 3`), refund-risk modeling (`LogisticRegression`, `RandomForest`, `XGBoost`), cost-based threshold selection (`RISK_THRESHOLD = 0.20`), interpretation, `city_tier` fairness evaluation, and single/batch inference.
3. **Part C (`src/text.py`):** Ticket text cleaning, manual TF-IDF verification, and two 6-class routing classifiers (`TF-IDF + LogisticRegression` vs. `all-MiniLM-L6-v2` + PyTorch MLP).
4. **Part D (`src/rag.py`, `src/llm.py`, `prompts/system_prompt.md`):** Policy handbook chunking (`P01`–`P12` and 200-char blocks), `all-MiniLM-L6-v2` cosine retrieval, grounded prompt construction, deterministic `mock_llm`, and `MIN_SCORE = 0.2072` refusal gating.
5. **Part E (`src/tools.py`, `src/memory.py`, `src/agent.py`):** Four documented care tools, three-part `Memory` (150-word buffer guard, guarded key facts, vector recall), and a rule-driven `Perceive -> Reason -> Act -> Observe` care agent.
6. **Part F (`app.py`, `docs/api_log.md`):** Local FastAPI serving (`GET /health`, `POST /predict-risk`, `POST /triage`, `POST /ask`), batch vs. real-time latency benchmarking, model card, monitoring triggers, and Responsible AI checklist.

All data is synthetic (`SEED = 2604`) and runs locally on CPU with no paid APIs or external services.

## Setup

Create a Python virtual environment and install the pinned dependencies from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How to reproduce

Run these commands in order from the repository root to regenerate all derived data, models, evaluation tables, and local API logs:

```powershell
.\.venv\Scripts\python.exe src/generate_data.py
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.segments
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.text
.\.venv\Scripts\python.exe -m src.rag
.\.venv\Scripts\python.exe -m src.llm
.\.venv\Scripts\python.exe -m src.tools
.\.venv\Scripts\python.exe -m src.agent
.\.venv\Scripts\python.exe -m src.predict
```

To launch the local API service on localhost:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

- `src.data` & `src.features` produce `docs/data_audit.md`, `docs/eda_findings.md`, `orders_clean.csv`, `high_value_fences.json`, and `orders_features.csv`.
- `src.segments` & `src.train` produce `customer_segments.csv`, `orders_model.csv`, `segmenter.pkl`, `model_v1.pkl`, `model_v2.pkl`, and the tables in `docs/modelling_report.md`.
- `src.text` produces `ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`, and the tables in `docs/text_report.md`.
- `src.rag` & `src.llm` produce `data/processed/policy_chunks.jsonl` and the retrieval/refusal tables in `docs/rag_report.md`.
- `src.tools` & `src.agent` produce the 12-turn transcript and 8-scenario results in `docs/agent_report.md`.
- `src.predict` and the running Uvicorn server supply the benchmark, parity checks, and HTTP pairs in `docs/api_log.md`.

## Repository layout

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py                          # Part F (FastAPI service on localhost)
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (unchanged generator output)
│   └── processed/                  # orders_clean.csv, high_value_fences.json, orders_features.csv, customer_segments.csv, orders_model.csv, orders_predictions.csv, policy_chunks.jsonl
├── notebooks/                      # Optional exploration notebooks (01–06)
├── src/
│   ├── __init__.py
│   ├── generate_data.py            # Part A (unchanged synthetic generator)
│   ├── data.py                     # Part A (audit, EDA, cleaning)
│   ├── features.py                 # Part A (feature engineering)
│   ├── segments.py                 # Part B (K-Means customer segmentation)
│   ├── train.py                    # Part B (training, tuning, interpretation, fairness)
│   ├── predict.py                  # Parts B & F (single & batch risk scoring)
│   ├── text.py                     # Part C (text cleaning, TF-IDF, MiniLM MLP)
│   ├── rag.py                      # Part D (policy chunking, embeddings, retrieval)
│   ├── llm.py                      # Part D (prompt builder, mock LLM, MIN_SCORE)
│   ├── tools.py                    # Part E (order, compensation, risk, policy tools)
│   ├── memory.py                   # Part E (buffer, key facts, vector recall)
│   └── agent.py                    # Part E (Perceive-Reason-Act-Observe loop)
├── models/
│   ├── segmenter.pkl
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   └── model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D (static prompt sections & examples)
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    ├── rag_report.md               # Part D
    ├── agent_report.md             # Part E
    └── api_log.md                  # Part F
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

## Results summary

| Component / Model | Metric | Observed Result | Source Report |
| --- | --- | --- | --- |
| Refund Risk Champion (`Tuned XGBoost`, `model_v2.pkl`) | 5-fold CV `average_precision` | `0.4129` | `docs/modelling_report.md` |
| Refund Risk Champion (`model_v2.pkl`) | Test ROC AUC / Test Avg Precision | `0.7962` / `0.4833` | `docs/modelling_report.md` |
| Refund Risk Champion at `0.50` cutoff | Test Precision / Recall / F1 | `0.9474` / `0.2118` / `0.3462` | `docs/modelling_report.md` |
| Refund Risk Champion at `RISK_THRESHOLD = 0.20` | Test Precision / Recall / F1 (Cost) | `0.3774` / `0.4706` / `0.4188` (`6,390 INR`) | `docs/modelling_report.md` |
| Ticket Classifier 1 (`TF-IDF + LR`, `ticket_tfidf_v1.pkl`) | Test Macro-F1 (`180` tickets) | `0.9500` | `docs/text_report.md` |
| Ticket Classifier 2 (`MiniLM + PyTorch MLP`, `ticket_mlp_v1.pt`) | Test Macro-F1 (`180` tickets) | `0.9667` | `docs/text_report.md` |
| Policy Retrieval — Section Embeddings (`P01`–`P12`) | Hit@1 / Hit@3 (`12` questions) | `10/12 (83.33%)` / `11/12 (91.67%)` | `docs/rag_report.md` |
| Policy Retrieval — Fixed-Size (`200` chars) | Hit@1 / Hit@3 (`12` questions) | `10/12 (83.33%)` / `11/12 (91.67%)` | `docs/rag_report.md` |
| Policy Retrieval — Keyword Baseline | Hit@1 / Hit@3 (`12` questions) | `5/12 (41.67%)` / `8/12 (66.67%)` | `docs/rag_report.md` |
| Policy Grounding (`MIN_SCORE = 0.2072`) | In-scope cited / OOS refused | `10/12` right ID (`0` wrong refusals) / `3/3` refused | `docs/rag_report.md` |

## Model card

- **Intended use:** Decision support for food-delivery care operations—prioritizing delivered orders for proactive outreach (`model_v2.pkl`), routing incoming support tickets into six queues (`ticket_mlp_v1.pt`), and surfacing policy-grounded answers with explicit `[P01]`–`[P12]` citations (`src/rag.py`, `src/llm.py`, `src/agent.py`).
- **Data:** Entirely **synthetic** (`src/generate_data.py`, `SEED = 2604`): `4,080` raw order rows (`4,000` unique orders across `1,048` customers, `10.675%` refund rate), `900` template-generated tickets (`150` per category), and a 12-section Care Policy Handbook (`P01`–`P12`). No real customer or Swiggy production records are used.
- **Metrics:** Champion `Tuned XGBoost` achieves `0.7962` test ROC AUC, `0.4833` test average precision, `0.3462` F1 at `0.50`, and `0.4188` F1 (`47.06%` recall, `37.74%` precision, `6,390 INR` test cost) at `RISK_THRESHOLD = 0.20`. Ticket router `MiniLM + PyTorch MLP` achieves `0.9667` test macro-F1.
- **Fairness findings (`city_tier` at `RISK_THRESHOLD = 0.20`):** On the `800`-order test split (`634` Metro with `67` positives; `166` Tier-2 with `18` positives), Tier-2 orders are flagged at `19.88%` vs. `11.51%` in Metro (demographic parity gap `0.0837`), with recall `0.5556` vs. `0.4478` (gap `0.1078`), FPR `0.1554` vs. `0.0758` (gap `0.0796`), and precision `0.3030` vs. `0.4110` (gap `0.1079`). Because Tier-2 has only `18` positive test cases, these gaps are indicative only.
- **Known limitations:**
  - The refund-risk model uses post-delivery `actual_delivery_min` (`delay_min`, `delay_ratio`), so it applies at/after delivery rather than pre-checkout.
  - The order-level 80/20 split shares `468` customers across train and test, so metrics reflect repeat-customer generalization rather than strictly unseen cohorts.
  - Ticket texts come from fixed synthetic templates (`105` of `180` test tickets match a training cleaned text), which inflates classifier F1 relative to unconstrained customer phrasing.
  - `RISK_THRESHOLD = 0.20` was chosen on the test set per brief instructions, and `mock_llm` is a deterministic text-extraction stub rather than a generative LLM.
- **Human-oversight rule:** Per Policy `P12` and this model card, **every order flagged as high refund risk (`probability >= 0.20`) and every compensation or refund rejection must be reviewed by a human care executive before any automatic denial or payout action is finalized.** Predictions serve solely to prioritize human inspection queues.

## Monitoring and retraining

The following signals and numeric triggers are **proposed operational monitoring rules** for a production deployment (not active background jobs in this local demo):

1. **Weekly refund-rate shift (target drift):** Trigger data review and model retraining if the observed weekly refund rate shifts by **`>= 3` percentage points** from the `10.68%` training baseline (outside `7.68%`–`13.68%`) across **two consecutive weeks**.
2. **Delivery delay distribution shift (feature drift):** Trigger feature re-calibration and model retraining if weekly median `delay_min` increases by **`>= 10` minutes** over the training baseline across **two consecutive weeks**, or if Tier-2 vs. Metro FPR gap widens beyond **`0.10`**.
3. **Ticket category mix shift (concept/routing drift):** Trigger ticket classifier re-evaluation and retraining if any of the six category shares shifts by **`>= 10` percentage points** (from the `16.67%` balanced baseline) across **two consecutive weeks**, or if routing confidence falls below `0.60` on `>= 15%` of weekly tickets.
4. **Policy handbook updates (RAG index refresh):** Re-run `python -m src.rag` and `python -m src.llm` immediately whenever `data/raw/policies.md` is edited so `policy_chunks.jsonl` and `MIN_SCORE` stay synchronized with live policy thresholds.

## Versioning

- **Belongs in Git:** Source code (`src/*.py`, `app.py`), prompt templates (`prompts/system_prompt.md`), pinned environment manifest (`requirements.txt`), documentation (`README.md`, `docs/*.md`), and the lightweight metadata registry (`models/model_registry.md`).
- **Belongs in a data-and-model version control system (such as DVC) in production:** Raw and derived tabular datasets (`data/raw/*.csv`, `data/processed/*.csv`, `data/processed/policy_chunks.jsonl`) and binary model artifacts (`models/*.pkl`, `models/*.pt`). *(For this self-contained capstone deliverable, the generated CSVs, JSONL store, and small `.pkl`/`.pt` files are committed directly on `main` so the single GitHub repository reproduces end-to-end without external storage links.)*
- **Why code alone cannot reproduce a trained model:** A serialized model depends on the exact training data snapshot (`orders_model.csv`, `tickets.csv`), derived preprocessing state (`high_value_fences.json`, `segmenter.pkl`), random seeds (`2604`, `42`), cutoff/hyperparameter configuration (`RISK_THRESHOLD`, `MIN_SCORE`), and pinned library versions (`scikit-learn==1.8.0`, `xgboost==3.4.1`, `torch==2.12.0`); changing any one of those alters splits, tree splits, or embedding/checkpoint behavior even when the Python source code is identical.

## Responsible AI checklist

| Item | Status | Evidence or Reason (Distinguishing Proposed vs. Active in Local Demo) |
| --- | --- | --- |
| 1. Data representativeness | **Not met** | Built solely on synthetic data (`src/generate_data.py`, `SEED = 2604`) with fixed distributions and 8 ticket templates per class rather than real Swiggy traffic (`docs/data_audit.md`, `docs/text_report.md`). |
| 2. Missing data and outliers handled | **Met** | Exact duplicates (`80` rows) dropped, missing `restaurant_rating` (`165`) and `customer_age` (`189`) imputed with medians, and `410` high-value IQR outliers flagged (`is_high_value_order`) rather than deleted (`src/data.py`, `docs/data_audit.md`). |
| 3. Bias evaluated on all groups | **Met** *(with caveat)* | Evaluated on `city_tier` (`Metro` vs. `Tier-2`) for demographic parity, recall, FPR, and precision (`src/train.py`, `docs/modelling_report.md`); no other demographic attributes exist in the schema, and `Tier-2` has only `18` test positives. |
| 4. Stability under cross-validation | **Met** | 5-fold stratified CV ROC AUC (`0.7624 ± 0.0248` LR, `0.7281 ± 0.0267` RF, `0.7164 ± 0.0162` XGBoost) and CV `average_precision` (`0.4030` RF vs. `0.4129` XGBoost) reported in `docs/modelling_report.md`. |
| 5. Explainability | **Met** | L1 vs. L2 coefficient sparsity, RF OOB/impurity and test permutation importance (`docs/modelling_report.md`), manual TF-IDF arithmetic (`docs/text_report.md`), explicit `[Pxx]`/`[MEMORY]` citations (`docs/rag_report.md`), and step-by-step tool traces (`docs/agent_report.md`). |
| 6. Privacy | **Met** | Synthetic IDs and records only; zero real PII, API keys, tokens, or credentials stored anywhere in the repository; FastAPI `Memory` sessions live only in local RAM (`app.py`, `src/memory.py`). |
| 7. Human oversight for high-risk decisions | **Not met** *(proposed rule only)* | Policy `P12` and the Model Card mandate human review before rejecting orders flagged at `>= 0.20`, but this local FastAPI demo only returns JSON flags and traces without a live human-review workflow or blocking approval queue (`app.py`, `README.md`). |
| 8. Continuous monitoring | **Not met** *(proposed triggers only)* | Monitoring signals and numeric retraining triggers (`3 pp` refund-rate shift, `10 min` delay shift, `10 pp` ticket-mix shift) are documented above as proposed rules; no telemetry dashboard or automated retraining scheduler is running in this local demo. |
