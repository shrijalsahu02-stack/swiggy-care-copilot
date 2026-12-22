# Swiggy Care Copilot
### AI-Powered Customer Support Decision-Support System

An end-to-end AIML portfolio project combining Machine Learning, NLP, RAG, AI agents, conversation memory and FastAPI.

> Educational portfolio project using synthetic data. This is not actual Swiggy production data.

## Project Overview

Swiggy Care Copilot demonstrates AI-assisted customer support through:
- Refund-risk prediction.
- Customer-support ticket classification.
- Customer segmentation using KMeans.
- Policy retrieval using semantic and hybrid search.
- Agent-based tool execution and conversation memory.
- REST API integration using FastAPI.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data | Pandas, NumPy |
| Machine Learning | Scikit-learn, Logistic Regression, Random Forest, XGBoost |
| NLP | Bag-of-Words, TF-IDF |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Deep Learning | PyTorch, MLP |
| Clustering | KMeans |
| RAG | Semantic search, cosine similarity, hybrid retrieval |
| Agent | Tool routing and conversation memory |
| API | FastAPI, Uvicorn |

## Project Architecture

```text
Synthetic Customer Data
        |
Data Cleaning and Feature Engineering
        |
Machine Learning and NLP Models
        |
Policy Knowledge Base and RAG
        |
Customer Support Agent
        |
Order Details / Compensation / Refund Risk / Policy Search
        |
Conversation Memory
        |
FastAPI
```

## Model Evaluation Results

All results below are from recorded synthetic-data experiments.

### Refund Risk Prediction

Selected model: Tuned Logistic Regression.

| Metric | Threshold 0.50 | Threshold 0.15 |
|---|---:|---:|
| Accuracy | 0.9137 | 0.8313 |
| Precision | 0.9444 | 0.3134 |
| Recall | 0.2000 | 0.4941 |
| F1-score | 0.3301 | 0.3836 |
| ROC-AUC | 0.7919 | 0.7919 |
| PR-AUC | 0.4700 | 0.4700 |

Cost-sensitive evaluation reduced observed test cost from INR 8,175 to INR 6,540 (20%) under the configured cost assumptions.

### Ticket Classification

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Bag-of-Words + Logistic Regression | 0.9836 | 0.9826 |
| TF-IDF + Logistic Regression | 0.9563 | 0.9575 |
| MiniLM + PyTorch MLP | 0.9836 | 0.9834 |

### Customer Segmentation

- Algorithm: KMeans
- Selected clusters: 4
- Silhouette score: 0.3095

### Policy Retrieval

| Method | Correct top-1 |
|---|---:|
| Semantic retrieval | 12/12 |
| Keyword baseline | 11/12 |
| Hybrid retrieval | 6/6 |

The hybrid retrieval evaluation used a separate six-query test set.

## API Endpoints

Start the API from the project root:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Check service health |
| POST | /predict-risk | Predict refund risk |
| POST | /triage | Classify a support ticket |
| POST | /ask | Submit a query to the agent |

Example request for refund risk:

```json
{ "order_id": "ORD001627" }
```

## Repository Structure

```text
swiggy-care-copilot/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- raw/
|   |-- processed/
|-- docs/
|   |-- data_audit.md
|   |-- eda_findings.md
|   |-- modelling_report.md
|   |-- fairness_report.md
|   |-- text_report.md
|   |-- rag_report.md
|   |-- agent_report.md
|   |-- api_log.md
|-- models/
|   |-- model_registry.md
|-- prompts/
|   |-- system_prompt.md
|-- src/
|   |-- data.py
|   |-- features.py
|   |-- segments.py
|   |-- train.py
|   |-- tune.py
|   |-- text.py
|   |-- rag.py
|   |-- tools.py
|   |-- agent.py
|   |-- memory.py
|   |-- classify_ticket.py
```

## Installation

Recommended Python versions for the pinned dependencies: Python 3.10 or 3.11.

```bash
git clone https://github.com/shrijalsahu02-stack/swiggy-care-copilot.git
cd swiggy-care-copilot
pip install -r requirements.txt
```

## Responsible AI and Limitations

- All datasets are synthetic and do not represent real Swiggy customer records.
- Synthetic test performance does not establish real-world performance.
- Refund-risk predictions are decision-support signals, not automatic refund decisions.
- The risk model uses post-delivery information; it is not a pre-delivery prediction model.
- Project policies are illustrative.
- Human review is recommended for high-impact refund decisions.
- Real deployment requires privacy, security, bias and robustness validation.

## Future Improvements

- Evaluate on representative, consented real-world data.
- Explore multi-label ticket classification.
- Improve retrieval and policy-grounded response generation.
- Add privacy-controlled persistent memory.
- Add automated tests, authentication and monitoring.

## Project Status

Parts A-F implemented as an educational end-to-end portfolio prototype.

**GitHub Repository:** https://github.com/shrijalsahu02-stack/swiggy-care-copilot
