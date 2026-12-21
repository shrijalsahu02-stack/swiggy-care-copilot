# Swiggy Care Copilot

## Overview
An educational customer-care decision-support system built with synthetic data. It combines refund-risk prediction, ticket classification, policy retrieval, an agent with memory, and a local API. The data is synthetic and is not Swiggy production data.

## Setup
Use Python 3.10 or 3.11. Install dependencies with `pip install -r requirements.txt`. In Google Colab, install only missing compatible packages as needed.

## How to reproduce
1. Install dependencies.
2. Run `python src/generate_data.py`.
3. Run the Part A processing script(s).
4. Run segmentation and model training.
5. Run ticket classification.
6. Build and evaluate policy retrieval.
7. Run agent scenarios.
8. Start the API with `uvicorn app:app --host 127.0.0.1 --port 8000`.

## Repository layout
See the folder structure in this repository.

## Versions used
Record the actual Python, NumPy, pandas, scikit-learn, XGBoost and PyTorch versions used in the final run.
