# Model Registry

## Project
Swiggy Care Copilot — Customer Support Decision-Support System

All experiments use synthetic datasets. Metrics below are from the recorded project evaluation runs.

## 1. Refund Risk Prediction

**Target:** `refund_requested`  
**Selected model:** Tuned Logistic Regression  
**Evaluation:** Stratified train/test split, random state 42.

| Metric | Default threshold (0.50) | Cost-sensitive threshold (0.15) |
|---|---:|---:|
| Accuracy | 0.9137 | 0.8313 |
| Precision | 0.9444 | 0.3134 |
| Recall | 0.2000 | 0.4941 |
| F1-score | 0.3301 | 0.3836 |
| ROC-AUC | 0.7919 | 0.7919 |
| PR-AUC | 0.4700 | 0.4700 |

Cost-sensitive evaluation:
- False-positive cost: INR 15.
- False-negative cost: INR 120.
- Selected threshold: 0.15.
- Default test cost: INR 8,175.
- Selected-threshold test cost: INR 6,540.
- Observed test-cost reduction: 20%.

Other tuned models at their selected cost-sensitive thresholds:

| Model | Threshold | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.16 | 0.1883 | 0.6824 | 0.2952 | 0.4429 |
| XGBoost | 0.08 | 0.1894 | 0.7176 | 0.2998 | 0.4635 |

## 2. Customer Segmentation

**Algorithm:** KMeans  
**Selected clusters:** 4  
**Silhouette score:** 0.3095

The selected solution provides four customer groups. The moderate silhouette score indicates useful but not perfectly separated clusters.

## 3. Ticket Classification

### Bag-of-Words + Logistic Regression

| Metric | Test result |
|---|---:|
| Accuracy | 0.9836 |
| Macro Precision | 0.9825 |
| Macro Recall | 0.9830 |
| Macro F1-score | 0.9826 |

### TF-IDF + Logistic Regression

| Metric | Test result |
|---|---:|
| Accuracy | 0.9563 |
| Macro Precision | 0.9606 |
| Macro Recall | 0.9564 |
| Macro F1-score | 0.9575 |

### MiniLM Embeddings + PyTorch MLP

| Metric | Test result |
|---|---:|
| Accuracy | 0.9836 |
| Macro Precision | 0.9830 |
| Macro Recall | 0.9840 |
| Macro F1-score | 0.9834 |

Embedding model: `all-MiniLM-L6-v2` (384 dimensions).  
MLP training: 100 epochs.

## 4. Policy Retrieval (RAG)

| Retrieval approach | Evaluation queries | Correct top-1 | Accuracy |
|---|---:|---:|---:|
| Semantic retrieval | 12 | 12 | 100% |
| Keyword baseline | 12 | 11 | 91.67% |
| Hybrid retrieval | 6 | 6 | 100% |

The hybrid retrieval evaluation used six representative policy queries. Its result should not be interpreted as a direct statistically equivalent comparison with the 12-query evaluations.

## 5. Artifact Inventory

- `baseline_models.joblib`
- `tuned_models.joblib`
- `segmenter.joblib`
- `segment_scaler.joblib`
- `bow_model.joblib`
- `tfidf_model.joblib`
- `mlp_model.pth`
- `mlp_label_encoder.joblib`

## 6. Limitations and Responsible Use

- All datasets are synthetic and do not represent actual Swiggy customer records.
- Refund-risk prediction is a decision-support signal, not an automatic refund rejection.
- The refund-risk model uses post-delivery information, including actual delivery time and restaurant rating. It should not be described as a pre-delivery prediction system.
- The ticket dataset is synthetic and may not represent real-world language diversity.
- High test scores on synthetic data do not establish equivalent performance on production data.
- Human review is important for high-impact customer decisions.
