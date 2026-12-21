# Part C: NLP and Ticket Classification Report

## 1. Objective

The objective of Part C is to develop an NLP-based customer-support ticket classification system that automatically categorizes customer complaints into six categories.

## 2. Dataset Overview

- Total ticket records: 900
- Training records: 717
- Testing records: 183
- Number of categories: 6
- Categories: refund_status, wrong_or_missing_item, payment_failure, late_delivery, app_or_account, food_quality.

Text preprocessing included lowercasing, removing URLs and identifiers, removing punctuation and normalizing whitespace.

## 3. Models Implemented

Three classification approaches were implemented:

1. Bag-of-Words with Logistic Regression.
2. TF-IDF with Logistic Regression.
3. all-MiniLM-L6-v2 sentence embeddings with a PyTorch Multi-Layer Perceptron.

Manual TF-IDF calculations were also implemented.

## 4. Model Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Bag-of-Words | 98.36% | 98.25% | 98.30% | 98.26% |
| TF-IDF | 95.63% | 96.06% | 95.64% | 95.75% |
| MiniLM + MLP | 98.36% | 98.30% | 98.40% | 98.34% |

MiniLM + MLP achieved the highest macro F1-score of 98.34%, narrowly outperforming Bag-of-Words.

## 5. Error Analysis

The MiniLM + MLP model correctly classified 180 of 183 test tickets.

- Correct predictions: 180
- Incorrect predictions: 3
- Test accuracy: 98.36%

The three misclassifications involved complaints containing multiple issues, including delivery delays and application or account problems.

This illustrates a limitation of single-label classification: a ticket containing multiple issues must still receive only one predicted category.

## 6. Reusable Ticket Classification

A reusable TicketClassifier class was implemented in `src/classify_ticket.py`.

Its `classify_ticket()` method accepts a new customer complaint and returns the ticket text, predicted category and confidence score.

Six additional example messages were tested. All six were classified into their expected categories:

| Expected category | Result |
|---|---|
| late_delivery | Correct |
| wrong_or_missing_item | Correct |
| payment_failure | Correct |
| app_or_account | Correct |
| food_quality | Correct |
| refund_status | Correct |

The reported confidence scores ranged from 99.74% to 100%.

These six examples are functional tests, not an independent performance evaluation. Confidence scores are not guarantees of correctness.

## 7. Limitations

- The dataset is synthetic and may not represent real customer complaints.
- The dataset has a limited number of examples.
- Single-label classification cannot fully represent multi-issue complaints.
- High test performance needs validation on larger, independently collected datasets.
- Confidence calibration should be evaluated before using scores for automated decisions.

## 8. Conclusion

Part C successfully implemented an NLP-based customer-support ticket classification pipeline using Bag-of-Words, TF-IDF, sentence embeddings and a PyTorch MLP.

MiniLM + MLP achieved a macro F1-score of 98.34% on the held-out test dataset. The reusable classifier also correctly classified all six additional example messages.

This component provides the ticket-triage capability required for the Swiggy Care Copilot project.
