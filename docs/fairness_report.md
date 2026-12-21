
# Fairness Analysis Report

## 1. Objective

The objective of this analysis is to evaluate whether the
refund-risk classification model performs differently
for customers from Metro and Tier-2 cities.

## 2. Model Configuration

- Model: Logistic Regression
- Probability threshold: 0.15
- Evaluation dataset: Test dataset
- Total test customers: 800

## 3. Group-wise Results

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Customers | 634 | 166 |
| Actual refunds | 67 | 18 |
| Predicted refunds | 94 | 40 |
| True positives | 33 | 9 |
| False positives | 61 | 31 |
| False negatives | 34 | 9 |
| True negatives | 506 | 117 |
| Precision | 0.3511 | 0.2250 |
| Recall / TPR | 0.4925 | 0.5000 |
| False Positive Rate | 0.1076 | 0.2095 |
| F1-score | 0.4099 | 0.3103 |
| PR-AUC | 0.4905 | 0.4040 |

## 4. Interpretation

The model demonstrates similar recall across Metro and
Tier-2 groups.

However, the Tier-2 group has a higher false positive
rate and lower precision. This indicates that the model
incorrectly flags more non-refund cases in Tier-2 cities.

The F1-score and PR-AUC are also lower for Tier-2.

## 5. Fairness Concerns

The difference in false positive rates requires further
investigation.

The Tier-2 test group contains only 166 customers and
18 actual refund cases. Therefore, the results should
be interpreted cautiously.

Potential factors to investigate include differences
in customer characteristics, order patterns, delivery
conditions and data representation.

## 6. Conclusion

The fairness evaluation identifies a potential
performance disparity between Metro and Tier-2 groups.

Although recall is similar, Tier-2 customers experience
a higher false positive rate and lower precision.

Further testing with larger and more representative
datasets is recommended before drawing definitive
conclusions about fairness.
