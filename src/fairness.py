
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from src.train import prepare_data


def run_fairness_analysis():

    project_dir = os.getcwd()

    X_train, X_test, y_train, y_test = prepare_data(project_dir)

    tuned_models = joblib.load("models/tuned_models.joblib")

    # Logistic Regression is the current selected candidate
    model = tuned_models["Logistic Regression"]

    # Selected using training out-of-fold predictions
    threshold = 0.15

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Ensure consistent indexing
    X_test = X_test.reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    results = []

    groups = {
        "Metro": "city_tier_Metro",
        "Tier-2": "city_tier_Tier-2"
    }

    for group_name, column in groups.items():

        if column not in X_test.columns:
            raise ValueError(f"Missing expected feature: {column}")

        mask = X_test[column] == 1

        actual = y_test[mask]
        predicted = predictions[mask.to_numpy()]
        probability = probabilities[mask.to_numpy()]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            actual, predicted, zero_division=0
        )

        recall = recall_score(
            actual, predicted, zero_division=0
        )

        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        pr_auc = (
            average_precision_score(actual, probability)
            if actual.nunique() == 2 else float("nan")
        )

        results.append({
            "city_group": group_name,
            "customers": len(actual),
            "actual_refunds": int(actual.sum()),
            "predicted_refunds": int(predicted.sum()),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": precision,
            "recall_TPR": recall,
            "false_positive_rate": fpr,
            "f1_score": f1,
            "pr_auc": pr_auc
        })

    results_df = pd.DataFrame(results)

    os.makedirs("data/processed", exist_ok=True)

    results_df.to_csv(
        "data/processed/fairness_results.csv",
        index=False
    )

    print("\nFAIRNESS ANALYSIS: METRO VS TIER-2")
    print("Model: Logistic Regression")
    print("Threshold:", threshold)

    print("\nGroup-wise performance:")
    print(results_df.round(4).to_string(index=False))

    print("\nSaved: data/processed/fairness_results.csv")

    return results_df


if __name__ == "__main__":
    run_fairness_analysis()
