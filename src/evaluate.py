
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.train import prepare_data


def evaluate_tuned_models():

    project_dir = "/content/swiggy-care-copilot"

    model_path = os.path.join(
        project_dir, "models/tuned_models.joblib"
    )

    output_dir = os.path.join(
        project_dir, "data/processed"
    )

    models = joblib.load(model_path)

    X_train, X_test, y_train, y_test = prepare_data(
        project_dir
    )

    results = []

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("Evaluating:", name)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "accuracy": accuracy_score(
                y_test, predictions
            ),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "pr_auc": average_precision_score(
                y_test, probabilities
            )
        }

        results.append(metrics)

        print("\nMetrics:")
        for key, value in metrics.items():
            if key != "model":
                print(f"{key}: {value:.4f}")

        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(
            output_dir, "tuned_model_evaluation.csv"
        ),
        index=False
    )

    print("\nTUNED MODEL COMPARISON")
    print(results_df.round(4).to_string(index=False))

    return results_df


if __name__ == "__main__":
    evaluate_tuned_models()
