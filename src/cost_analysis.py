
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.train import prepare_data


def run_cost_analysis():
    PROJECT_DIR = os.getcwd()
    
    os.makedirs("data/processed", exist_ok=True)

    # Load the same train/test split used in model evaluation
    X_train, X_test, y_train, y_test = prepare_data(PROJECT_DIR)

    # Load tuned models
    tuned_models = joblib.load("models/tuned_models.joblib")

    # Cost assumptions from the project brief
    FP_COST = 15
    FN_COST = 120

    # Generate out-of-fold predictions using training data only
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    all_threshold_results = []
    final_results = []

    for name, model in tuned_models.items():

        print("\n" + "=" * 55)
        print("COST ANALYSIS:", name)
        print("=" * 55)

        # Out-of-fold probabilities on training data
        oof_probabilities = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        # Find the threshold with minimum training OOF cost
        model_thresholds = []

        for threshold in thresholds:

            predictions = (
                oof_probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_train,
                predictions,
                labels=[0, 1]
            ).ravel()

            total_cost = (fp * FP_COST) + (fn * FN_COST)

            model_thresholds.append({
                "model": name,
                "threshold": threshold,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "TN": tn,
                "total_cost_inr": total_cost,
                "precision": precision_score(
                    y_train, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_train, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_train, predictions, zero_division=0
                )
            })

        threshold_df = pd.DataFrame(model_thresholds)

        all_threshold_results.append(threshold_df)

        best_row = threshold_df.sort_values(
            ["total_cost_inr", "threshold"],
            ascending=[True, False]
        ).iloc[0]

        selected_threshold = float(best_row["threshold"])

        # Evaluate selected threshold on untouched test data
        test_probabilities = model.predict_proba(X_test)[:, 1]

        test_predictions = (
            test_probabilities >= selected_threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1]
        ).ravel()

        test_cost = (fp * FP_COST) + (fn * FN_COST)

        # Also calculate the default threshold cost
        default_predictions = (
            test_probabilities >= 0.50
        ).astype(int)

        dtn, dfp, dfn, dtp = confusion_matrix(
            y_test,
            default_predictions,
            labels=[0, 1]
        ).ravel()

        default_cost = (dfp * FP_COST) + (dfn * FN_COST)

        print(f"Selected threshold: {selected_threshold:.2f}")
        print(f"Training OOF minimum cost: ₹{best_row['total_cost_inr']:.2f}")

        print("\nTest results at selected threshold:")
        print(f"Accuracy:  {(test_predictions == y_test).mean():.4f}")
        print(f"Precision: {precision_score(y_test, test_predictions, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(y_test, test_predictions, zero_division=0):.4f}")
        print(f"F1-score:  {f1_score(y_test, test_predictions, zero_division=0):.4f}")
        print(f"ROC-AUC:   {roc_auc_score(y_test, test_probabilities):.4f}")
        print(f"PR-AUC:    {average_precision_score(y_test, test_probabilities):.4f}")

        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, test_predictions))

        print(f"\nTest cost at threshold 0.50: ₹{default_cost}")
        print(f"Test cost at selected threshold: ₹{test_cost}")

        final_results.append({
            "model": name,
            "selected_threshold": selected_threshold,
            "test_accuracy": (test_predictions == y_test).mean(),
            "test_precision": precision_score(
                y_test, test_predictions, zero_division=0
            ),
            "test_recall": recall_score(
                y_test, test_predictions, zero_division=0
            ),
            "test_f1": f1_score(
                y_test, test_predictions, zero_division=0
            ),
            "test_roc_auc": roc_auc_score(
                y_test, test_probabilities
            ),
            "test_pr_auc": average_precision_score(
                y_test, test_probabilities
            ),
            "test_FP": fp,
            "test_FN": fn,
            "test_TP": tp,
            "test_TN": tn,
            "default_threshold_cost_inr": default_cost,
            "selected_threshold_cost_inr": test_cost
        })

    # Save all threshold experiments
    all_threshold_df = pd.concat(
        all_threshold_results,
        ignore_index=True
    )

    all_threshold_df.to_csv(
        "data/processed/threshold_cost_analysis.csv",
        index=False
    )

    final_df = pd.DataFrame(final_results)

    final_df.to_csv(
        "data/processed/cost_sensitive_model_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL COST-SENSITIVE MODEL COMPARISON")
    print("=" * 65)

    print(final_df.to_string(index=False))

    return final_df


if __name__ == "__main__":
    run_cost_analysis()
