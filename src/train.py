
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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

from xgboost import XGBClassifier


def prepare_data(project_dir):
    path = os.path.join(
        project_dir, "data/processed/orders_featured.csv"
    )

    df = pd.read_csv(path)

    target = "refund_requested"

    excluded = [
        "order_id",
        "customer_id",
        "order_date",
        target
    ]

    X = df.drop(columns=excluded, errors="ignore")
    X = X.select_dtypes(include="number")

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    y = df[target].astype(int)

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


def run_baseline_models():

    project_dir = "/content/swiggy-care-copilot"

    model_dir = os.path.join(project_dir, "models")
    output_dir = os.path.join(project_dir, "data/processed")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = prepare_data(
        project_dir
    )

    imbalance_ratio = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=imbalance_ratio,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "f1": "f1"
    }

    results = []
    fitted_models = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("Training:", name)

        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "cv_roc_auc_mean": cv_scores[
                "test_roc_auc"
            ].mean(),
            "cv_roc_auc_std": cv_scores[
                "test_roc_auc"
            ].std(),
            "cv_pr_auc_mean": cv_scores[
                "test_average_precision"
            ].mean(),
            "cv_f1_mean": cv_scores["test_f1"].mean(),
            "test_accuracy": accuracy_score(
                y_test, predictions
            ),
            "test_precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "test_recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "test_f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "test_roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "test_pr_auc": average_precision_score(
                y_test, probabilities
            )
        }

        results.append(metrics)
        fitted_models[name] = model

        print("\nEvaluation metrics:")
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
            output_dir, "baseline_model_results.csv"
        ),
        index=False
    )

    joblib.dump(
        fitted_models,
        os.path.join(model_dir, "baseline_models.joblib")
    )

    print("\n" + "=" * 60)
    print("BASELINE MODEL COMPARISON")
    print(results_df.round(4).to_string(index=False))

    return results_df, fitted_models


if __name__ == "__main__":
    results, models = run_baseline_models()
