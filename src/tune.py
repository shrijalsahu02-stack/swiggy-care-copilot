
import os
import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from src.train import prepare_data


def run_hyperparameter_tuning():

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

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    model_configs = {

        "Logistic Regression": {
            "model": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    random_state=42
                ))
            ]),
            "params": {
                "classifier__C": [0.01, 0.1, 1, 10],
                "classifier__class_weight": [
                    "balanced", None
                ]
            }
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=42,
                n_jobs=-1
            ),
            "params": {
                "n_estimators": [150, 250],
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [1, 3],
                "class_weight": [
                    "balanced", "balanced_subsample"
                ]
            }
        },

        "XGBoost": {
            "model": XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                n_jobs=1
            ),
            "params": {
                "n_estimators": [150, 250],
                "max_depth": [3, 4],
                "learning_rate": [0.05, 0.1],
                "scale_pos_weight": [
                    1, imbalance_ratio, imbalance_ratio * 1.5
                ]
            }
        }
    }

    tuned_models = {}
    tuning_results = []

    for name, config in model_configs.items():

        print("\n" + "=" * 60)
        print("Tuning:", name)

        search = GridSearchCV(
            estimator=config["model"],
            param_grid=config["params"],
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=1
        )

        search.fit(X_train, y_train)

        tuned_models[name] = search.best_estimator_

        tuning_results.append({
            "model": name,
            "best_cv_pr_auc": search.best_score_,
            "best_parameters": str(search.best_params_)
        })

        print("\nBest CV PR-AUC:", round(search.best_score_, 4))
        print("Best parameters:", search.best_params_)

    results_df = pd.DataFrame(tuning_results)

    results_df.to_csv(
        os.path.join(output_dir, "tuning_results.csv"),
        index=False
    )

    joblib.dump(
        tuned_models,
        os.path.join(model_dir, "tuned_models.joblib")
    )

    print("\nTUNING COMPARISON")
    print(results_df.to_string(index=False))

    return results_df, tuned_models


if __name__ == "__main__":
    results, models = run_hyperparameter_tuning()
