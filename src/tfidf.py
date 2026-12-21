
import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


def train_tfidf_model(project_dir=None):

    if project_dir is None:
        project_dir = os.getcwd()

    processed_dir = os.path.join(project_dir, "data", "processed")
    model_dir = os.path.join(project_dir, "models")

    os.makedirs(model_dir, exist_ok=True)

    train_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_train.csv")
    )

    test_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_test.csv")
    )

    X_train = train_data["cleaned_text"].astype(str)
    y_train = train_data["category"]

    X_test = test_data["cleaned_text"].astype(str)
    y_test = test_data["category"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=3000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    print("=" * 60)
    print("TF-IDF MODEL RESULTS")
    print("=" * 60)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1-score:    {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    model_path = os.path.join(model_dir, "tfidf_model.joblib")
    joblib.dump(model, model_path)

    results = pd.DataFrame([{
        "model": "TF-IDF + Logistic Regression",
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1
    }])

    results.to_csv(
        os.path.join(processed_dir, "tfidf_results.csv"),
        index=False
    )

    print("\nSaved model:", model_path)
    print("Saved results: data/processed/tfidf_results.csv")

    return model, results
