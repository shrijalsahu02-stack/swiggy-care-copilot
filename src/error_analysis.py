
import os
import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.metrics import classification_report, confusion_matrix
from src.mlp import TicketMLP


def run_error_analysis(project_dir=None):

    if project_dir is None:
        project_dir = os.getcwd()

    processed_dir = os.path.join(project_dir, "data", "processed")
    model_dir = os.path.join(project_dir, "models")

    # Load test data
    test_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_test.csv")
    )

    X_test = np.load(
        os.path.join(processed_dir, "test_embeddings.npy")
    )

    y_test = test_data["category"].astype(str).to_numpy()

    # Load trained model and label encoder
    label_encoder = joblib.load(
        os.path.join(model_dir, "mlp_label_encoder.joblib")
    )

    model = TicketMLP(
        input_size=384,
        num_classes=len(label_encoder.classes_)
    )

    model.load_state_dict(
        torch.load(
            os.path.join(model_dir, "mlp_model.pth"),
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Generate predictions
    with torch.no_grad():

        inputs = torch.tensor(
            X_test, dtype=torch.float32
        )

        logits = model(inputs)

        probabilities = torch.softmax(logits, dim=1).numpy()

        predicted_indices = np.argmax(
            probabilities, axis=1
        )

    y_pred = label_encoder.inverse_transform(
        predicted_indices
    )

    confidence = probabilities.max(axis=1)

    # Prediction analysis
    predictions = test_data.copy()

    predictions["predicted_category"] = y_pred
    predictions["confidence"] = confidence
    predictions["correct_prediction"] = (
        predictions["category"] == predictions["predicted_category"]
    )

    errors = predictions[
        ~predictions["correct_prediction"]
    ].copy()

    predictions.to_csv(
        os.path.join(processed_dir, "text_predictions.csv"),
        index=False
    )

    errors.to_csv(
        os.path.join(processed_dir, "text_errors.csv"),
        index=False
    )

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        os.path.join(processed_dir, "text_classification_report.csv")
    )

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=label_encoder.classes_
    )

    pd.DataFrame(
        matrix,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    ).to_csv(
        os.path.join(processed_dir, "text_confusion_matrix.csv")
    )

    print("=" * 60)
    print("NLP MODEL ERROR ANALYSIS")
    print("=" * 60)

    print("Total test tickets:", len(predictions))
    print("Correct predictions:", predictions["correct_prediction"].sum())
    print("Incorrect predictions:", len(errors))

    print("\nMisclassified tickets:")
    if len(errors) > 0:
        print(errors[
            ["ticket_text", "category",
             "predicted_category", "confidence"]
        ].to_string(index=False))
    else:
        print("No misclassified tickets.")

    print("\nSaved:")
    print("data/processed/text_predictions.csv")
    print("data/processed/text_errors.csv")
    print("data/processed/text_classification_report.csv")
    print("data/processed/text_confusion_matrix.csv")

    return predictions, errors


if __name__ == "__main__":
    run_error_analysis()
