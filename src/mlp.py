
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from torch.utils.data import TensorDataset, DataLoader


class TicketMLP(nn.Module):

    def __init__(self, input_size=384, num_classes=6):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def train_mlp(project_dir=None):

    if project_dir is None:
        project_dir = os.getcwd()

    processed_dir = os.path.join(
        project_dir, "data", "processed"
    )

    model_dir = os.path.join(
        project_dir, "models"
    )

    os.makedirs(model_dir, exist_ok=True)


    # Load embeddings
    X_train = np.load(
        os.path.join(processed_dir, "train_embeddings.npy")
    )

    X_test = np.load(
        os.path.join(processed_dir, "test_embeddings.npy")
    )

    # Load labels directly from CSV files
    train_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_train.csv")
    )

    test_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_test.csv")
    )

    y_train = train_data["category"].astype(str).to_numpy()
    y_test = test_data["category"].astype(str).to_numpy()

    # Verify dimensions
    print("Training embeddings:", X_train.shape)
    print("Testing embeddings:", X_test.shape)
    print("Training labels:", y_train.shape)
    print("Testing labels:", y_test.shape)


   

    # Encode category labels
    label_encoder = LabelEncoder()

    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    # Set device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    # Convert arrays into tensors
    X_train_tensor = torch.tensor(
        X_train, dtype=torch.float32
    )

    X_test_tensor = torch.tensor(
        X_test, dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train_encoded, dtype=torch.long
    )

    train_dataset = TensorDataset(
        X_train_tensor, y_train_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    # Initialize model
    model = TicketMLP(
        input_size=X_train.shape[1],
        num_classes=len(label_encoder.classes_)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    # Training
    epochs = 100

    print("\nStarting MLP training...\n")

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {average_loss:.4f}"
            )

    # Evaluation
    model.eval()

    with torch.no_grad():

        predictions = model(
            X_test_tensor.to(device)
        )

        y_pred_encoded = torch.argmax(
            predictions, dim=1
        ).cpu().numpy()

    y_pred = label_encoder.inverse_transform(
        y_pred_encoded
    )

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    print("\n" + "=" * 60)
    print("MINILM + PYTORCH MLP RESULTS")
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

    # Save model and label encoder
    torch.save(
        model.cpu().state_dict(),
        os.path.join(model_dir, "mlp_model.pth")
    )

    joblib.dump(
        label_encoder,
        os.path.join(model_dir, "mlp_label_encoder.joblib")
    )

    print("\nSaved: models/mlp_model.pth")
    print("Saved: models/mlp_label_encoder.joblib")

    return model, label_encoder


if __name__ == "__main__":
    train_mlp()
