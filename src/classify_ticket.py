
import os
import re
import numpy as np
import torch
import joblib

from sentence_transformers import SentenceTransformer
from src.mlp import TicketMLP


def clean_ticket_text(text):

    text = str(text).lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\bord\d+\b", " ", text)
    text = re.sub(r"\bt\d+\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


class TicketClassifier:

    def __init__(self, project_dir=None):

        if project_dir is None:
            project_dir = os.getcwd()

        model_dir = os.path.join(project_dir, "models")

        self.device = torch.device("cpu")

        self.encoder = SentenceTransformer(
            "all-MiniLM-L6-v2",
            device="cpu"
        )

        self.label_encoder = joblib.load(
            os.path.join(
                model_dir,
                "mlp_label_encoder.joblib"
            )
        )

        self.model = TicketMLP(
            input_size=384,
            num_classes=len(self.label_encoder.classes_)
        )

        self.model.load_state_dict(
            torch.load(
                os.path.join(model_dir, "mlp_model.pth"),
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def classify_ticket(self, ticket_text):

        cleaned_text = clean_ticket_text(ticket_text)

        if not cleaned_text:
            raise ValueError("Ticket text cannot be empty.")

        embedding = self.encoder.encode(
            [cleaned_text],
            convert_to_numpy=True
        )

        tensor = torch.tensor(
            embedding,
            dtype=torch.float32
        )

        with torch.no_grad():

            logits = self.model(tensor)

            probabilities = torch.softmax(
                logits, dim=1
            )[0].numpy()

        predicted_index = int(np.argmax(probabilities))

        category = self.label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(probabilities[predicted_index])

        return {
            "ticket_text": ticket_text,
            "predicted_category": category,
            "confidence": round(confidence, 4)
        }


if __name__ == "__main__":

    classifier = TicketClassifier()

    test_tickets = [
        "My refund has not arrived in my bank account.",
        "My food delivery is very late.",
        "I was charged twice for my order.",
        "I received the wrong food item.",
        "The application is not allowing me to log in.",
        "The food quality was very poor."
    ]

    for ticket in test_tickets:

        result = classifier.classify_ticket(ticket)

        print("\nTicket:", result["ticket_text"])
        print("Category:", result["predicted_category"])
        print("Confidence:", result["confidence"])
