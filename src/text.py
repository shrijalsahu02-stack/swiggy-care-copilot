
import os
import re
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


def clean_text(text):
    """Clean customer support ticket text."""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove order IDs
    text = re.sub(r"\bord\d+\b", " ", text)

    # Remove ticket IDs
    text = re.sub(r"\bt\d+\b", " ", text)

    # Keep letters, numbers and spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def prepare_ticket_data(project_dir=None):

    if project_dir is None:
        project_dir = os.getcwd()

    input_path = os.path.join(
        project_dir,
        "data/processed/tickets_clean.csv"
    )

    output_dir = os.path.join(
        project_dir,
        "data/processed"
    )

    os.makedirs(output_dir, exist_ok=True)

    tickets = pd.read_csv(input_path)

    # Remove rows missing essential information
    tickets = tickets.dropna(
        subset=["ticket_text", "category"]
    ).copy()

    # Clean customer ticket text
    tickets["cleaned_text"] = (
        tickets["ticket_text"].apply(clean_text)
    )

    # Remove empty cleaned messages
    tickets = tickets[
        tickets["cleaned_text"].str.len() > 0
    ].reset_index(drop=True)

    X = tickets["cleaned_text"]
    y = tickets["category"]

    # Keep identical original ticket texts in the same split
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            X,
            y,
            groups=tickets["ticket_text"]
        )
    )

    train_data = tickets.iloc[train_idx].copy()
    test_data = tickets.iloc[test_idx].copy()

    # Verify there is no repeated raw text across splits
    train_texts = set(train_data["ticket_text"])
    test_texts = set(test_data["ticket_text"])

    overlap = train_texts.intersection(test_texts)

    if overlap:
        raise ValueError(
            "Repeated ticket text found across train/test splits."
        )

    train_data.to_csv(
        os.path.join(output_dir, "tickets_train.csv"),
        index=False
    )

    test_data.to_csv(
        os.path.join(output_dir, "tickets_test.csv"),
        index=False
    )

    print("=" * 60)
    print("TICKET TEXT PREPROCESSING RESULTS")
    print("=" * 60)

    print("\nOriginal dataset:", tickets.shape)
    print("Training dataset:", train_data.shape)
    print("Testing dataset:", test_data.shape)

    print("\nTraining category distribution:")
    print(train_data["category"].value_counts().sort_index())

    print("\nTesting category distribution:")
    print(test_data["category"].value_counts().sort_index())

    print("\nRepeated text overlap:", len(overlap))

    print("\nOriginal and cleaned text examples:")

    print(
        tickets[
            ["ticket_text", "cleaned_text", "category"]
        ].head(5).to_string(index=False)
    )

    print("\nSaved files:")
    print("data/processed/tickets_train.csv")
    print("data/processed/tickets_test.csv")

    return train_data, test_data


if __name__ == "__main__":
    prepare_ticket_data()
