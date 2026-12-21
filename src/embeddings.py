
import os
import numpy as np
import pandas as pd
import joblib

from sentence_transformers import SentenceTransformer


def generate_embeddings(project_dir=None):

    if project_dir is None:
        project_dir = os.getcwd()

    processed_dir = os.path.join(
        project_dir, "data", "processed"
    )

    train_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_train.csv")
    )

    test_data = pd.read_csv(
        os.path.join(processed_dir, "tickets_test.csv")
    )

    X_train = train_data["cleaned_text"].astype(str).tolist()
    X_test = test_data["cleaned_text"].astype(str).tolist()

    y_train = train_data["category"].to_numpy()
    y_test = test_data["category"].to_numpy()

    print("Loading MiniLM model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating training embeddings...")

    train_embeddings = model.encode(
        X_train,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("Generating testing embeddings...")

    test_embeddings = model.encode(
        X_test,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    print("\nTRAINING EMBEDDING SHAPE:", train_embeddings.shape)
    print("TESTING EMBEDDING SHAPE:", test_embeddings.shape)

    assert train_embeddings.shape[1] == 384
    assert test_embeddings.shape[1] == 384

    np.save(
        os.path.join(processed_dir, "train_embeddings.npy"),
        train_embeddings
    )

    np.save(
        os.path.join(processed_dir, "test_embeddings.npy"),
        test_embeddings
    )

    np.save(
        os.path.join(processed_dir, "train_labels.npy"),
        y_train
    )

    np.save(
        os.path.join(processed_dir, "test_labels.npy"),
        y_test
    )

    print("\nSaved embeddings and labels successfully.")

    return (
        train_embeddings,
        test_embeddings,
        y_train,
        y_test
    )
