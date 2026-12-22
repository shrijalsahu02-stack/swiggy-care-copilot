"""Tools used by the Swiggy Care Copilot agent."""


def get_order_details(order_id):
    """Retrieve order details using an order ID."""

    import pandas as pd

    data_path = "data/processed/orders_featured.csv"
    df = pd.read_csv(data_path)

    order_id = str(order_id).strip().upper()

    matched_orders = df[
        df["order_id"].astype(str).str.strip().str.upper()
        == order_id
    ]

    if matched_orders.empty:
        return {
            "found": False,
            "order_id": order_id,
            "message": "Order not found. Please check the order ID."
        }

    order = matched_orders.iloc[0]

    fields = [
        "order_id",
        "order_date",
        "order_value_inr",
        "items_count",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "delay_min",
        "payment_mode",
        "membership"
    ]

    details = {}

    for field in fields:
        if field in df.columns:
            value = order[field]

            if pd.isna(value):
                value = None
            elif hasattr(value, "item"):
                value = value.item()

            details[field] = value

    return {
        "found": True,
        "message": "Order details retrieved successfully.",
        "details": details
    }



def calculate_delay_compensation(order_id):
    """
    Calculate customer compensation based on delivery delay.
    Policy P01:
    30+ minutes delay  = Rs. 50
    60+ minutes delay  = Rs. 100
    Below 30 minutes   = No compensation
    """

    order_result = get_order_details(order_id)

    if not order_result["found"]:
        return {
            "eligible": False,
            "order_id": order_id,
            "compensation_inr": 0,
            "message": "Cannot calculate compensation. Order not found."
        }

    details = order_result["details"]
    delay = details.get("delay_min")

    if delay is None:
        return {
            "eligible": False,
            "order_id": order_id,
            "compensation_inr": 0,
            "message": "Delivery delay information is unavailable."
        }

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "eligible": compensation > 0,
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": compensation,
        "message": (
            f"Customer is eligible for Rs. {compensation} compensation."
            if compensation > 0
            else "No compensation applicable. Delivery delay is below 30 minutes."
        )
    }


def predict_refund_risk(order_id):
    """
    Predict refund risk for an order using the tuned
    Logistic Regression model.

    Classification threshold: 0.15
    """

    import joblib
    import pandas as pd

    # Retrieve order details
    order_result = get_order_details(order_id)

    if not order_result["found"]:
        return {
            "success": False,
            "order_id": order_id,
            "message": "Cannot predict refund risk. Order not found."
        }

    # Load trained model
    model_path = "models/tuned_models.joblib"
    saved_models = joblib.load(model_path)

    model = saved_models["Logistic Regression"]

    # Load processed dataset
    data_path = "data/processed/orders_featured.csv"
    df = pd.read_csv(data_path)

    # Match the order
    order_id_clean = str(order_id).strip().upper()

    matched_order = df[
        df["order_id"].astype(str).str.strip().str.upper()
        == order_id_clean
    ]

    if matched_order.empty:
        return {
            "success": False,
            "order_id": order_id_clean,
            "message": "Order record not available."
        }

    # Extract exact model features in training order
    feature_names = model.feature_names_in_

    X = matched_order[list(feature_names)]

    # Predict probability
    probability = model.predict_proba(X)[0][1]

    # Apply selected threshold
    threshold = 0.15

    prediction = int(probability >= threshold)

    risk_level = "High" if prediction == 1 else "Low"

    return {
        "success": True,
        "order_id": order_id_clean,
        "refund_probability": round(float(probability), 4),
        "threshold": threshold,
        "predicted_refund": prediction,
        "risk_level": risk_level,
        "message": (
            "High refund risk detected. Human review recommended."
            if prediction == 1
            else "Low refund risk detected."
        )
    }



def search_policy(query, top_k=3):
    """
    Search customer-support policies using semantic similarity.
    Returns the most relevant policy chunks.
    """

    import numpy as np
    from sentence_transformers import SentenceTransformer

    from src.rag import (
        load_policy,
        extract_policy_sections,
        chunk_policy_sections,
        retrieve_policy_chunks
    )

    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "message": "Please provide a valid policy question."
        }

    if not isinstance(top_k, int) or not 1 <= top_k <= 10:
        return {
            "success": False,
            "message": "top_k must be an integer between 1 and 10."
        }

    # Load and process policy document
    policy_text = load_policy()
    sections = extract_policy_sections(policy_text)
    chunks = chunk_policy_sections(sections)

    # Load saved policy embeddings
    embedding_path = "data/processed/policy_embeddings.npy"
    chunk_embeddings = np.load(embedding_path)

    if len(chunks) != len(chunk_embeddings):
        return {
            "success": False,
            "message": "Policy chunks and embeddings do not match."
        }

    # Encode customer query
    model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    query_embedding = model.encode(
        query.strip(),
        convert_to_numpy=True
    )

    # Retrieve relevant policies
    results = retrieve_policy_chunks(
        query_embedding,
        chunk_embeddings,
        chunks,
        top_k=top_k
    )

    return {
        "success": True,
        "query": query,
        "results": results
    }



def search_policy(query, top_k=3):
    """
    Hybrid policy search using semantic similarity and keyword overlap.
    """
    import re
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from src.rag import (
        load_policy,
        extract_policy_sections,
        chunk_policy_sections,
        retrieve_policy_chunks
    )

    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "message": "Please provide a valid policy question."
        }

    if not isinstance(top_k, int) or not 1 <= top_k <= 10:
        return {
            "success": False,
            "message": "top_k must be an integer between 1 and 10."
        }

    policy_text = load_policy()
    sections = extract_policy_sections(policy_text)
    chunks = chunk_policy_sections(sections)

    chunk_embeddings = np.load(
        "data/processed/policy_embeddings.npy"
    )

    if len(chunks) != len(chunk_embeddings):
        return {
            "success": False,
            "message": "Policy chunks and embeddings do not match."
        }

    model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    query_embedding = model.encode(
        query.strip(),
        convert_to_numpy=True
    )

    semantic_results = retrieve_policy_chunks(
        query_embedding,
        chunk_embeddings,
        chunks,
        top_k=len(chunks)
    )

    stop_words = {
        "what", "how", "when", "where", "why", "do", "does",
        "did", "i", "me", "my", "the", "a", "an", "is",
        "are", "was", "were", "to", "for", "of", "in",
        "on", "and", "or", "should", "can", "could",
        "would", "will", "please"
    }

    def tokenize(text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        return {
            word for word in words
            if word not in stop_words
        }

    query_words = tokenize(query)

    ranked = []

    for item in semantic_results:
        policy_text_combined = (
            item["title"] + " " + item["chunk_text"]
        )

        policy_words = tokenize(policy_text_combined)

        overlap = len(query_words.intersection(policy_words))

        keyword_score = (
            overlap / len(query_words)
            if query_words else 0
        )

        semantic_score = item["similarity_score"]

        hybrid_score = (
            0.70 * semantic_score
            + 0.30 * keyword_score
        )

        ranked.append({
            **item,
            "keyword_score": round(keyword_score, 4),
            "hybrid_score": round(hybrid_score, 4)
        })

    # Keep the highest-ranked chunk for each policy.
    best_by_policy = {}

    for item in ranked:
        policy_id = item["policy_id"]

        if (
            policy_id not in best_by_policy
            or item["hybrid_score"]
            > best_by_policy[policy_id]["hybrid_score"]
        ):
            best_by_policy[policy_id] = item

    final_results = sorted(
        best_by_policy.values(),
        key=lambda x: x["hybrid_score"],
        reverse=True
    )[:top_k]

    return {
        "success": True,
        "query": query,
        "results": final_results
    }
