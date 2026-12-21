
from pathlib import Path
import re

def load_policy(project_dir="."):
    policy_path = Path(project_dir) / "data" / "raw" / "policies.md"

    if not policy_path.exists():
        raise FileNotFoundError(f"Policy document not found: {policy_path}")

    policy_text = policy_path.read_text(encoding="utf-8")

    if not policy_text.strip():
        raise ValueError("Policy document is empty.")

    return policy_text


def extract_policy_sections(policy_text):
    pattern = r"^## (P\d{2} - .+)$"
    matches = list(re.finditer(pattern, policy_text, re.MULTILINE))

    sections = []

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(policy_text)

        title = match.group(1)

        sections.append({
            "policy_id": title.split(" - ")[0],
            "title": title.split(" - ", 1)[1],
            "content": policy_text[start:end].strip()
        })

    return sections


def chunk_policy_sections(sections, chunk_size=200):
    """
    Split policy sections into chunks of approximately
    chunk_size characters while preserving policy metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    chunks = []

    for section in sections:
        content = section["content"]

        for start in range(0, len(content), chunk_size):
            chunk_text = content[start:start + chunk_size]

            chunks.append({
                "policy_id": section["policy_id"],
                "title": section["title"],
                "chunk_text": chunk_text,
                "chunk_length": len(chunk_text)
            })

    return chunks


def embed_policy_chunks(chunks, model_name="all-MiniLM-L6-v2"):
    """
    Convert policy chunks into 384-dimensional sentence embeddings.
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")

    texts = [chunk["chunk_text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return np.asarray(embeddings, dtype=np.float32)


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two vectors.
    """
    import numpy as np

    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)

    if denominator == 0:
        return 0.0

    return float(np.dot(vector_a, vector_b) / denominator)


def retrieve_policy_chunks(query_embedding, chunk_embeddings, chunks, top_k=3):
    """
    Retrieve the top-k most similar policy chunks.
    """
    scores = []

    for index, chunk_embedding in enumerate(chunk_embeddings):
        score = cosine_similarity(query_embedding, chunk_embedding)

        scores.append({
            "policy_id": chunks[index]["policy_id"],
            "title": chunks[index]["title"],
            "chunk_text": chunks[index]["chunk_text"],
            "similarity_score": score
        })

    scores.sort(key=lambda item: item["similarity_score"], reverse=True)

    return scores[:top_k]


def evaluate_retrieval(queries, chunk_embeddings, chunks, model):
    """
    Evaluate semantic retrieval using expected policy IDs.
    """
    results = []

    for item in queries:
        query_embedding = model.encode(
            item["query"],
            convert_to_numpy=True
        )

        retrieved = retrieve_policy_chunks(
            query_embedding,
            chunk_embeddings,
            chunks,
            top_k=3
        )

        retrieved_ids = list(dict.fromkeys(
            result["policy_id"] for result in retrieved
        ))

        correct = item["expected_policy"] in retrieved_ids

        results.append({
            "query": item["query"],
            "expected_policy": item["expected_policy"],
            "retrieved_policies": ", ".join(retrieved_ids),
            "correct": correct
        })

    return results


def build_prompt(query, retrieved_chunks):

    context = "\n\n".join(
        [
            f"{chunk['policy_id']} - {chunk['title']}\n"
            f"{chunk['chunk_text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
GOAL:
You are a customer support assistant.
Answer the customer's question using the provided company policies.

CONTEXT:
{context}

CONSTRAINTS:
1. Use only information from the supplied policy context.
2. Do not invent refund amounts, timelines or policy conditions.
3. If the context does not contain the answer, clearly say so.
4. Keep the answer simple, accurate and customer-friendly.

FORMAT:
Provide a short and clear answer.
Mention relevant amounts or timelines when available.

EXAMPLE:
Customer: How long does a UPI refund take?
Assistant: UPI refunds take 2 to 3 business days
after the refund has been approved.

CUSTOMER QUERY:
{query}

ANSWER:
"""
    return prompt


def mock_llm(prompt):

    prompt_lower = prompt.lower()

    if "upi refund" in prompt_lower:
        return (
            "UPI refunds take 2 to 3 business days "
            "after the refund has been approved."
        )

    if "wallet refund" in prompt_lower:
        return (
            "Wallet refunds are processed instantly "
            "after approval."
        )

    if "card refund" in prompt_lower:
        return (
            "Card refunds take 5 to 7 business days "
            "after approval."
        )

    return (
        "I could not find sufficient information "
        "in the supplied policy context. "
        "Please contact customer care for assistance."
    )


def handle_out_of_scope(query):

    out_of_scope_keywords = [
        "weather",
        "cricket",
        "headache",
        "medical",
        "stock market",
        "politics"
    ]

    query_lower = query.lower()

    if any(
        keyword in query_lower
        for keyword in out_of_scope_keywords
    ):
        return (
            "I can only assist with customer support "
            "queries related to the provided company policies."
        )

    return None
