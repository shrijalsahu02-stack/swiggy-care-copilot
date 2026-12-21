
import re
import math
from collections import Counter


def tokenize(text):
    text = text.lower()
    return re.findall(r"\b[a-z0-9]+\b", text)


def calculate_manual_tfidf(documents):

    tokenized_docs = [tokenize(doc) for doc in documents]

    total_documents = len(tokenized_docs)

    # Document frequency
    document_frequency = Counter()

    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    results = []

    for index, tokens in enumerate(tokenized_docs):

        term_counts = Counter(tokens)
        total_terms = len(tokens)

        tfidf_scores = {}

        for term, count in term_counts.items():

            tf = count / total_terms

            df = document_frequency[term]

            idf = math.log(
                (total_documents + 1) / (df + 1)
            ) + 1

            tfidf_scores[term] = tf * idf

        results.append(tfidf_scores)

    return results


if __name__ == "__main__":

    documents = [
        "refund is pending",
        "refund is not received",
        "food quality is poor"
    ]

    scores = calculate_manual_tfidf(documents)

    print("=" * 55)
    print("MANUAL TF-IDF CALCULATION")
    print("=" * 55)

    for i, score in enumerate(scores):

        print(f"\nDocument {i + 1}:")

        for term, value in sorted(score.items()):
            print(f"{term:15s}: {value:.4f}")
