# Part D – Retrieval-Augmented Generation (RAG) Report

## 1. Objective

The objective of Part D is to develop a policy-based
retrieval system that retrieves relevant customer support
policies and generates grounded responses.

## 2. Policy Loading

- Source: data/raw/policies.md
- Total policy sections: 12
- Policy IDs: P01 to P12

## 3. Policy Chunking

- Chunking method: Fixed-character chunking
- Chunk size: 200 characters
- Total chunks: 24
- Maximum chunk length: 200 characters

A limitation is that fixed-character chunking can split
sentences across different chunks.

## 4. Policy Embeddings

- Embedding model: all-MiniLM-L6-v2
- Embedding dimensions: 384
- Number of policy chunk embeddings: 24
- Embedding file: data/processed/policy_embeddings.npy

## 5. Semantic Retrieval

Cosine similarity was implemented to rank policy chunks
according to their relevance to a customer query.

Example query:
How long does a UPI refund take?

The highest-ranked result was P02 - Refund Timelines,
with a similarity score of approximately 0.7034.

## 6. Retrieval Evaluation

Twelve test queries were evaluated.

- Correct retrievals: 12
- Total queries: 12
- Top-3 semantic retrieval accuracy: 100%

## 7. Keyword Baseline Comparison

The keyword retrieval baseline was evaluated using the
same twelve queries.

- Correct retrievals: 11
- Total queries: 12
- Top-3 keyword retrieval accuracy: 91.67%

The semantic retrieval method performed better on this
evaluation set by 8.33 percentage points.

The keyword baseline failed to retrieve P06 for the
cash-on-delivery query involving an order worth 2500 INR.

## 8. Prompt Engineering

A structured prompt was implemented with five components:

1. Goal
2. Context
3. Constraints
4. Format
5. Example

Retrieved policy chunks are included in the context.

## 9. Deterministic Mock LLM

A deterministic rule-based mock LLM was implemented
without requiring a paid external API.

Test query:
How long does a UPI refund take?

Actual response:
UPI refunds take 2 to 3 business days after the refund
has been approved.

This component is a rule-based simulation, not a
generative language model.

## 10. Out-of-Scope Query Handling

Three out-of-scope queries were tested:

1. Weather-related question
2. Cricket-related question
3. Medical question about headache treatment

All three received the customer-support-only refusal.

- Correct refusals: 3
- Total out-of-scope queries: 3
- Refusal accuracy on this test: 100%

The scope filter uses predefined keywords and is not
a comprehensive intent or safety classifier.

## 11. Limitations

- Evaluation used only twelve in-scope retrieval queries.
- The policy data is synthetic/project-provided.
- Fixed-character chunking can split sentences.
- The mock LLM uses predefined rules rather than
  generative AI.
- The out-of-scope filter relies on keyword matching.
- Retrieval accuracy does not independently measure
  the factual quality of generated answers.

## 12. Conclusion

Part D demonstrates a working policy retrieval pipeline
using sentence embeddings and cosine similarity.
Semantic retrieval achieved 100% top-3 accuracy on the
twelve-query evaluation set, compared with 91.67% for
the keyword baseline.

A structured prompt, deterministic response component,
and out-of-scope query filter were also implemented.


## Hybrid Policy Retrieval Evaluation

A hybrid retrieval approach was implemented to improve policy ranking.

The approach combines:
- Semantic similarity: 70%
- Keyword overlap: 30%

The system also keeps the highest-ranked chunk for each unique policy
to avoid returning multiple chunks from the same policy in the top results.

### Evaluation Results

| Metric | Result |
|---|---:|
| Test queries | 6 |
| Correct top-1 retrievals | 6 |
| Incorrect top-1 retrievals | 0 |
| Top-1 accuracy | 100% |

All six test queries retrieved their expected policy as the first result.

### Observation

Hybrid retrieval corrected the wrong-item query, which previously
ranked P04 above P03. The improved ranking correctly identifies
P03 - Missing or Wrong Items.

### Limitation

The evaluation contains six predefined test queries. The 100% result
should not be interpreted as guaranteed performance on all possible
customer questions. A larger and more diverse test set is required
for stronger evaluation.
