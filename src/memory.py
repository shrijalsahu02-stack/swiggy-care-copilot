
"""
Swiggy Care Copilot - Agent Memory

Provides:
1. Conversation buffer with a 150-token window.
2. Key-fact memory.
3. Vector memory using Sentence Transformers.
4. Semantic retrieval of relevant past information.
"""

from sentence_transformers import SentenceTransformer
import numpy as np


class AgentMemory:

    def __init__(
        self,
        max_tokens=150,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.max_tokens = max_tokens

        # Short-term conversation memory
        self.conversation_buffer = []

        # Structured key-fact memory
        self.key_facts = {}

        # Long-term vector memory
        self.vector_memories = []

        # Load embedding model
        self.embedding_model = SentenceTransformer(model_name)

    # ------------------------------------------
    # 1. COUNT TOKENS
    # ------------------------------------------

    def count_tokens(self, text):
        token_ids = self.embedding_model.tokenizer.encode(
            str(text),
            add_special_tokens=False
        )
        return len(token_ids)

    # ------------------------------------------
    # 2. CONVERSATION BUFFER
    # ------------------------------------------

    def add_message(self, role, content):

        message = {
            "role": role,
            "content": str(content)
        }

        self.conversation_buffer.append(message)

        # Keep the latest messages within the token window
        while (
            self.get_buffer_token_count() > self.max_tokens
            and len(self.conversation_buffer) > 1
        ):
            self.conversation_buffer.pop(0)

        return message

    def get_buffer_token_count(self):

        total = 0

        for message in self.conversation_buffer:
            total += self.count_tokens(message["content"])

        return total

    def get_conversation(self):
        return self.conversation_buffer.copy()

    # ------------------------------------------
    # 3. KEY-FACT MEMORY
    # ------------------------------------------

    def add_fact(self, key, value):

        self.key_facts[str(key)] = value

        return {
            "key": str(key),
            "value": value
        }

    def get_facts(self):
        return self.key_facts.copy()

    # ------------------------------------------
    # 4. VECTOR MEMORY
    # ------------------------------------------

    def add_vector_memory(self, text):

        text = str(text).strip()

        if not text:
            return False

        embedding = self.embedding_model.encode(
            text,
            normalize_embeddings=True
        )

        self.vector_memories.append({
            "text": text,
            "embedding": np.asarray(embedding)
        })

        return True

    # ------------------------------------------
    # 5. RETRIEVE RELEVANT MEMORIES
    # ------------------------------------------

    def retrieve_memories(self, query, top_k=3):

        if not self.vector_memories:
            return []

        query_embedding = self.embedding_model.encode(
            str(query),
            normalize_embeddings=True
        )

        query_embedding = np.asarray(query_embedding)

        results = []

        for memory in self.vector_memories:

            similarity = float(
                np.dot(query_embedding, memory["embedding"])
            )

            results.append({
                "text": memory["text"],
                "similarity": similarity
            })

        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        return results[:top_k]

    # ------------------------------------------
    # 6. COMPLETE MEMORY CONTEXT
    # ------------------------------------------

    def get_context(self, query):

        return {
            "conversation": self.get_conversation(),
            "key_facts": self.get_facts(),
            "relevant_memories": self.retrieve_memories(query)
        }
