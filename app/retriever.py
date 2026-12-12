
import numpy as np

from numpy.typing import NDArray
from typing import Any

from app.embeddings import embed_text
from app.vector_store import VectorStore
from app.config import TOP_K


class Retriever:
    """
    Retrieve relevant document chunks using cosine similarity.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = TOP_K
    ):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant chunks for a query.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if not self.vector_store.is_loaded():
            raise RuntimeError("Vector index has not been loaded")

        embeddings = self.vector_store.embeddings

        if embeddings is None:
            raise RuntimeError("Vector index is unavailable")

        query_embedding = embed_text(
            query,
            is_query=True
        )

        if query_embedding.shape[0] != embeddings.shape[1]:
            raise ValueError(
                "Query embedding dimension does not match vector index"
            )

        similarities: NDArray[np.float32] = (
            embeddings @ query_embedding
        )

        result_count = min(self.top_k, len(similarities))

        top_indices = np.argsort(similarities)[-result_count:][::-1]

        results = []

        for index in top_indices:
            result = self.vector_store.metadata[int(index)].copy()

            result["similarity"] = float(similarities[index])

            results.append(result)

        return results
