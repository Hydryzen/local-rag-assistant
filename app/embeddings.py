
import numpy as np
from numpy.typing import NDArray

from llama_cpp import Llama, LLAMA_POOLING_TYPE_LAST

from app.config import (
    EMBEDDING_MODEL_PATH,
    EMBEDDING_CONTEXT_SIZE,
    N_GPU_LAYERS,
    EMBEDDING_INSTRUCTION,
)


_embedding_model: Llama | None = None


def load_embedding_model() -> Llama:
    """
    Load the embedding model once and reuse it.
    """

    global _embedding_model

    if _embedding_model is None:
        if not EMBEDDING_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Embedding model not found: {EMBEDDING_MODEL_PATH}"
            )

        print("Loading embedding model...")

        _embedding_model = Llama(
            model_path=str(EMBEDDING_MODEL_PATH),
            embedding=True,
            pooling_type=LLAMA_POOLING_TYPE_LAST,
            n_ctx=EMBEDDING_CONTEXT_SIZE,
            n_gpu_layers=N_GPU_LAYERS,
            verbose=False,
        )

        print("Embedding model loaded.")

    return _embedding_model


def normalize_vector(
    vector: NDArray[np.float32]
) -> NDArray[np.float32]:
    """
    Normalize a vector using L2 normalization.
    """

    vector = np.asarray(vector, dtype=np.float32)

    norm = np.linalg.norm(vector)

    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")

    return vector / norm


def embed_text(
    text: str,
    is_query: bool = False
) -> NDArray[np.float32]:
    """
    Generate an embedding for a single text.

    Queries receive the retrieval instruction.
    Documents are embedded without it.
    """

    if not text or not text.strip():
        raise ValueError("Cannot generate an embedding for empty text")

    model = load_embedding_model()

    if is_query:
        text = (
            f"Instruct: {EMBEDDING_INSTRUCTION}\n"
            f"Query: {text}"
        )

    response = model.create_embedding(text)

    embedding = response["data"][0]["embedding"]

    return normalize_vector(
        np.asarray(embedding, dtype=np.float32)
    )


def embed_documents(
    chunks: list[str]
) -> NDArray[np.float32]:
    """
    Generate embeddings for a list of document chunks.
    """

    if not chunks:
        return np.empty((0, 0), dtype=np.float32)

    embeddings = []

    for index, chunk in enumerate(chunks, start=1):
        print(f"Embedding chunk {index}/{len(chunks)}...")

        embedding = embed_text(chunk)
        embeddings.append(embedding)

    return np.vstack(embeddings)
