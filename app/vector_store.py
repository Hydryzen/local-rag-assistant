
import json
import numpy as np

from numpy.typing import NDArray
from pathlib import Path
from typing import Any

from app.config import EMBEDDINGS_FILE, METADATA_FILE, DATA_DIR


class VectorStore:
    """
    Local vector storage using NumPy and JSON.
    """

    def __init__(
        self,
        embeddings_file: Path = EMBEDDINGS_FILE,
        metadata_file: Path = METADATA_FILE,
    ):
        self.embeddings_file = embeddings_file
        self.metadata_file = metadata_file

        self.embeddings: NDArray[np.float32] | None = None
        self.metadata: list[dict[str, Any]] = []

    def save(
        self,
        embeddings: NDArray[np.float32],
        metadata: list[dict[str, Any]],
    ) -> None:
        """
        Save embeddings and metadata to disk.
        """

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if embeddings.shape[0] != len(metadata):
            raise ValueError(
                "Number of embeddings and metadata entries must match"
            )

        if embeddings.shape[0] == 0:
            raise ValueError("Cannot save an empty vector index")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values")

        if embeddings.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero")

        self.embeddings_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.metadata_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(self.embeddings_file, embeddings)

        with self.metadata_file.open("w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=4
            )

        self.embeddings = embeddings
        self.metadata = metadata

    def load(self) -> bool:
        """
        Load the vector index from disk.

        Returns False if the index does not exist.
        """

        if not self.embeddings_file.exists():
            return False

        if not self.metadata_file.exists():
            return False

        embeddings = np.load(
            self.embeddings_file,
            allow_pickle=False
        )

        with self.metadata_file.open(
            "r",
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        if embeddings.ndim != 2:
            raise ValueError("Stored embeddings must be a 2D matrix")

        if not isinstance(metadata, list):
            raise ValueError("Stored metadata must be a list")

        if embeddings.shape[0] != len(metadata):
            raise ValueError(
                "Stored embeddings and metadata have different lengths"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Stored embeddings contain invalid values")

        if embeddings.shape[1] == 0:
            raise ValueError("Stored embedding dimension cannot be zero")

        self.embeddings = embeddings.astype(
            np.float32,
            copy=False
        )

        self.metadata = metadata

        return True

    def is_loaded(self) -> bool:
        """
        Check whether an index is currently loaded.
        """

        return self.embeddings is not None
