
from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_into_chunks(
    content: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Split text into overlapping chunks.

    Attempts to preserve word boundaries when possible.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    content = content.strip()

    if not content:
        return []

    chunks = []
    start = 0
    text_length = len(content)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Avoid cutting words when possible.
        if end < text_length:
            boundary = content.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = content[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = end - overlap

    return chunks
