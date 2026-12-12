
from pathlib import Path
from typing import TypedDict


class Document(TypedDict):
    filename: str
    relative_path: str
    content: str


def load_documents(directory: Path) -> list[Document]:
    """
    Load all TXT documents recursively from a directory.

    Returns a list containing each document's filename,
    relative path and text content.
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"Documents directory does not exist: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, received: {directory}"
        )

    documents: list[Document] = []

    for file_path in sorted(directory.rglob("*.txt")):
        try:
            content = file_path.read_text(encoding="utf-8-sig").strip()

            if not content:
                print(f"Skipping empty document: {file_path.name}")
                continue

            documents.append({
                "filename": file_path.name,
                "relative_path": str(file_path.relative_to(directory)),
                "content": content
            })

        except UnicodeDecodeError:
            print(f"Skipping file with invalid UTF-8 encoding: {file_path}")

    return documents
