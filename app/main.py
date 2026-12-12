
from app.config import (
    DOCUMENTS_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
)

from app.document_loader import load_documents
from app.chunking import split_into_chunks
from app.embeddings import embed_documents
from app.vector_store import VectorStore
from app.retriever import Retriever
from app.generator import generate_response


def index_documents() -> None:
    """
    Load documents, split them into chunks,
    generate embeddings and save the vector index.
    """

    print("\nStarting document indexing...\n")

    documents = load_documents(DOCUMENTS_DIR)

    if not documents:
        print("No TXT documents found.")
        return

    chunks = []
    metadata = []

    for document in documents:
        document_chunks = split_into_chunks(
            document["content"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

        for index, chunk in enumerate(document_chunks):
            chunks.append(chunk)

            metadata.append({
                "filename": document["filename"],
                "relative_path": document["relative_path"],
                "chunk_index": index,
                "text": chunk,
            })

    if not chunks:
        print("No valid text chunks were generated.")
        return

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")

    embeddings = embed_documents(chunks)

    store = VectorStore()
    store.save(embeddings, metadata)

    print("\nIndexing completed successfully.")
    print(f"Stored {len(metadata)} document chunks.")


def chat() -> None:
    """
    Start an interactive RAG session.
    """

    store = VectorStore()

    print("\nLoading vector index...")

    if not store.load():
        print("No vector index found. Index your documents first.")
        return

    retriever = Retriever(
        vector_store=store,
        top_k=TOP_K,
    )

    print("Vector index loaded.")
    print("RAG assistant ready.")
    print("Type 'exit' to return to the main menu.\n")

    while True:
        try:
            query = input("You: ").strip()

            if query.lower() in {"exit", "quit"}:
                break

            if not query:
                continue

            print("\nSearching documents...")

            results = retriever.retrieve(query)

            print("\nRetrieved sources:")

            for result in results:
                print(
                    f"- {result['filename']} "
                    f"(similarity: {result['similarity']:.4f})"
                )

            print("\nGenerating response...\n")

            response = generate_response(query, results)

            print(f"Assistant: {response}\n")

        except KeyboardInterrupt:
            print("\nReturning to main menu...")
            break

        except Exception as error:
            print(f"\nError: {error}\n")


def main() -> None:
    """
    Main application menu.
    """

    while True:
        print("\n================================")
        print("       LOCAL RAG ASSISTANT")
        print("================================")
        print("1. Index documents")
        print("2. Chat with documents")
        print("3. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "1":
            try:
                index_documents()
            except Exception as error:
                print(f"\nIndexing error: {error}")

        elif choice == "2":
            chat()

        elif choice == "3":
            print("Goodbye.")
            break

        else:
            print("Invalid option. Please try again.")


if __name__ == "__main__":
    main()
