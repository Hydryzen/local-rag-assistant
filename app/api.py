
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import TOP_K
from app.vector_store import VectorStore
from app.retriever import Retriever
from app.generator import generate_response


app = FastAPI(
    title="Local RAG Assistant",
    description="A local Retrieval-Augmented Generation API.",
    version="1.0.0",
)

retriever = None


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question to ask the RAG assistant.",
    )


class Source(BaseModel):
    filename: str
    similarity: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.on_event("startup")
def load_vector_index():
    global retriever

    store = VectorStore()

    if store.load():
        retriever = Retriever(
            vector_store=store,
            top_k=TOP_K,
        )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "vector_index_loaded": retriever is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Vector index not loaded. Index documents first.",
        )

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:
        results = retriever.retrieve(question)

        answer = generate_response(question, results)

        sources = [
            Source(
                filename=result["filename"],
                similarity=result["similarity"],
            )
            for result in results
        ]

        return ChatResponse(
            answer=answer,
            sources=sources,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
