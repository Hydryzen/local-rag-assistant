# Local RAG Assistant

A local Retrieval-Augmented Generation (RAG) assistant built with Python, Qwen, NumPy, and FastAPI.


## Features

- Local document ingestion from TXT files.
- Text chunking with configurable overlap.
- Semantic embeddings using Qwen3-Embedding.
- Vector similarity search using NumPy and cosine similarity.
- Context-grounded response generation using Qwen3.5.
- REST API built with FastAPI.
- Interactive command-line interface.
- Automatic API documentation through Swagger UI.

## Architecture

```text
Documents (.txt)
       |
       v
Document Loader
       |
       v
Text Chunking
       |
       v
Qwen Embeddings
       |
       v
NumPy Vector Store
       |
       v
Semantic Retriever
       |
       v
Qwen3.5 Generator
       |
       v
Answer + Sources
```

The application uses a local NumPy-based vector store. It does not require an external vector database.

## Technology Stack

- Python
- llama-cpp-python
- Qwen3-Embedding
- Qwen3.5
- NumPy
- FastAPI
- Uvicorn
- Pydantic

## Project Structure

```text
local-rag-assistant/
├── app/
│   ├── api.py
│   ├── chunking.py
│   ├── config.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── main.py
│   ├── retriever.py
│   └── vector_store.py
├── assets/
│   ├── API-request.png
│   └── API-response.png
├── data/
├── documents/
│   ├── c.txt
│   ├── llamacpp.txt
│   └── python.txt
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.14 
- Git.
- Local GGUF model files.

The following models are expected:

- `Qwen3-Embedding-0.6B-Q8_0.gguf`
- `Qwen3.5-4B-Q4_K_M.gguf`

Place both models inside:

```text
~/Desktop/ia/qwen 3.5/
```

Alternatively, configure a custom model directory using the `MODEL_DIR` environment variable.

## Installation

Clone the repository:

```bash
git clone https://github.com/Hydryzen/local-rag-assistant.git
cd local-rag-assistant
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Make sure both GGUF models are available in the configured model directory.

## Usage

### 1. Index Documents

Place your `.txt` documents inside the `documents/` directory.

Run:

```bash
python -m app.main
```

Select option `1` to load documents, split them into chunks, generate embeddings, and save the local vector index.

### 2. Command-Line Interface

Run:

```bash
python -m app.main
```

Select option `2` to start an interactive RAG session.

### 3. REST API

Start the API server:

```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

#### Chat Endpoint

`POST /chat`

Request:

```json
{
  "question": "What is the difference between Python and C memory management?"
}
```

Response:

```json
{
  "answer": "Python uses automatic memory management, while C requires manual memory allocation and deallocation.",
  "sources": [
    {
      "filename": "python.txt",
      "similarity": 0.62
    },
    {
      "filename": "c.txt",
      "similarity": 0.57
    }
  ]
}
```

The response format above is illustrative; actual answers and similarity scores depend on the documents and query.

## API Demonstration

The following screenshots demonstrate the REST API through Swagger UI.

### API Request

![API Request](assets/API-request.png)

### API Response

![API Response](assets/API-response.png)


