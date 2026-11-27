# Technical Knowledge RAG API

A Retrieval-Augmented Generation (RAG) API built with FastAPI and
Sentence Transformers. It retrieves relevant passages from a
50-passage technical knowledge base covering five domains.

## Technology Stack

- Python
- FastAPI
- Sentence Transformers
- all-MiniLM-L6-v2 embedding model
- BM25 lexical retrieval
- NumPy
- Docker

## Knowledge Domains

1. Distributed Systems
2. Machine Learning
3. Databases
4. Networking
5. Security

## API Endpoints

### GET /

Returns service status and knowledge base size.

### GET /health

Returns health status and embedding model information.

### POST /query

Request:

    {
      "question": "How does Raft achieve consensus?",
      "top_k": 3
    }

Response:

    {
      "answer": "Raft consensus requires a quorum of 3 nodes to commit a log entry.",
      "sources": [0],
      "scores": [0.83],
      "confidence": 0.84
    }

The API returns a null answer with empty sources and scores when
the question cannot be answered reliably from the knowledge base.

## Run Locally

    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8000

API documentation:

    http://localhost:8000/docs

## Run with Docker

Build:

    docker build -t technical-rag-api .

Run:

    docker run -p 8000:7860 technical-rag-api

## CORS

The API allows cross-origin requests using:

    Access-Control-Allow-Origin: *

## Knowledge Base

The knowledge base is stored in `knowledge_base.json` and contains
50 technical passages across five domains.
