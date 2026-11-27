from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag import rag_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("RAG API started successfully")
    yield
    print("RAG API shutting down")


app = FastAPI(
    title="Technical Knowledge RAG API",
    description="Semantic retrieval and evidence-based question answering",
    version="1.0.0",
    lifespan=lifespan
)


# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )


class QueryResponse(BaseModel):
    answer: str | None
    sources: list[int]
    scores: list[float]
    confidence: float


@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Technical Knowledge RAG API",
        "passages": len(rag_engine.passages)
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "knowledge_base_size": len(rag_engine.passages),
        "embedding_model": "all-MiniLM-L6-v2"
    }


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):

    try:
        result = await run_in_threadpool(
            rag_engine.query,
            request.question,
            request.top_k
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Internal retrieval error"
        ) from exc
