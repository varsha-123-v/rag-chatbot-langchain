"""Pydantic request and response models for the FastAPI RAG Chatbot API."""

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    file_name: str
    page_number: int | None = None
    chunk_id: int | None = None
    extraction_method: str | None = None
    score: float | None = None
    snippet: str = ""


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: str = Field(default="default", min_length=1, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=12)
    file_name_filter: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    question: str
    standalone_query: str
    answer: str
    sources: list[SourceItem]
    latency_ms: float


class SearchResponse(BaseModel):
    question: str
    results: list[SourceItem]
    latency_ms: float


class UploadResponse(BaseModel):
    file_name: str
    pages_loaded: int
    pages_with_text: int
    chunks_indexed: int
    collection_name: str
    message: str


class ClearChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=100)


class DocumentSummary(BaseModel):
    file_name: str
    chunks: int
    pages: int
    extraction_methods: list[str]


class DocumentsResponse(BaseModel):
    collection_name: str
    total_files: int
    total_chunks: int
    documents: list[DocumentSummary]


class HealthResponse(BaseModel):
    status: str
    embedding_provider: str
    llm_provider: str
    qdrant_mode: str
    collection_name: str
    total_chunks: int
