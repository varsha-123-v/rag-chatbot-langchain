"""Stage 9: FastAPI backend serving both REST endpoints and the built-in Web UI."""

import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from qdrant_client.http import models as qdrant_models

from src import config
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    ClearChatRequest,
    DocumentsResponse,
    DocumentSummary,
    HealthResponse,
    SearchResponse,
    SourceItem,
    UploadResponse,
)
from src.chatbot.llm import get_chat_model
from src.chatbot.memory import ConversationalRAGChatbot, SessionHistoryStore
from src.embeddings.embedder import get_embedding_model
from src.ingestion.loader import SUPPORTED_EXTENSIONS, load_single_file
from src.ingestion.splitter import split_documents
from src.retrieval.retriever import build_retriever
from src.vectorstore.qdrant_store import (
    get_qdrant_client,
    get_vector_store,
    index_documents,
    list_indexed_files,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _sanitize_filename(filename: str) -> str:
    """Keep only a safe basename for uploaded files."""
    name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "uploaded_document.pdf"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources once on startup and close Qdrant cleanly on shutdown."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    app.state.embeddings = get_embedding_model()
    app.state.qdrant_client = get_qdrant_client(path=config.QDRANT_PATH)
    app.state.history_store = SessionHistoryStore(max_messages=config.MAX_HISTORY_MESSAGES)

    # Try initializing the LLM; allow server to start even if API key/credits aren't configured yet
    app.state.llm = None
    app.state.llm_error = None
    try:
        app.state.llm = get_chat_model()
    except Exception as exc:
        app.state.llm_error = str(exc)

    yield

    app.state.qdrant_client.close()


app = FastAPI(
    title="Conversational RAG Chatbot API",
    description="LangChain + Qdrant + FastAPI conversational RAG chatbot with OCR fallback and source citations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(index_file)


@app.get("/health", response_model=HealthResponse)
def health_check():
    client = app.state.qdrant_client
    collection = config.QDRANT_COLLECTION_NAME
    total_chunks = 0
    if client.collection_exists(collection):
        total_chunks = client.count(collection_name=collection, exact=True).count

    return HealthResponse(
        status="ok",
        embedding_provider=config.EMBEDDING_PROVIDER,
        llm_provider=config.LLM_PROVIDER,
        qdrant_mode="cloud" if config.QDRANT_URL else "local",
        collection_name=collection,
        total_chunks=total_chunks,
    )


@app.get("/documents", response_model=DocumentsResponse)
def get_documents():
    files = list_indexed_files(
        client=app.state.qdrant_client,
        collection_name=config.QDRANT_COLLECTION_NAME,
    )
    total_chunks = sum(item["chunks"] for item in files)
    return DocumentsResponse(
        collection_name=config.QDRANT_COLLECTION_NAME,
        total_files=len(files),
        total_chunks=total_chunks,
        documents=[DocumentSummary(**item) for item in files],
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    destination = config.DATA_DIR / safe_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")

    destination.write_bytes(content)

    try:
        docs = load_single_file(destination, use_ocr=True)
        pages_with_text = sum(1 for d in docs if d.page_content.strip())
        chunks = split_documents(
            docs,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No readable text could be extracted from the uploaded file.",
            )

        index_documents(
            documents=chunks,
            embeddings=app.state.embeddings,
            collection_name=config.QDRANT_COLLECTION_NAME,
            client=app.state.qdrant_client,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {exc}") from exc

    return UploadResponse(
        file_name=safe_name,
        pages_loaded=len(docs),
        pages_with_text=pages_with_text,
        chunks_indexed=len(chunks),
        collection_name=config.QDRANT_COLLECTION_NAME,
        message=f"Successfully indexed '{safe_name}' ({len(chunks)} chunks).",
    )


@app.post("/search", response_model=SearchResponse)
def semantic_search(request: ChatRequest):
    """Run semantic vector search in Qdrant without calling the LLM (works with $0 API credits)."""
    start = time.perf_counter()
    k = request.top_k or config.RETRIEVER_K

    vector_store = get_vector_store(
        embeddings=app.state.embeddings,
        collection_name=config.QDRANT_COLLECTION_NAME,
        client=app.state.qdrant_client,
    )

    query_filter = None
    if request.file_name_filter:
        query_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="metadata.file_name",
                    match=qdrant_models.MatchValue(value=request.file_name_filter),
                )
            ]
        )

    results = vector_store.similarity_search_with_score(
        query=request.question,
        k=k,
        filter=query_filter,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    items = [
        SourceItem(
            file_name=doc.metadata.get("file_name", "unknown"),
            page_number=doc.metadata.get("page_number"),
            chunk_id=doc.metadata.get("chunk_id"),
            extraction_method=doc.metadata.get("extraction_method"),
            score=round(float(score), 4),
            snippet=doc.page_content[:500].strip(),
        )
        for doc, score in results
    ]

    return SearchResponse(
        question=request.question,
        results=items,
        latency_ms=round(elapsed_ms, 1),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Run full conversational RAG (rewrite follow-up -> Qdrant retrieve -> LLM answer + sources)."""
    if app.state.llm is None:
        try:
            app.state.llm = get_chat_model()
            app.state.llm_error = None
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"LLM not ready: {exc}. Try Semantic Search mode or configure LLM API credentials.",
            ) from exc

    start = time.perf_counter()
    k = request.top_k or config.RETRIEVER_K

    retriever, _ = build_retriever(
        embeddings=app.state.embeddings,
        search_type=config.RETRIEVER_SEARCH_TYPE,
        k=k,
        score_threshold=config.RETRIEVER_SCORE_THRESHOLD,
        file_name_filter=request.file_name_filter,
        collection_name=config.QDRANT_COLLECTION_NAME,
        client=app.state.qdrant_client,
    )

    bot = ConversationalRAGChatbot(
        retriever=retriever,
        llm=app.state.llm,
        history_store=app.state.history_store,
    )

    try:
        reply = bot.chat(question=request.question, session_id=request.session_id)
    except Exception as exc:
        err_msg = str(exc)
        status_code = 429 if "429" in err_msg or "quota" in err_msg.lower() or "credits" in err_msg.lower() else 500
        raise HTTPException(
            status_code=status_code,
            detail=f"LLM generation failed: {err_msg}",
        ) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    return ChatResponse(
        session_id=reply["session_id"],
        question=reply["question"],
        standalone_query=reply["standalone_query"],
        answer=reply["answer"],
        sources=[SourceItem(**s) for s in reply["sources"]],
        latency_ms=round(elapsed_ms, 1),
    )


@app.post("/chat/clear")
def clear_chat(request: ClearChatRequest):
    app.state.history_store.clear(request.session_id)
    return {"status": "cleared", "session_id": request.session_id}
