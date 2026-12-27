# Conversational RAG Chatbot (LangChain + Qdrant + FastAPI)

A modular, production-ready **Conversational RAG (Retrieval-Augmented Generation) Chatbot** built with modern **LangChain (`1.x`)**, **Qdrant**, **FastAPI**, local **OCR fallback**, and a built-in **Web UI**.

## Features
- **Multi-format Document Loading** (`.pdf`, `.txt`, `.md`) with **automatic local OCR fallback** (`PyMuPDF` + `RapidOCR`) and disk-cached OCR results (`.cache/ocr/`).
- **Text Splitting** using `RecursiveCharacterTextSplitter` with metadata preservation (`file_name`, `page_number`, `chunk_id`, `start_index`, `extraction_method`).
- **Switchable Embeddings** via `EMBEDDING_PROVIDER`:
  - `local` (default, free/offline `sentence-transformers/all-MiniLM-L6-v2`, 384 dims)
  - `openai` (`text-embedding-3-small`, 1536 dims)
- **Qdrant Vector Database** — local on-disk (`.qdrant/`) for dev, or **Qdrant Cloud** via `QDRANT_URL` + `QDRANT_API_KEY`. Includes deterministic UUID5 IDs to prevent duplicate chunks on re-index.
- **LCEL RAG Chain** (`RunnableParallel` + `RunnablePassthrough` + `StrOutputParser`) grounded strictly in retrieved context, returning **both** answers and source citations.
- **Conversational Memory** with per-session message history (`HumanMessage` / `AIMessage` + `MessagesPlaceholder`) and follow-up question rewriting.
- **FastAPI Backend + Built-in Web UI** — drag-and-drop file upload, document filtering, source citation cards, latency display, and a **Vector Search** mode (works with `$0` LLM credits).
- **Deployment Ready** with `Dockerfile`, `.dockerignore`, and `.env.example`.

## Project Structure

```text
rag-chatbot/
├── data/                        # Uploaded/local source documents (ignored by Git)
├── src/
│   ├── config.py                # Centralized .env configuration
│   ├── ingestion/
│   │   ├── loader.py            # PyPDFLoader + TextLoader + cached OCR fallback
│   │   ├── splitter.py          # RecursiveCharacterTextSplitter
│   │   └── inspect_chunks.py    # Interactive terminal chunk inspector
│   ├── embeddings/
│   │   └── embedder.py          # HuggingFace (local) / OpenAI embeddings
│   ├── vectorstore/
│   │   └── qdrant_store.py      # Qdrant local/cloud storage & deduplicated indexing
│   ├── retrieval/
│   │   ├── retriever.py         # LangChain retriever + metadata filter + formatter
│   │   └── rag_chain.py         # LCEL RAG pipeline returning answers + sources
│   ├── chatbot/
│   │   ├── llm.py               # Switchable OpenAI / Gemini / Groq chat models
│   │   └── memory.py            # Per-session history & follow-up query rewriting
│   └── api/
│       ├── schemas.py           # Pydantic API contracts
│       ├── main.py              # FastAPI endpoints
│       └── static/index.html    # Built-in Web UI
├── tests/
│   ├── test_pipeline.py         # Unit & FastAPI endpoint tests
│   └── evaluate_retrieval.py    # Retrieval accuracy & latency benchmark script
├── Dockerfile
├── .env.example
└── requirements.txt
```

## Quick Start (Local)

1. **Create & activate virtual environment**
   ```powershell
   uv venv .venv --python 3.12
   .\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```

2. **Configure environment variables**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and add your API key (`OPENAI_API_KEY`, or set `LLM_PROVIDER=gemini`/`groq` with the corresponding key).

3. **Run the Web UI + FastAPI Server**
   ```powershell
   uvicorn src.api.main:app --reload
   ```
   Open **http://127.0.0.1:8000** in your browser!
   API docs (Swagger): **http://127.0.0.1:8000/docs**

4. **Index existing PDFs from `data/` (optional CLI)**
   ```powershell
   python -m src.vectorstore.qdrant_store
   ```

## Testing & Evaluation (Stage 10)

```powershell
python -m pytest -v
python -m tests.evaluate_retrieval
```

## Deployment (Render / Railway / Hugging Face Spaces)

1. Create a free cluster on **Qdrant Cloud** and copy `QDRANT_URL` and `QDRANT_API_KEY`.
2. Push this repo to GitHub (`.env`, `.venv/`, `.qdrant/`, `.cache/`, and `data/*` are ignored).
3. Deploy using the included `Dockerfile` on **Render**, **Railway**, or **Hugging Face Spaces**.
4. Set environment variables in your host dashboard:
   - `EMBEDDING_PROVIDER=local` (or `openai`)
   - `LLM_PROVIDER=openai` (or `gemini` / `groq`) + matching API key
   - `QDRANT_URL=...`
   - `QDRANT_API_KEY=...`
   - `QDRANT_COLLECTION_NAME=rag_documents`
