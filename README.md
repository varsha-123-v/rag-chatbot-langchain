# Conversational RAG Chatbot (LangChain + Qdrant + FastAPI)

A modular, industry-style **Conversational RAG (Retrieval-Augmented Generation) Chatbot** built with **LangChain (`1.x`)**, **Qdrant Vector Database**, **FastAPI**, local **OCR fallback**, and a built-in **Web UI**.

Upload PDFs, text, or Markdown documents, ask natural-language questions (including follow-ups), and get concise, grounded answers with **exact file & page citations**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion Pipeline"]
        D["PDF / TXT / MD"] --> L["PyPDFLoader / TextLoader\n(+ Cached OCR Fallback)"]
        L --> S["RecursiveCharacterTextSplitter\n(800 chars, 150 overlap)"]
        S --> E["Embeddings\n(Local HF or OpenAI)"]
        E --> V[("Qdrant Vector DB\n(Local or Cloud)")]
    end

    subgraph Chat["Conversational RAG Pipeline"]
        U["User Question + Chat History"] --> RW["Follow-up Query Rewriter"]
        RW --> R["LangChain Retriever\n(score_threshold + metadata filter)"]
        R <--> V
        R --> P["Grounded System Prompt\n+ Context Injection"]
        P --> LLM["Chat Model\n(Groq / OpenAI / Gemini)"]
        LLM --> OUT["Concise Answer + Source Citations"]
    end
```

---

## Features

- **Multi-format Document Ingestion (`.pdf`, `.txt`, `.md`)** — processes **all pages** of uploaded PDFs using `PyPDFLoader` / `TextLoader`.
- **Automatic Local OCR Fallback** — detects image-only/flattened PDF pages (`0` selectable characters), runs local **`PyMuPDF` + `RapidOCR`**, and caches extracted text per page in `.cache/ocr/`.
- **Smart Chunking with Metadata** — `RecursiveCharacterTextSplitter` preserves `file_name`, `page_number`, `chunk_id`, `start_index`, and `extraction_method`.
- **Switchable Embeddings (`EMBEDDING_PROVIDER`)**:
  - `local` (default, free/offline): `sentence-transformers/all-MiniLM-L6-v2` (384 dims)
  - `openai`: `text-embedding-3-small` (1536 dims)
- **Qdrant Vector Store** — local `.qdrant/` storage for development, or **Qdrant Cloud** via `QDRANT_URL` + `QDRANT_API_KEY`. Uses deterministic UUID5 IDs so re-indexing updates instead of creating duplicates.
- **Relevance-Filtered Retrieval** — supports `similarity`, `mmr`, and `similarity_score_threshold` (default `0.25`) plus per-document metadata filtering.
- **Modern LCEL RAG Chain** — built with `RunnableParallel`, `RunnablePassthrough`, and `StrOutputParser` (zero deprecated APIs). Returns concise grounded answers and hides misleading sources when no answer is found.
- **Conversational Memory** — per-session `HumanMessage` / `AIMessage` history (`MessagesPlaceholder`) with automatic follow-up question rewriting.
- **Switchable LLMs (`LLM_PROVIDER`)**:
  - `groq` (`openai/gpt-oss-20b`, free developer tier)
  - `openai` (`gpt-4o-mini`)
  - `gemini` (`gemini-2.5-flash`)
- **FastAPI Backend + Built-in Web UI** — drag-and-drop upload, document filter, latency readout, expandable source citation cards, and a **Vector Search** mode that works with `$0` LLM credits.
- **Deployment Ready** — includes `Dockerfile`, `.dockerignore`, `.env.example`, and a full [DEPLOYMENT.md](DEPLOYMENT.md) guide.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Core Framework | `langchain`, `langchain-core`, `langchain-text-splitters` | Prompts, LCEL chains, `Document` model, retrievers, text splitting |
| Integrations | `langchain-openai`, `langchain-groq`, `langchain-huggingface`, `langchain-qdrant`, `langchain-community` | Provider adapters for LLMs, embeddings, Qdrant, and PDF loaders |
| Vector Database | `qdrant-client` (local or Qdrant Cloud) | Vector storage, cosine similarity search, payload filtering |
| Embeddings | `sentence-transformers` / OpenAI Embeddings | Converts text chunks and queries into dense vectors |
| PDF & OCR | `pypdf`, `pymupdf`, `rapidocr-onnxruntime` | Native text extraction with local OCR fallback |
| API & UI | `fastapi`, `uvicorn`, `python-multipart`, HTML/CSS/JS | REST API, Swagger docs, and built-in chat interface |
| Config & Testing | `python-dotenv`, `unittest` / `pytest`, `httpx` | Environment secrets, unit tests, and retrieval evaluation |

---

## Project Structure

```text
rag-chatbot/
├── data/                        # Source PDFs/documents (ignored by Git)
├── src/
│   ├── config.py                # Centralized .env settings
│   ├── ingestion/
│   │   ├── loader.py            # PyPDFLoader + TextLoader + cached OCR fallback
│   │   ├── splitter.py          # RecursiveCharacterTextSplitter
│   │   └── inspect_chunks.py    # Interactive terminal chunk inspector
│   ├── embeddings/
│   │   └── embedder.py          # Switchable local (HuggingFace) / OpenAI embeddings
│   ├── vectorstore/
│   │   └── qdrant_store.py      # Qdrant local/cloud client & deduplicated indexing
│   ├── retrieval/
│   │   ├── retriever.py         # LangChain retriever, filters & source formatter
│   │   └── rag_chain.py         # LCEL RAG pipeline returning answer + sources
│   ├── chatbot/
│   │   ├── llm.py               # Switchable Groq / OpenAI / Gemini chat models
│   │   └── memory.py            # Per-session chat history & query rewriting
│   └── api/
│       ├── schemas.py           # Pydantic request/response models
│       ├── main.py              # FastAPI server & endpoints
│       └── static/index.html    # Built-in Web UI
├── tests/
│   ├── test_pipeline.py         # Unit tests (loading, splitting, Qdrant, RAG, memory)
│   └── evaluate_retrieval.py    # Baseline retrieval accuracy & latency script
├── .env.example                 # Safe environment variable template
├── .gitignore                   # Protects .env, .venv/, .qdrant/, .cache/, data/*
├── .dockerignore
├── Dockerfile
├── requirements.txt
├── DEPLOYMENT.md                # Step-by-step cloud deployment guide
└── README.md
```

---

## Quick Start (Local)

### 1. Create & activate virtual environment (Python 3.11+)
```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
*(Or use standard `py -3.12 -m venv .venv` and `pip install -r requirements.txt`.)*

### 2. Configure environment variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and add your chosen LLM provider key:
```env
EMBEDDING_PROVIDER=local
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
```
*(To use OpenAI instead, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=sk-...`. Never commit `.env`!)*

### 3. Index your documents (optional CLI step)
Drop selectable-text PDFs (or `.txt` / `.md` files) into `data/` and run:
```powershell
python -m src.vectorstore.qdrant_store
```
*(You can also upload documents directly from the Web UI sidebar!)*

### 4. Start the FastAPI server + Web UI
```powershell
$env:HF_HUB_OFFLINE="1"   # optional: skips HuggingFace update check once model is cached
uvicorn src.api.main:app --reload
```
Open:
- **Web Chat UI:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serves the built-in Web Chat UI |
| `GET` | `/health` | Service status, active providers, Qdrant mode & chunk count |
| `GET` | `/documents` | Lists indexed files with page & chunk counts |
| `POST` | `/upload` | Uploads, extracts (with OCR fallback), chunks, embeds & indexes a file |
| `POST` | `/search` | Raw Qdrant semantic vector search with cosine scores (no LLM call) |
| `POST` | `/chat` | Full conversational RAG (follow-up rewrite → retrieve → answer + sources) |
| `POST` | `/chat/clear` | Clears chat history for a given `session_id` |

---

## Verified Tests & Baseline Metrics

Run unit tests and the retrieval evaluation script:
```powershell
python -m unittest discover -s tests -v
python -m tests.evaluate_retrieval
```

Actual measured results on the local Qdrant collection:
- **Unit tests (`tests/test_pipeline.py`):** `7/7 passed` in `0.059s` (`0` LangChain deprecation warnings)
- **Retrieval baseline (`tests/evaluate_retrieval.py`, `top_k=3`):**
  - Top-1 File Accuracy: **`3/3 (100%)`**
  - File Hit@3: **`3/3 (100%)`**
  - Keyword Hit@3: **`3/3 (100%)`**
  - Average Retrieval Latency: **`11.0 ms`**
- **Live Groq (`openai/gpt-oss-20b`) end-to-end checks:**
  - Direct PDF fact extraction (`What is the BSE Scrip Code?`) → `540005` (`annual_report.pdf`, Page 1)
  - Policy Q&A (`How many paid vacation days do employees get?`) → `20 paid vacation days per calendar year`
  - Follow-up query rewrite (`Can unused ones be carried forward?` → `"Are unused paid vacation days allowed to be carried forward to the next year?"`) → `up to 5 unused vacation days`
  - Hallucination test (`What is the CEO's favorite movie?`) → `"I could not find this information in the provided documents."`

---

## Practical Tips & Notes

- **Prefer native selectable-text PDFs:** `pypdf` extracts hundreds of pages in seconds with exact text. Flattened "Print to PDF" or scanned image PDFs fall back to local CPU OCR, which works well for short PDFs (e.g., 14-page handbook) but is slow for 200+ image-only pages.
- **Switching topics in chat:** Click **Clear Conversation** when starting a completely unrelated question so chat history doesn't rewrite acronyms (like `"IT"`) into pronouns (`"its"`).
- **Important:** Do **not** run `python -m src.vectorstore.qdrant_store` while `uvicorn` is running against the same local `.qdrant/` folder (local Qdrant uses an exclusive file lock). Use the UI **Upload** button while the server is running, or deploy with **Qdrant Cloud**.

---

## Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for step-by-step instructions to deploy with **Qdrant Cloud** + **Render / Hugging Face Spaces / Railway / Docker**.
