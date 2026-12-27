# Deployment Guide — Conversational RAG Chatbot

This guide walks you through deploying the chatbot publicly using:
- **Qdrant Cloud** (managed vector database — free tier available)
- **Groq / OpenAI / Gemini** (LLM API)
- **Render**, **Hugging Face Spaces**, or **Railway** (containerized via the included `Dockerfile`)

> **Why Qdrant Cloud instead of local `.qdrant/`?**
> Cloud web hosts use ephemeral disks that reset on redeploy, and local Qdrant uses an exclusive single-process file lock. Setting `QDRANT_URL` and `QDRANT_API_KEY` automatically switches [qdrant_store.py](src/vectorstore/qdrant_store.py) to Qdrant Cloud with **zero code changes**.

---

## Pre-Deployment Checklist

- [ ] Code is pushed to your GitHub repository (`main` branch).
- [ ] `.env`, `.venv/`, `.qdrant/`, `.cache/`, and `data/*` are **ignored** by `.gitignore`.
- [ ] You have an active LLM API key (`GROQ_API_KEY`, `OPENAI_API_KEY` with credits, or `GOOGLE_API_KEY`).
- [ ] Verify unit tests pass locally:
  ```powershell
  python -m unittest discover -s tests -v
  ```

---

## Step 1: Create a Free Qdrant Cloud Cluster

1. Sign up / log in at https://cloud.qdrant.io/
2. Create a new **Free** cluster (pick a region close to your app host).
3. Once the cluster is ready, copy:
   - **`QDRANT_URL`** (e.g., `https://xxxxxx.cloud.qdrant.io:6333`)
   - **`QDRANT_API_KEY`** (generated under **API Keys**)

*(The `rag_documents` collection is created automatically the first time you index/upload a document!)*

---

## Step 2: Optional — Test Docker Locally First

If you have Docker Desktop installed:
```powershell
docker build -t rag-chatbot .
docker run --rm -p 8000:8000 --env-file .env rag-chatbot
```
Open http://127.0.0.1:8000 and verify `/health` returns `{"status": "ok", ...}`.

---

## Step 3: Choose a Hosting Platform

### Option A: Render (Easiest GitHub + Docker Deploy)

1. Go to https://render.com/ and click **New → Web Service**.
2. Connect your GitHub repo (`rag-chatbot-langchain`) and select branch **`main`**.
3. Settings:
   - **Runtime:** `Docker` (Render automatically detects your `Dockerfile`)
   - **Root Directory:** leave blank (or `rag-chatbot` if the repo root contains a subfolder)
   - **Instance Type:** Start with **Standard / Starter** (note: `sentence-transformers` + `torch` + `rapidocr` need ~1–2 GB RAM; a 512 MB free instance may run out of memory during startup!)
   - **Health Check Path:** `/health`
4. Under **Environment Variables**, add:

| Key | Value |
|---|---|
| `PORT` | `8000` |
| `EMBEDDING_PROVIDER` | `local` *(or `openai` to save RAM!)* |
| `LLM_PROVIDER` | `groq` *(or `openai` / `gemini`)* |
| `GROQ_API_KEY` | `gsk_...` *(or matching provider key)* |
| `GROQ_CHAT_MODEL` | `openai/gpt-oss-20b` |
| `QDRANT_URL` | `https://your-cluster.cloud.qdrant.io:6333` |
| `QDRANT_API_KEY` | `your_qdrant_api_key` |
| `QDRANT_COLLECTION_NAME` | `rag_documents` |
| `CHUNK_SIZE` | `800` |
| `CHUNK_OVERLAP` | `150` |
| `RETRIEVER_SEARCH_TYPE` | `similarity_score_threshold` |
| `RETRIEVER_K` | `4` |
| `RETRIEVER_SCORE_THRESHOLD` | `0.25` |

5. Click **Create Web Service** and wait for the build to finish.

> **RAM-saving tip:** If deploying on a small 512 MB free tier, switch `EMBEDDING_PROVIDER=openai` (with a small OpenAI API credit balance) so the container doesn't load local PyTorch/HuggingFace weights into RAM!

---

### Option B: Hugging Face Spaces (Free 16 GB RAM CPU Tier!)

1. Go to https://huggingface.co/spaces and click **Create new Space**.
2. Choose:
   - **Space SDK:** `Docker` (Blank template)
   - **Hardware:** `CPU basic (free — 2 vCPU, 16 GB RAM)` *(great for local HuggingFace embeddings + RapidOCR!)*
3. Push this project to your Space's Git remote (or sync via GitHub Actions).
4. In **Space Settings → Variables and Secrets**, add:
   - **Variable:** `PORT` = `7860` *(Hugging Face Spaces routes traffic to port `7860`)*
   - **Variables:** `EMBEDDING_PROVIDER`, `LLM_PROVIDER`, `GROQ_CHAT_MODEL`, `QDRANT_COLLECTION_NAME`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVER_SEARCH_TYPE`, `RETRIEVER_K`, `RETRIEVER_SCORE_THRESHOLD`
   - **Secrets:** `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`
5. Wait for the Docker build to turn **Running**, then open the Space URL!

---

### Option C: Railway

1. Go to https://railway.app/ and click **New Project → Deploy from GitHub repo**.
2. Select `rag-chatbot-langchain` — Railway auto-detects `Dockerfile`.
3. Add the same Environment Variables table from Option A (Railway sets `PORT` automatically).
4. Under **Settings → Networking**, click **Generate Domain** to get a public HTTPS URL.

---

## Step 4: Post-Deployment Verification Checklist

After your service is live at `https://your-app-url`:

1. **`GET /health`** → confirms `"status": "ok"` and `"qdrant_mode": "cloud"`.
2. **`GET /docs`** → Swagger UI loads cleanly.
3. **Upload a document** from the Web UI sidebar → confirm chunk count increases in the top-right pill.
4. **Vector Search test** → ask a question and confirm relevant chunks + cosine scores appear.
5. **RAG Chat test** → ask a direct fact question and confirm a concise answer + source citation appears.
6. **Follow-up memory test** → ask a follow-up question referencing the previous answer (e.g., *"Can unused ones be carried forward?"*) and verify the rewritten query shown below the answer.
7. **Hallucination check** → ask an unrelated question (e.g., *"What is the CEO's favorite movie?"*) and confirm it replies *"I could not find this information in the provided documents."* with **0 fake source cards**.

---

## Common Deployment Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Container crashes / OOM on startup | `torch` + `all-MiniLM-L6-v2` exceeds 512 MB RAM | Use **Hugging Face Spaces (16 GB free RAM)**, upgrade to 1–2 GB RAM, or set `EMBEDDING_PROVIDER=openai` |
| `429 - You have no credits remaining` | OpenAI API account has `$0` balance | Switch `LLM_PROVIDER=groq` (free tier) or add OpenAI API credits |
| `Qdrant` lock error (`already accessed by another instance`) | Two processes opening local `.qdrant/` simultaneously | Use **Qdrant Cloud** (`QDRANT_URL` + `QDRANT_API_KEY`) |
| `Upload` fails with `No readable text` | Uploaded PDF is empty/corrupt | Verify PDF is non-empty and readable |
| Slow indexing on 200+ page PDF | Flattened/scanned image-only PDF running CPU OCR | Use the native selectable-text PDF whenever available |
| Mixing embeddings breaks search | Changed `EMBEDDING_PROVIDER` without re-indexing | Delete/recreate the Qdrant collection whenever changing embedding models (`384` vs `1536` dims) |

---

## Updating Your Deployed App

Every time you commit and push changes to `main`:
```powershell
git add .
git commit -m "Describe your change"
git push
```
Render, Railway, and auto-synced Spaces automatically rebuild and redeploy your latest version!
