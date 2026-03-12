# College Knowledge Assistant

Zero-hallucination RAG (Retrieval-Augmented Generation) for academic Q&A. Answers **only** from your uploaded documents, with citations. Fully local (Ollama) with a Next.js frontend.

## What it does

- Answers questions **only from your documents** (no external knowledge)
- Refuses to answer when context is missing or weak
- Source citations: `[Document name, page X]`
- Modes: **normal**, **exam** (concise), **eli12** (simple), **restaurant** (optional)
- Supports PDF, DOCX, TXT, MD
- Chat memory, document management, optional voice WebSocket

## Tech stack

| Layer      | Tool                          |
|-----------|-------------------------------|
| Frontend  | Next.js 14 (App Router)       |
| Backend   | FastAPI                       |
| Orchestration | LlamaIndex (or legacy RAG) |
| Vector DB | ChromaDB (persistent local store)      |
| Embeddings| sentence-transformers         |
| LLM       | Ollama (Llama3 / Mistral)     |

## Quick start

### Prerequisites

- Python 3.11+, Node.js 18+
- Ollama: [ollama.com](https://ollama.com)

### 1. Ollama

```bash
ollama pull llama3
# or: ollama pull mistral
ollama serve
```

### 2. Backend

```bash
pip install -r requirements.txt
cd backend

uvicorn main:app --reload --port 8000
```

### 3. Frontend

```bash
npm install
cd frontend-next
npm run dev
```

Open **http://localhost:3000**. API: **http://localhost:8000**.

Set `NEXT_PUBLIC_API_URL=http://localhost:8000` in `frontend-next/.env.local` if the backend is elsewhere.

---

## Project structure

```
college-rag-system/
├── backend/
│   ├── main.py              # FastAPI + WebSocket + lifespan
│   ├── config.py            # All settings (LLM, embeddings, flags)
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── retrieval.py         # Legacy Chroma retriever
│   ├── llm_handler.py       # Ollama + RAG prompts
│   ├── llamaindex_engine.py # LlamaIndex query engine (when USE_LLAMAINDEX)
│   ├── llama_settings.py    # Global LlamaIndex Settings (embed model + LLM)
│   └── test_system.py
├── frontend-next/           # Next.js 14 UI
├── data/
│   ├── uploads/
│   ├── vectordb/            # Chroma persistence
│   └── chat_history/
└── requirements.txt
└── README.md
```

---

## Config (`backend/config.py`)

- **LLM**: `MODEL_NAME`, `OLLAMA_BASE_URL`, `TEMPERATURE`, `MAX_TOKENS`
- **Embeddings**: `EMBEDDING_MODEL`, `EMBEDDING_DEVICE`
- **Chunking**: `CHUNK_SIZE` (400), `CHUNK_OVERLAP` (50), `MIN_CHUNK_SIZE` (10)
- **Retrieval**: `TOP_K_RETRIEVAL` (5), `MIN_RELEVANCE_FOR_ANSWER` (0.35)
- **Features**: `USE_LLAMAINDEX` (True), `ENABLE_RESTAURANT_VERTICAL` (False), `VECTOR_STORE_TYPE` ("chroma")

LlamaIndex is initialized once per backend process via `llama_settings.py` and the FastAPI lifespan hook in `main.py`, so the embedding model and LLM are not reloaded on every upload or query.

Refusal messages and system prompts are in `config.py`; tune `MIN_RELEVANCE_FOR_ANSWER` if the system refuses too often (lower) or still answers off-topic (raise).

---

## API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST   | `/upload` | Upload documents (multipart) |
| POST   | `/query`  | Ask question (JSON: `query`, `mode`, `conversation_id`, `top_k`) |
| GET    | `/stats`  | Chunks, documents, model name |
| GET    | `/health` | Backend + vector store status |
| DELETE | `/documents/{filename}` | Remove one document |
| POST   | `/clear`  | Clear all documents and conversations |
| DELETE | `/conversation/{id}` | Delete one conversation |
| WS     | `/ws/voice` | Voice pipeline: send `{"type":"query","text":"..."}` (see Voice) |

---

## Anti-hallucination (Phase 1)

- **Relevance threshold**: If best retrieval score &lt; `MIN_RELEVANCE_FOR_ANSWER`, the system refuses and does not call the LLM.
- **Refusals**: No documents loaded; no relevant docs; low relevance (configurable messages in `config.py`).
- **Prompts**: Context-only, required citations, explicit “I don’t have information about this in the provided documents” when the answer isn’t in context.

**Tests:** `python -m pytest backend/test_system.py::TestPhase1AntiHallucination -v`

---

## Restaurant vertical (optional)

Set `ENABLE_RESTAURANT_VERTICAL = True` and send `mode: "restaurant"` in `/query`. Uses `RESTAURANT_SYSTEM_PROMPT` (menu/hours/policies, context-only). Add a “Restaurant” mode button in the Next.js UI to use it.

---

## Voice (optional)

WebSocket **`/ws/voice`**:

- Send: `{"type": "query", "text": "your question", "mode": "normal", "top_k": 5}`
- Receive: `{"type": "chunk", "content": "…"}` (streamed), then `{"type": "done", "answer": "…", "sources": […]}` or `{"type": "error", "message": "…"}`
- Optional: `{"type": "ping"}` / `{"type": "pong"}`

Ready for a Bland.ai (or similar) STT/TTS pipeline: send transcribed text in `query.text`, use streamed chunks for low-latency TTS.

---

## Deployment (summary)

- **Security**: Auth, rate limiting, HTTPS, CORS, input validation.
- **Run**: Backend (uvicorn/gunicorn), frontend (Next.js build + start), Ollama.
- **Data**: Back up `data/` (uploads, vectordb, chat_history).

---

## Troubleshooting

- **Backend 500**: Check logs; ensure Ollama is running (`ollama serve`, `curl http://localhost:11434/api/tags`).
- **No results**: `GET /stats` — confirm `total_chunks` &gt; 0; check `data/vectordb/`.
- **Frontend can’t reach API**: Set `NEXT_PUBLIC_API_URL` and CORS in backend.

---

## License

MIT — educational and commercial use.
