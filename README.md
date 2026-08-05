# RAG System

A local Retrieval-Augmented Generation system. Upload documents, ask questions, get answers cited directly from your files. Runs entirely on your machine with Ollama.

## Tech Stack

- **Backend:** FastAPI + LlamaIndex
- **Frontend:** Next.js 14 + Tailwind CSS
- **Vector DB:** ChromaDB (persistent, local)
- **Embeddings:** nomic-embed-text (via Ollama)
- **LLM:** qwen3:8b (via Ollama)

## Quick Start

### Prerequisites

- Python 3.11+, Node.js 18+
- [Ollama](https://ollama.com) installed and running

### 1. Pull models

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

### 2. Backend

```bash
pip install -r requirements.txt
cd backend
start.bat
```

> **Windows note:** Always start the backend with `start.bat` (or `.\start.ps1`). This launches uvicorn through the project's `.venv` Python explicitly, so the server uses the right packages. Plain `uvicorn main:app` can accidentally resolve to a different Python environment (e.g. a global or agent venv) that is missing project dependencies.

### 3. Frontend

```bash
cd frontend-next
npm install
npm run dev
```

Open **http://localhost:3000**. API: **http://localhost:8000**.

## How It Works

1. **Upload** documents (PDF, DOCX, TXT, MD)
2. Documents are **chunked** and **embedded** into vectors
3. Vectors are stored in **ChromaDB** for fast similarity search
4. On query, relevant chunks are **retrieved** using hybrid search — vector similarity plus a keyword/term-overlap pass so exact-mention chunks always surface — and fed to the LLM
5. LLM generates an answer **only from those chunks**, with source citations

## Anti-Hallucination

- If no documents are loaded, the system refuses to answer
- If retrieved chunks score below the relevance threshold (0.35), the system refuses
- Every answer includes citations: `[Document name, page X]`
- System prompts are context-first: answer from the documents, cite every claim, never invent facts — and only say "I don't have information about this in the provided documents." when the material genuinely doesn't cover the question

## API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/upload` | Upload documents |
| POST | `/query` | Ask a question |
| GET | `/stats` | Document/chunk counts |
| GET | `/health` | System status |
| DELETE | `/documents/{filename}` | Remove a document |
| POST | `/clear` | Clear all documents |
| DELETE | `/conversation/{id}` | Delete a conversation |

## Configuration

All settings are in `backend/config.py`. Key options:

- `MODEL_NAME` — LLM model (default: `qwen3:8b`)
- `EMBEDDING_MODEL` — embedding model (default: `nomic-embed-text`)
- `CHUNK_SIZE` — tokens per chunk (default: 400)
- `MIN_RELEVANCE_FOR_ANSWER` — refusal threshold (default: 0.35)

## Running Tests

```bash
cd backend
pytest test_system.py -v
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'PyPDF2'` | uvicorn resolved to the wrong Python env. Start with `start.bat`, never bare `uvicorn`. |
| Documents disappear after restarting the backend | Vector data is persisted in `data/vectordb/` (now via `chromadb.PersistentClient`). If it's missing, re-upload your documents. |
| "I don't have information about this in the provided documents." | That's the grounded-answer behavior when the docs genuinely don't contain the answer. Rephrase or upload more relevant material. |
| Answers are incomplete or miss an exact mention | Retrieval is hybrid (vector + keyword), so exact-mention chunks should surface. If a specific line is still missed, ask using its wording (e.g. "sessional test-2") — or increase `TOP_K_RETRIEVAL` in `backend/config.py` (default 8). |
| Answer repeats or re-answers an earlier question | Each message is answered independently — previous conversation turns are never injected into the prompt. This was fixed; make sure the backend restarted. |
| Typos in the query cause a miss | Lexical matching tolerates typos within 1 edit distance (e.g. "testt" → "test"), so minor typos still find the right chunk. |
| Slow first answer | The first query loads the model into memory. `qwen3:8b` is an 8B model — on CPU it can take 10-30s per answer. Try a smaller model (`MODEL_NAME` in `backend/config.py`) if needed. |
| Frontend can't connect to backend | Set `NEXT_PUBLIC_API_URL=http://localhost:8000` in `frontend-next/.env.local`. |

## License

MIT
