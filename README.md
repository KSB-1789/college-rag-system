# RAG System

A local **Retrieval-Augmented Generation (RAG)** platform. Upload any documents — research papers, technical documentation, manuals, reports, contracts, books, lecture notes — and ask questions in plain language. Answers are generated **only from your documents** and include citations showing exactly which file and page each claim came from.

Runs entirely on your machine with [Ollama](https://ollama.com). No cloud, no API keys, no data leaves your computer.

## What Is Retrieval-Augmented Generation (RAG)?

Large language models (LLMs) are trained on a snapshot of the public internet and have no knowledge of *your* documents. RAG closes that gap in three steps:

1. **Ingest** — your documents are read, split into chunks, and converted into vectors (see below).
2. **Retrieve** — when you ask a question, the most relevant chunks are pulled back from the vector store.
3. **Generate** — the LLM writes an answer using **only** those retrieved chunks as context, with citations.

Because the answer is built from retrieved evidence rather than the model's memory, RAG is accurate, up-to-date, and traceable. It also lets the model work with documents that never existed at training time.

## How It Works

### 1. Document ingestion

Uploaded files (PDF, DOCX, TXT, MD) are validated for type and size, saved to `data/uploads/`, and passed through `document_processor.py`:

- **PDF** → text extracted page-by-page via PyPDF2
- **DOCX** → paragraphs extracted via python-docx
- **TXT / MD** → read directly

### 2. Chunking

Documents are too large to feed an LLM whole, so each page's text is split into **chunks**:

- Text is split into meaningful lines (short lines like headers and page numbers are discarded, preserving table rows and paragraph boundaries)
- Each line is tokenized and cut into chunks of `CHUNK_SIZE` (400) tokens with a `CHUNK_OVERLAP` (50) token overlap, so context isn't lost at chunk boundaries
- Chunks smaller than `MIN_CHUNK_SIZE` (10 tokens) are dropped

Each chunk keeps metadata: source file, page number, and chunk index.

### 3. Embeddings

Every chunk is passed through an embedding model (**nomic-embed-text** via Ollama), which converts the text into a high-dimensional numeric vector. Semantically similar texts produce similar vectors, regardless of exact wording.

### 4. Vector search

Vectors are stored in **ChromaDB** (a persistent, local vector store at `data/vectordb/`). On a query, the same embedding model converts your question into a vector and ChromaDB finds the nearest chunks using **cosine similarity**.

### 5. Hybrid retrieval

Vector search alone can miss exact mentions that score low on embedding distance, so retrieval is **hybrid**:

- **Vector pass** — `VectorIndexRetriever` fetches the top `TOP_K_RETRIEVAL` (8) most similar chunks
- **Lexical pass** — `_lexical_retrieve` scores every chunk by literal query-term overlap. Matching is punctuation-insensitive ("Part 5.2-A" matches "part 5.2-a") and typo-tolerant within 1 edit distance

The two result sets are merged, deduped, and the top 6 chunks are kept for generation.

### 6. Response generation

A mode-specific synthesizer (normal / concise) feeds the retrieved chunks to the LLM (**qwen3:8b** via Ollama) as context. The system prompt instructs the model to:

- Answer from the provided context first
- Cite every factual claim as `[Document name, page X]`
- Never invent facts, quotes, figures, or citations
- Say "I don't have information about this in the provided documents." when the material genuinely doesn't cover the question

### Anti-hallucination

- If no documents are loaded, the system refuses to answer
- If the best retrieved chunk scores below `MIN_RELEVANCE_FOR_ANSWER` (0.35), the system refuses
- Every answer includes source citations
- Previous conversation turns are never injected into the prompt — each message is answered independently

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
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # Windows
pip install -r requirements.txt                 # macOS / Linux
cd backend
start.bat   # or: .\start.ps1
```

> **Windows note:** Always start the backend with `start.bat` (or `.\start.ps1`). This launches uvicorn through the project's `.venv` Python explicitly, so the server uses the right packages. Plain `uvicorn main:app` can accidentally resolve to a different Python environment (e.g. a global or agent venv) that is missing project dependencies.

### 3. Frontend

```bash
cd frontend-next
npm install
npm run dev
```

Open **http://localhost:3000**. API: **http://localhost:8000**.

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
- `CHUNK_OVERLAP` — overlap between chunks (default: 50)
- `TOP_K_RETRIEVAL` — chunks fetched per query (default: 8)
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
| Documents disappear after restarting the backend | Vector data is persisted in `data/vectordb/` (via `chromadb.PersistentClient`). If it's missing, re-upload your documents. |
| "I don't have information about this in the provided documents." | That's the grounded-answer behavior when the docs genuinely don't contain the answer. Rephrase or upload more relevant material. |
| Answers are incomplete or miss an exact mention | Retrieval is hybrid (vector + keyword), so exact-mention chunks should surface. If a specific line is still missed, ask using its wording (e.g. "part 5.2-a") — or increase `TOP_K_RETRIEVAL` in `backend/config.py` (default 8). |
| Answer repeats or re-answers an earlier question | Each message is answered independently — previous conversation turns are never injected into the prompt. This was fixed; make sure the backend restarted. |
| Typos in the query cause a miss | Lexical matching tolerates typos within 1 edit distance (e.g. "mantainance" → "maintenance"), so minor typos still find the right chunk. |
| Slow first answer | The first query loads the model into memory. `qwen3:8b` is an 8B model — on CPU it can take 10-30s per answer. Try a smaller model (`MODEL_NAME` in `backend/config.py`) if needed. |
| Frontend can't connect to backend | Set `NEXT_PUBLIC_API_URL=http://localhost:8000` in `frontend-next/.env.local` (see `frontend-next/.env.local.example`). |

## License

MIT
