# RAG System — Full Project Explanation

## What This Project Does

This is a **Retrieval-Augmented Generation (RAG)** system. It lets you upload documents (PDFs, Word docs, text files) and then ask questions about them. Instead of making up answers, the system searches through your documents, finds the relevant parts, and asks the LLM to answer based **only** on those parts. Every answer includes a citation showing exactly which document and page the information came from.

The entire system runs locally on your machine — no data is sent to any cloud service.

---

## Architecture Overview

```
┌─────────────────────────────────────────┐
│         Frontend (Next.js, port 3000)   │
│  ┌──────────────┐  ┌──────────────────┐ │
│  │ DocumentMgr  │  │     Chat UI      │ │
│  │  (upload,    │  │  (ask questions, │ │
│  │   delete,    │  │   see answers    │ │
│  │   list docs) │  │   with sources)  │ │
│  └──────┬───────┘  └────────┬─────────┘ │
└─────────┼───────────────────┼───────────┘
          │ HTTP requests     │
┌─────────▼───────────────────▼───────────┐
│         Backend (FastAPI, port 8000)     │
│                                          │
│  main.py  ──── routes + API logic       │
│     │                                    │
│     ├── document_processor.py           │
│     │     (PDF/DOCX/TXT → text chunks)  │
│     │                                    │
│     ├── llamaindex_engine.py            │
│     │     (orchestrates search + answer) │
│     │                                    │
│     ├── llama_settings.py               │
│     │     (one-time LLM/embedding init) │
│     │                                    │
│     └── conversation.py                 │
│           (chat history management)      │
└──────────────────┬──────────────────────┘
                   │
┌──────────────────▼──────────────────────┐
│         External Services (local)        │
│  ┌─────────────┐  ┌──────────────────┐  │
│  │   Ollama     │  │    ChromaDB      │  │
│  │  (LLM +     │  │  (vector store,  │  │
│  │  embeddings) │  │   persistent)    │  │
│  └─────────────┘  └──────────────────┘  │
└──────────────────────────────────────────┘
```

---

## File-by-File Breakdown

### Backend Files

| File | Lines | What It Does |
|------|-------|-------------|
| `main.py` | ~190 | **Entry point.** FastAPI app with all REST endpoints. Handles file uploads, queries, document deletion, conversation management. Initializes LlamaIndex on startup via the lifespan hook. |
| `config.py` | ~100 | **All settings in one place.** LLM model name, Ollama URL, chunking parameters, retrieval thresholds, system prompts for different modes, API settings. No logic — just constants. |
| `document_processor.py` | ~180 | **Document ingestion.** Extracts text from PDF (PyPDF2), DOCX (python-docx), TXT/MD files. Cleans whitespace and special characters. Chunks text by splitting into meaningful lines, then token-based chunking with overlap. Returns `DocumentChunk` objects with source file, page number, and metadata. |
| `llamaindex_engine.py` | ~300 | **RAG orchestration.** Manages the ChromaDB vector store (via `chromadb.PersistentClient`, so vectors survive restarts) and LlamaIndex index. Handles adding documents, deleting by source, clearing all data, and querying. The `query()` function uses **hybrid retrieval**: the current question is used as-is (previous turns are *never* mixed in, so a follow-up message never re-answers earlier ones), vector search runs over ChromaDB, and a **lexical pass** (`_lexical_retrieve`) scores chunks by query-term overlap so exact-mention chunks surface even when vector search ranks them low. Lexical matching is punctuation-insensitive and **typo-tolerant** (within 1 edit distance), so "Maintenance Guide 5.2" matches "maintenance-guide 5.2", "maintenance guide 5 2", or even a typo like "maintenance gide". It checks the relevance threshold, then synthesizes with a **mode-specific synthesizer** built from the system prompts in `config.py` (normal vs concise), each backed by its own LLM with a capped output length. |
| `llama_settings.py` | ~50 | **One-time LLM/embedding init.** Initializes LlamaIndex's global Settings with Ollama embedding model (nomic-embed-text) and LLM (qwen3:8b). `get_llm(mode)` builds an Ollama LLM with a capped context window (`num_ctx`) and output length (`num_predict`) — 1024 tokens for normal mode, 256 for concise — so answers are fast and bounded. Uses thread-safe singleton pattern so models are loaded once per process. |
| `conversation.py` | ~40 | **Chat history.** Simple `ConversationManager` class that stores user/assistant message pairs, enforces a max turn limit, and can export/import to JSON files. |
| `test_system.py` | ~150 | **Test suite.** Tests document processing (cleaning, chunking, file types), anti-hallucination logic (threshold checks, refusal messages), and conversation management. |

### Frontend Files

| File | What It Does |
|------|-------------|
| `src/app/page.tsx` | **Main page.** Two-column layout: document sidebar + chat area. Checks backend health on load. |
| `src/app/layout.tsx` | **Root layout.** Sets page title and metadata. |
| `src/app/globals.css` | **Dark theme.** CSS custom properties for colors + Tailwind imports. |
| `src/components/Chat.tsx` | **Chat interface.** Mode selector (normal/concise), message history, input form, and a **Clear chat** button that wipes local messages and deletes the conversation from the backend. Shows source citations below each answer. |
| `src/components/DocumentManager.tsx` | **Document sidebar.** Shows stats (chunk count, doc count), lists uploaded files, upload button, delete buttons. |
| `src/lib/api.ts` | **API client.** TypeScript functions for all backend endpoints (including `deleteConversation`) with proper types. |

---

## Data Flow

### Upload Flow

```
1. User selects files in DocumentManager.tsx
2. Frontend sends POST /upload with file data
3. main.py validates file type and size
4. Files saved to data/uploads/
5. document_processor.py extracts text and creates chunks
6. llamaindex_engine.py embeds chunks and stores in ChromaDB
7. Response returned with chunk counts per file
```

### Query Flow

```
1. User types question in Chat.tsx
2. Frontend sends POST /query with question + mode + conversation_id
3. main.py loads/saves the conversation (history is stored, but **not** fed back into retrieval or the LLM prompt)
4. llamaindex_engine.py:
   a. Uses the current question exactly as typed — no previous turns are
      prepended, so each message is answered independently and earlier
      answers are never repeated
   b. Hybrid retrieval:
      - vector search over ChromaDB for top-k similar chunks
      - lexical pass: scores chunks by query-term overlap (punctuation-insensitive,
        typo-tolerant within 1 edit distance) so exact mentions surface
      - merges both, dedupes by chunk id, keeps the top ~6 chunks
   c. Checks best relevance score against threshold (0.35)
   d. If score is too low → returns refusal message
   e. If score is OK → builds a mode-specific synthesizer
      (SYSTEM_PROMPT for normal, CONCISE_MODE_PROMPT for concise,
       with a matching LLM that caps output length)
   f. Synthesizer generates the answer from the retrieved chunks
5. LLM generates answer using ONLY the retrieved chunks
6. Response includes answer, source citations, conversation_id
7. Frontend displays answer with cited sources
```

### Chunking Strategy

Documents are chunked in two steps:
1. **Line splitting:** Text is split by newlines. Lines shorter than 20 characters are discarded (headers, page numbers, etc.)
2. **Token chunking:** Each meaningful line is tokenized and split into chunks of 400 tokens with 50-token overlap. Chunks smaller than 10 tokens are dropped.

This preserves table rows and paragraph boundaries while keeping chunks at a manageable size for the LLM.

---

## Key Design Decisions

### Why LlamaIndex?

LlamaIndex is an industry-standard framework for RAG. It handles:
- Vector store management (ChromaDB integration)
- Retrieval (finding relevant chunks)
- Response synthesis (generating answers from context)
- Index persistence (saving/loading)

Using it instead of a custom pipeline means less code, fewer bugs, and a recognizable skill on a resume.

### Why Ollama for Everything?

Ollama runs both the LLM (qwen3:8b) and embeddings (nomic-embed-text) locally. This means:
- **No API keys needed** — no OpenAI, no AWS, no cloud
- **No data leaves your machine** — full privacy
- **Works offline** — once models are downloaded
- **Simple setup** — just install Ollama and pull models

### Why nomic-embed-text for Embeddings?

The original project used sentence-transformers (requires PyTorch, 2.2GB download). nomic-embed-text:
- Is purpose-built for embeddings
- Runs via Ollama (274MB, no PyTorch needed)
- Produces high-quality vectors
- Simplifies the install significantly (removes ~12 packages)

### Why Grounded Answers?

For professional use cases (research, technical documentation, legal, medical), a wrong answer is worse than no answer. The system:
- Checks relevance before calling the LLM (threshold = 0.35)
- Refuses to answer if no documents are loaded
- Refuses to answer if retrieved chunks aren't relevant enough
- Uses system prompts that make the model answer from context first and never invent facts
- Requires citations for every factual claim
- Is answer-first rather than refusal-first, so it still answers when the context is sufficient

---

## Grounded Answers (Anti-Hallucination)

The system prevents fabrication through multiple layers:

1. **Relevance Threshold** (`MIN_RELEVANCE_FOR_ANSWER = 0.35`): Before calling the LLM, the system checks if the best retrieved chunk score is above this threshold. If not, it returns a refusal message instead of generating an answer.

2. **No Documents Check**: If no documents have been uploaded, the system immediately refuses to answer.

3. **System Prompts**: The LLM is instructed to:
   - Answer directly and helpfully, preferring the provided context
   - Cite every claim with `[Document name, page X]`
   - Never invent facts, quotes, figures, or citations
   - Answer with what the context supports and clearly note gaps
   - Use a specific honest phrase when the question is completely unrelated to the context

   The prompts are answer-first (not refusal-first): the model should try to answer from the context and only say "I don't have information about this in the provided documents." when the material is genuinely unrelated. This avoids the over-refusal problem where the model refused borderline questions it could have answered.

4. **Source Citations**: Every answer includes the source documents and page numbers, making it easy to verify.

Retrieval uses a **hybrid strategy** to make grounding accurate: vector similarity finds thematically related chunks, while a lexical term-overlap pass guarantees chunks that literally contain the query's words (e.g. "Maintenance Guide 5.2 (Steps 1-23)") are included even if they rank low on embedding distance. Keyword matching is **punctuation-insensitive** — hyphens, slashes and other symbols are treated as spaces on both sides — so "Maintenance Guide 5.2" in a PDF matches a query typed as "maintenance guide-5.2" or "maintenance guide 5 2". It is also **typo-tolerant** (within 1 edit distance), so "maintenance gide 5.2" still finds the "Maintenance Guide 5.2" chunk. Each message is answered independently — prior conversation turns are not injected into the prompt. The two result sets are merged and deduped before the LLM is called.

---

## Configuration Reference

All settings are in `backend/config.py`:

| Setting | Default | What It Controls |
|---------|---------|-----------------|
| `MODEL_NAME` | `qwen3:8b` | Which LLM Ollama uses |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Which embedding model Ollama uses |
| `OLLAMA_REQUEST_TIMEOUT` | `120.0` | HTTP timeout (seconds) for Ollama requests |
| `CHUNK_SIZE` | `400` | Max tokens per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `MIN_CHUNK_SIZE` | `10` | Chunks smaller than this are dropped |
| `TOP_K_RETRIEVAL` | `8` | Number of chunks retrieved per query (vector pass) |
| `MIN_RELEVANCE_FOR_ANSWER` | `0.35` | Threshold below which the system refuses |
| `MAX_CONVERSATION_TURNS` | `10` | How many turns of history to keep |
| `TEMPERATURE` | `0.3` | LLM creativity (lower = more deterministic) |
| `MAX_TOKENS` | `1024` | Max response length for normal mode |
| `CONCISE_MAX_TOKENS` | `256` | Max response length for concise mode |
| `CONTEXT_WINDOW` | `4096` | `num_ctx` passed to Ollama (context size) |
| `SYSTEM_PROMPT` | — | Normal mode system prompt |
| `CONCISE_MODE_PROMPT` | — | Concise mode system prompt |

---

## How to Extend

### Add a New File Type

1. Add the extension to `SUPPORTED_EXTENSIONS` in `config.py`
2. Add an extraction method in `document_processor.py` (like `_extract_pdf`)
3. Handle the new extension in `process_file()`

### Swap the LLM

1. Pull a new model: `ollama pull <model-name>`
2. Change `MODEL_NAME` in `config.py`
3. That's it — LlamaIndex handles the rest

### Add a New Chat Mode

1. Add a new system prompt in `config.py` (like `CONCISE_MODE_PROMPT`)
2. Wire it into `_build_synthesizer()` in `llamaindex_engine.py` (add a branch that picks the prompt and token cap for the new mode)
3. Add the mode to the frontend mode selector in `Chat.tsx`

### Deploy to Production

- Set `CORS_ORIGINS` to your actual domain in `config.py`
- Use `gunicorn` instead of `uvicorn --reload`
- Back up `data/` directory regularly
- Consider adding authentication

---

## Dependencies

### What Was Removed and Why

| Old Package | Why Removed |
|-------------|------------|
| `sentence-transformers` | Replaced by nomic-embed-text via Ollama |
| `torch` / `torchvision` / `torchaudio` | Was only needed for sentence-transformers |
| `transformers` | Was only needed for sentence-transformers |

This reduced the install size by ~2.5GB and the dependency count by ~12 packages.

### What Remains

| Package | Purpose |
|---------|---------|
| `fastapi` / `uvicorn` | Web server |
| `llama-index-*` | RAG orchestration |
| `chromadb` | Vector storage |
| `ollama` | LLM/embedding client |
| `PyPDF2` | PDF text extraction |
| `python-docx` | DOCX text extraction |
| `tiktoken` | Token counting for chunking |
| `numpy` | Numerical operations |

---

## Running Tests

```bash
cd backend
pytest test_system.py -v
```

Tests cover:
- Document processing (text cleaning, chunking, file types)
- Anti-hallucination logic (threshold checks, refusal messages)
- Conversation management (add turns, max limits, export/import)

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Backend won't start | Make sure Ollama is running: `ollama serve` |
| "Model not found" error | Pull the model: `ollama pull qwen3:8b` |
| `ModuleNotFoundError: No module named 'PyPDF2'` | Start the backend with `start.bat` (or `python -m uvicorn ...` via the project `.venv`). A bare `uvicorn` command can resolve to the wrong Python environment. |
| No search results | Check `GET /stats` — if `total_chunks` is 0, upload documents first |
| Frontend can't connect | Set `NEXT_PUBLIC_API_URL=http://localhost:8000` in `frontend-next/.env.local` |
| Slow responses | First query is slow (model loading). `qwen3:8b` on CPU can take 10-30s per answer — use a smaller model if needed. |
| "I don't have information about this in the provided documents." | Grounded-answer behavior when the docs don't contain the answer. Rephrase the question or upload more relevant documents. |
| Answers are incomplete or miss an exact mention | Retrieval is hybrid (vector + lexical term-overlap), so exact-mention chunks should surface. Rephrase using the document's own wording, or raise `TOP_K_RETRIEVAL` in `config.py` (default 8). |
| Documents vanish after a restart | Fixed — the vector store now uses `chromadb.PersistentClient(path=data/vectordb)`. If a directory shows empty, re-upload the documents. |

> **Note for maintainers:** ChromaDB's built-in `where_document` filter (`$contains`/`$regex`) is broken in the installed chromadb 1.5.9 build (it raises "Expected where document operator … got" for every operator), so the lexical retrieval pass in `llamaindex_engine._lexical_retrieve` scans chunk texts in Python instead. This is version-independent and fine for local document sets.

## Starting the App

1. **Backend:** `cd backend && .\start.bat` (or `.\start.ps1`). This runs uvicorn through the project `.venv` Python so the correct packages are used. Never run bare `uvicorn` on Windows — your shell may resolve a different Python environment that lacks the project dependencies.
2. **Frontend:** `cd frontend-next && npm run dev`, then open http://localhost:3000.
3. **Ollama:** must be running with `qwen3:8b` and `nomic-embed-text` pulled.
