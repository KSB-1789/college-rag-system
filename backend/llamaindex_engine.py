"""
Phase 2: LlamaIndex Query Engine
Orchestrates retrieval + synthesis with built-in citations and anti-hallucination.
Uses ChromaDB for vector storage.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from threading import Lock

from document_processor import DocumentChunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy imports so legacy path works without LlamaIndex installed
_index = None
_chroma_client = None
_collection_name_llama = "college_documents_llama"
_embed_model = None
_embed_model_lock = Lock()


def _ensure_llama_settings_initialized() -> None:
    """
    Ensure LlamaIndex global Settings are initialized.

    We do this both via FastAPI lifespan (startup) and defensively here in case
    module import order / reload behavior skips lifespan initialization.
    """
    try:
        from llama_settings import init_llamaindex_settings

        init_llamaindex_settings()
    except Exception as e:
        # If this fails, we fall back to passing explicit models where needed.
        logger.warning(f"LlamaIndex Settings init (fallback) failed: {e}")


def _get_embed_model():
    """
    Return a singleton embedding model instance.

    HuggingFaceEmbedding wraps SentenceTransformers; constructing it repeatedly causes
    repeated HF Hub HEAD/GET requests and weight (re)loading. We cache it for the
    lifetime of the process to avoid per-request initialization latency.
    """
    global _embed_model
    if _embed_model is not None:
        return _embed_model
    with _embed_model_lock:
        if _embed_model is not None:
            return _embed_model
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from config import EMBEDDING_MODEL
        _embed_model = HuggingFaceEmbedding(model_name=f"sentence-transformers/{EMBEDDING_MODEL}")
        return _embed_model


def _get_llm():
    from llama_index.llms.ollama import Ollama
    from config import MODEL_NAME, OLLAMA_BASE_URL, TEMPERATURE
    return Ollama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
        temperature=TEMPERATURE,
    )


def _get_chroma_collection():
    global _chroma_client
    import chromadb
    from chromadb.config import Settings
    from config import VECTOR_DB_DIR
    if _chroma_client is None:
        persist_path = str(Path(VECTOR_DB_DIR))
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.Client(
            Settings(persist_directory=persist_path, anonymized_telemetry=False)
        )
    return _chroma_client.get_or_create_collection(
        name=_collection_name_llama,
        metadata={"hnsw:space": "cosine"},
    )


def _get_index():
    """Build or load VectorStoreIndex from Chroma (LlamaIndex)."""
    global _index
    if _index is not None:
        return _index
    _ensure_llama_settings_initialized()
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.vector_stores.chroma import ChromaVectorStore
    chroma_collection = _get_chroma_collection()
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    try:
        _index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_context,
        )
        logger.info("LlamaIndex: loaded existing index from Chroma")
    except Exception as e:
        logger.warning(f"LlamaIndex: could not load from vector store: {e}. Creating empty index.")
        _index = VectorStoreIndex.from_documents(
            [],
            storage_context=storage_context,
        )
    return _index


def _chunks_to_documents(chunks: List[DocumentChunk]):
    """Convert our DocumentChunk to LlamaIndex Document (one node per chunk)."""
    from llama_index.core import Document
    return [
        Document(
            text=c.text,
            metadata={
                "source_file": c.source_file,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            },
        )
        for c in chunks
    ]


def add_documents(chunks: List[DocumentChunk]) -> None:
    """Index document chunks into the LlamaIndex vector store."""
    if not chunks:
        return
    _ensure_llama_settings_initialized()
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.vector_stores.chroma import ChromaVectorStore
    docs = _chunks_to_documents(chunks)
    chroma_collection = _get_chroma_collection()
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # Add to existing Chroma collection; next query will reload full index
    VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
    )
    global _index
    _index = None  # Force reload from vector store so all docs are visible
    logger.info(f"LlamaIndex: added {len(chunks)} chunks to index")


def delete_by_source(source_file: str) -> None:
    """Remove all nodes from the index that came from the given source file."""
    # Chroma filter: where metadata.source_file == source_file
    try:
        coll = _get_chroma_collection()
        results = coll.get(where={"source_file": source_file}, include=[])
        ids = results["ids"]
        if ids:
            coll.delete(ids=ids)
            logger.info(f"LlamaIndex: deleted {len(ids)} nodes for source {source_file}")
        global _index
        _index = None  # Force reload from vector store next query
    except Exception as e:
        logger.warning(f"LlamaIndex delete_by_source: {e}")


def clear_all() -> None:
    """Clear the LlamaIndex Chroma collection."""
    global _index, _chroma_client, _embed_model
    try:
        if _chroma_client is not None:
            try:
                _chroma_client.delete_collection(_collection_name_llama)
            except Exception:
                pass
        _index = None
        _chroma_client = None
        # Optional: drop cached embed model so a "clear" truly resets state.
        # (Next request will lazily load it again.)
        _embed_model = None
        logger.info("LlamaIndex: cleared index")
    except Exception as e:
        logger.warning(f"LlamaIndex clear_all: {e}")


def get_stats() -> Dict[str, Any]:
    """Return total chunks and unique source files for the LlamaIndex index."""
    try:
        coll = _get_chroma_collection()
        count = coll.count()
        if count == 0:
            return {"total_chunks": 0, "unique_documents": 0, "source_files": []}
        # Peek to get metadata for source_files
        data = coll.get(limit=min(count, 10000), include=["metadatas"])
        raw_meta = data.get("metadatas") or []
        source_files = set()
        for m in raw_meta:
            if isinstance(m, dict) and "source_file" in m:
                source_files.add(str(m["source_file"]))
        return {
            "total_chunks": count,
            "unique_documents": len(source_files),
            "source_files": list(source_files),
        }
    except Exception as e:
        logger.warning(f"LlamaIndex get_stats: {e}")
        return {"total_chunks": 0, "unique_documents": 0, "source_files": []}


def query(
    query_text: str,
    mode: str = "normal",
    top_k: int = 5,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Run RAG query with LlamaIndex. Returns dict with answer, sources, and refusal flags.
    Enforces MIN_RELEVANCE_FOR_ANSWER: if best retrieval score is low, returns refusal.
    """
    from config import (
        MIN_RELEVANCE_FOR_ANSWER,
        REFUSAL_NO_RELEVANT,
        REFUSAL_LOW_RELEVANCE,
        SYSTEM_PROMPT,
        EXAM_MODE_PROMPT,
        ELI12_MODE_PROMPT,
        ENABLE_RESTAURANT_VERTICAL,
        RESTAURANT_SYSTEM_PROMPT,
    )
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core.response_synthesizers import get_response_synthesizer

    _ensure_llama_settings_initialized()
    stats = get_stats()
    if stats["total_chunks"] == 0:
        return {
            "answer": None,
            "sources": [],
            "refused": True,
            "refusal_reason": "no_documents",
        }

    index = _get_index()

    # Retriever with top_k
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
    )
    # Optional: check retrieval scores before synthesis (anti-hallucination)
    nodes = retriever.retrieve(query_text)
    if not nodes:
        return {
            "answer": REFUSAL_NO_RELEVANT,
            "sources": [],
            "refused": True,
            "refusal_reason": "no_relevant",
        }
    # LlamaIndex retriever returns NodeWithScore; .score can be similarity
    best_score = float(getattr(nodes[0], "score", 0) or 0)
    if best_score < MIN_RELEVANCE_FOR_ANSWER:
        return {
            "answer": REFUSAL_LOW_RELEVANCE,
            "sources": [],
            "refused": True,
            "refusal_reason": "low_relevance",
        }

    # Response synthesizer (context-only behavior is in SYSTEM_PROMPT via Ollama)
    response_synthesizer = get_response_synthesizer(
        llm=_get_llm(),
        response_mode="compact",
    )
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
    )
    response = query_engine.query(query_text)

    # Format sources from source_nodes (may be NodeWithScore with .node and .score)
    sources = []
    for i, item in enumerate(getattr(response, "source_nodes", []) or []):
        node = getattr(item, "node", item)
        score = float(getattr(item, "score", 0) or 0)
        meta = getattr(node, "metadata", {}) or {}
        content = (getattr(node, "get_content", None) or (lambda: getattr(node, "text", "")))()
        if callable(content):
            content = content()
        sources.append({
            "index": i + 1,
            "file": meta.get("source_file", ""),
            "page": meta.get("page_number", 0),
            "text": content,
            "score": score,
        })

    answer = str(response).strip() if response else ""
    return {
        "answer": answer,
        "sources": sources,
        "refused": False,
        "refusal_reason": None,
    }
