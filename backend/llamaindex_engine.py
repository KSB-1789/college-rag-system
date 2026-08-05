"""
LlamaIndex Query Engine
Orchestrates retrieval + synthesis with citations and anti-hallucination.
Uses ChromaDB for vector storage and Ollama for LLM/embeddings.
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from document_processor import DocumentChunk

logger = logging.getLogger(__name__)

_index = None
_chroma_client = None
_collection_name = "rag_documents"


def _ensure_settings() -> None:
    try:
        from llama_settings import init_llamaindex_settings
        init_llamaindex_settings()
    except Exception as e:
        logger.warning(f"LlamaIndex Settings init failed: {e}")


def _get_chroma_collection():
    global _chroma_client
    import chromadb
    from config import VECTOR_DB_DIR
    if _chroma_client is None:
        persist_path = str(Path(VECTOR_DB_DIR))
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=persist_path)
    return _chroma_client.get_or_create_collection(
        name=_collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _get_index():
    global _index
    if _index is not None:
        return _index
    _ensure_settings()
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
    if not chunks:
        return
    _ensure_settings()
    from llama_index.core import VectorStoreIndex, StorageContext
    from llama_index.vector_stores.chroma import ChromaVectorStore
    docs = _chunks_to_documents(chunks)
    chroma_collection = _get_chroma_collection()
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
    )
    global _index
    _index = None
    logger.info(f"LlamaIndex: added {len(chunks)} chunks to index")


def delete_by_source(source_file: str) -> None:
    try:
        coll = _get_chroma_collection()
        results = coll.get(where={"source_file": source_file}, include=[])
        ids = results["ids"]
        if ids:
            coll.delete(ids=ids)
            logger.info(f"LlamaIndex: deleted {len(ids)} nodes for source {source_file}")
        global _index
        _index = None
    except Exception as e:
        logger.warning(f"LlamaIndex delete_by_source: {e}")


def clear_all() -> None:
    global _index, _chroma_client
    try:
        if _chroma_client is not None:
            try:
                _chroma_client.delete_collection(_collection_name)
            except Exception:
                pass
        _index = None
        _chroma_client = None
        logger.info("LlamaIndex: cleared index")
    except Exception as e:
        logger.warning(f"LlamaIndex clear_all: {e}")


def get_stats() -> Dict[str, Any]:
    try:
        coll = _get_chroma_collection()
        count = coll.count()
        if count == 0:
            return {"total_chunks": 0, "unique_documents": 0, "source_files": []}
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


def _build_synthesizer(mode: str):
    from llama_index.core import PromptTemplate
    from llama_index.core.response_synthesizers import get_response_synthesizer
    from llama_settings import get_llm
    from config import SYSTEM_PROMPT, CONCISE_MODE_PROMPT

    system_prompt = CONCISE_MODE_PROMPT if mode == "concise" else SYSTEM_PROMPT
    text_qa_template = PromptTemplate(
        f"""{system_prompt}

Context information is below.
---------------------
{{context_str}}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {{query_str}}
Answer:"""
    )
    return get_response_synthesizer(
        response_mode="compact",
        llm=get_llm(mode),
        text_qa_template=text_qa_template,
    )


_STOPWORDS = {
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "give", "gives", "given", "tell", "tells", "explain", "describe",
    "me", "my", "the", "a", "an", "this", "that", "these", "those",
    "is", "are", "was", "were", "am", "be", "been", "being",
    "do", "does", "did", "done", "have", "has", "had", "will", "would",
    "can", "could", "should", "of", "in", "on", "for", "to", "from",
    "and", "or", "but", "not", "no", "with", "without", "you", "your",
    "about", "please", "also", "its", "it", "they", "them", "their",
    "want", "need", "list", "cover", "covers", "covered", "mention",
    "mentions", "mentioned", "under", "over", "into", "onto", "more",
    "most", "very", "just", "only", "all",
}

# Chunks fed to the LLM. Kept at 6 so the 4096-token context window fits the
# system prompt + chunks without the compact synthesizer trimming key content.
_MAX_CONTEXT_CHUNKS = 6


def _extract_keywords(text: str) -> List[str]:
    """Extract distinctive single tokens + bigrams from a query string."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    kept = [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]
    terms = set(kept)
    for a, b in zip(kept, kept[1:]):
        terms.add(f"{a} {b}")
    return sorted(terms, key=len, reverse=True)[:8]


_TYPO_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def _typo_variants(tok: str):
    """tok plus every string within 1 edit distance (typo-tolerant matching)."""
    yield tok
    for i in range(len(tok)):
        yield tok[:i] + tok[i + 1:]  # deletion
        for ch in _TYPO_ALPHABET:
            yield tok[:i] + ch + tok[i + 1:]  # substitution
            yield tok[:i] + ch + tok[i:]      # insertion
    for ch in _TYPO_ALPHABET:
        yield tok + ch


def _keyword_matches(k: str, text: str, chunk_tokens: set) -> bool:
    """Match a keyword against a normalized chunk: exact substring (so hyphens
    and spacing are ignored), or all its tokens present within 1 edit distance
    (so "testt" still matches "test")."""
    if k in text:
        return True
    if " " in k:
        a, b = k.split(" ", 1)
        return bool({v for v in _typo_variants(a)} & chunk_tokens) and bool(
            {v for v in _typo_variants(b)} & chunk_tokens
        )
    return bool({v for v in _typo_variants(k)} & chunk_tokens)


def _lexical_retrieve(keywords: List[str], max_nodes: int = 6):
    """Hybrid lexical retrieval: score all chunks by query-term overlap.

    ChromaDB's native where_document filter is broken in the installed
    version, so chunk texts are scanned in Python. Returns NodeWithScore
    objects ranked by how many distinct query terms appear in each chunk.
    Only chunks matching >=2 terms or a multi-word term are returned.
    """
    if not keywords:
        return []
    from llama_index.core.schema import TextNode, NodeWithScore
    coll = _get_chroma_collection()
    try:
        data = coll.get(include=["documents", "metadatas"], limit=100000)
    except Exception as e:
        logger.warning(f"Lexical retrieval failed to fetch chunks: {e}")
        return []
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []

    scored = []
    norm = re.compile(r"[^a-zA-Z0-9]+")
    for i in range(len(ids)):
        raw = docs[i] or ""
        if not raw:
            continue
        # Normalize punctuation to spaces on both sides so "Part 5.2-A"
        # matches "part 5.2-a" / "part 5 2 a".
        text = norm.sub(" ", raw.lower())
        chunk_tokens = set(text.split())
        matched = {k for k in keywords if _keyword_matches(k, text, chunk_tokens)}
        if not matched:
            continue
        # Require a strong signal: >=2 matched terms or a multi-word term.
        if len(matched) < 2 and not any(" " in k for k in matched):
            continue
        score = min(0.9, 0.55 + 0.07 * len(matched))
        node = TextNode(
            text=docs[i],
            metadata=dict(metas[i] or {}),
            id_=ids[i],
        )
        scored.append(NodeWithScore(node=node, score=score))

    scored.sort(key=lambda n: float(n.score or 0), reverse=True)
    return scored[:max_nodes]


def query(
    query_text: str,
    mode: str = "normal",
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run RAG query. Returns dict with answer, sources, and refusal flags.
    Enforces MIN_RELEVANCE_FOR_ANSWER.
    """
    from config import (
        MIN_RELEVANCE_FOR_ANSWER,
        TOP_K_RETRIEVAL,
        REFUSAL_NO_RELEVANT,
        REFUSAL_LOW_RELEVANCE,
    )
    from llama_index.core.retrievers import VectorIndexRetriever

    top_k = top_k or TOP_K_RETRIEVAL

    _ensure_settings()
    stats = get_stats()
    if stats["total_chunks"] == 0:
        return {
            "answer": None,
            "sources": [],
            "refused": True,
            "refusal_reason": "no_documents",
        }

    search_query = query_text

    index = _get_index()

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
    )
    vector_nodes = retriever.retrieve(search_query)

    # Hybrid: merge lexical (term-overlap) matches with vector results so
    # exact-mention chunks that vector search ranks low still surface.
    keyword_nodes = _lexical_retrieve(_extract_keywords(search_query))

    if not vector_nodes and not keyword_nodes:
        return {
            "answer": REFUSAL_NO_RELEVANT,
            "sources": [],
            "refused": True,
            "refusal_reason": "no_relevant",
        }

    merged: Dict[str, Any] = {}
    for n in keyword_nodes + vector_nodes:
        merged[n.node.node_id] = n
    combined_nodes = sorted(
        merged.values(),
        key=lambda n: float(getattr(n, "score", 0) or 0),
        reverse=True,
    )[:_MAX_CONTEXT_CHUNKS]

    best_score = float(getattr(combined_nodes[0], "score", 0) or 0)
    if best_score < MIN_RELEVANCE_FOR_ANSWER:
        return {
            "answer": REFUSAL_LOW_RELEVANCE,
            "sources": [],
            "refused": True,
            "refusal_reason": "low_relevance",
        }

    response_synthesizer = _build_synthesizer(mode)
    response = response_synthesizer.synthesize(query_text, nodes=combined_nodes)

    answer = str(response).strip() if response else ""
    # Reasoning models (e.g. qwen3) can spend a tight num_predict budget on
    # reasoning tokens and return no content at all ("Empty Response").
    if not answer or answer.lower() == "empty response":
        response = _build_synthesizer("normal").synthesize(query_text, nodes=combined_nodes)
        answer = str(response).strip() if response else ""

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

    return {
        "answer": answer,
        "sources": sources,
        "refused": False,
        "refusal_reason": None,
    }
