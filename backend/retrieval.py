"""
Vector Store and Retrieval Module
Modern ChromaDB implementation (auto-persist, no persist() calls)
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import uuid

import chromadb
from chromadb.config import Settings

from config import (
    VECTOR_DB_DIR,
    COLLECTION_NAME,
    TOP_K_RETRIEVAL,
)
from embeddings import get_embedding_generator
from document_processor import DocumentChunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """Manages document storage and retrieval using ChromaDB"""

    def __init__(self, persist_directory: Path = VECTOR_DB_DIR):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Modern Chroma client (auto persistence)
        self.client = chromadb.Client(
            Settings(
                persist_directory=str(self.persist_directory),
                anonymized_telemetry=False
            )
        )

        self.collection = self._get_or_create_collection()
        self.embedding_generator = get_embedding_generator()

        logger.info(f"VectorStore initialized with {self.collection.count()} documents")

    def _get_or_create_collection(self):
        try:
            collection = self.client.get_collection(
                name=COLLECTION_NAME,
                embedding_function=None
            )
            logger.info(f"Loaded existing collection with {collection.count()} documents")
        except:
            collection = self.client.create_collection(
                name=COLLECTION_NAME,
                embedding_function=None
            )
            logger.info("Created new collection")

        return collection

    def add_documents(self, chunks: List[DocumentChunk], batch_size: int = 100):
        if not chunks:
            logger.warning("No chunks to add")
            return

        logger.info(f"Adding {len(chunks)} chunks to vector store")

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_generator.embed_batch(texts, batch_size=batch_size)

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.metadata.get("token_count", 0),
            }
            for chunk in chunks
        ]

        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            self.collection.add(
                ids=ids[i:end],
                embeddings=embeddings[i:end].tolist(),
                documents=texts[i:end],
                metadatas=metadatas[i:end]
            )

        logger.info(f"Successfully added {len(chunks)} chunks")
        logger.info(f"DB now contains {self.collection.count()} total chunks")

    def search(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:

        query_embedding = self.embedding_generator.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_metadata
        )

        formatted_results = []

        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                distance = results["distances"][0][i]
                similarity = 1 / (1 + distance)  # correct cosine interpretation

                formatted_results.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": similarity,
                    "id": results["ids"][0][i]
                })

        logger.info(f"Found {len(formatted_results)} results for query: '{query}'")
        return formatted_results

    def delete_by_source(self, source_file: str):
        self.collection.delete(where={"source_file": source_file})
        logger.info(f"Deleted all chunks from {source_file}")

    def clear_all(self):
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self._get_or_create_collection()
        logger.info("Cleared all documents from vector store")

    def get_stats(self) -> Dict[str, Any]:
        count = self.collection.count()

        if count > 0:
            all_items = self.collection.get()
            source_files = set(
                metadata["source_file"]
                for metadata in all_items["metadatas"]
            )
        else:
            source_files = set()

        return {
            "total_chunks": count,
            "unique_documents": len(source_files),
            "source_files": list(source_files)
        }


# -------------------------
# NEW: Query Expansion
# -------------------------

def expand_query(query: str) -> str:
    """
    Expand academic/meta queries so they retrieve tables & syllabus chunks.
    This is a pure retrieval improvement, no side effects.
    """
    q = query.lower()

    if "st1" in q or "sessional" in q:
        return query + " syllabus topics covered lectures"
    if "st2" in q:
        return query + " syllabus topics covered lectures"
    if "syllabus" in q:
        return query + " lecture numbers topics"
    if "unit" in q:
        return query + " topics included lectures"

    return query


class Retriever:
    """High-level retrieval interface"""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL
    ) -> List[Dict[str, Any]]:

        # ONLY CHANGE: expand query before search
        expanded_query = expand_query(query)
        results = self.vector_store.search(expanded_query, top_k=top_k)
        return results[:top_k]

    def retrieve_with_context(
        self,
        query: str,
        conversation_history: List[str],
        top_k: int = TOP_K_RETRIEVAL
    ) -> Tuple[List[Dict[str, Any]], str]:

        if conversation_history:
            recent_context = " ".join(conversation_history[-3:])
            contextualized_query = f"{recent_context} {query}"
        else:
            contextualized_query = query

        # Expand AFTER context is applied
        expanded_query = expand_query(contextualized_query)
        results = self.retrieve(expanded_query, top_k=top_k)
        return results, expanded_query


# Singleton
_vector_store: Optional[VectorStore] = None

def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


# Manual test
if __name__ == "__main__":
    store = VectorStore()

    test_chunks = [
        DocumentChunk(
            text="Machine learning is a subset of artificial intelligence.",
            source_file="ai_textbook.pdf",
            page_number=1,
            chunk_index=0,
            metadata={"token_count": 10}
        ),
        DocumentChunk(
            text="Deep learning uses neural networks with multiple layers.",
            source_file="ai_textbook.pdf",
            page_number=2,
            chunk_index=1,
            metadata={"token_count": 12}
        )
    ]

    store.add_documents(test_chunks)

    retriever = Retriever(store)
    results = retriever.retrieve("what is st1 syllabus")

    for r in results:
        print(r["score"], r["text"])
