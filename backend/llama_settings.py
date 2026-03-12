"""
LlamaIndex global Settings initializer.

Goal: load heavy models (embeddings / optional LLM) exactly once per process
and reuse them across requests (upload + query).
"""

from __future__ import annotations

import logging
from threading import Lock

logger = logging.getLogger(__name__)

_initialized = False
_init_lock = Lock()


def init_llamaindex_settings() -> None:
    """
    Initialize LlamaIndex global Settings once per process.

    This ensures we do NOT instantiate SentenceTransformers / HuggingFaceEmbedding
    on every request (which triggers HF Hub HTTP calls and weight loading).
    """
    global _initialized
    if _initialized:
        return

    with _init_lock:
        if _initialized:
            return

        from llama_index.core import Settings
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.llms.ollama import Ollama
        from config import EMBEDDING_MODEL, MODEL_NAME, OLLAMA_BASE_URL, TEMPERATURE

        logger.info("LlamaIndex: initializing global Settings (embed_model, llm)")

        # Embeddings: load once per process
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=f"sentence-transformers/{EMBEDDING_MODEL}",
        )

        # LLM: optional global default (keeps behavior consistent + avoids re-init)
        Settings.llm = Ollama(
            model=MODEL_NAME,
            base_url=OLLAMA_BASE_URL,
            request_timeout=120.0,
            temperature=TEMPERATURE,
        )

        _initialized = True
        logger.info("LlamaIndex: global Settings initialized")

