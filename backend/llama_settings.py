"""
LlamaIndex global Settings initialization.
One-time setup of embedding model and LLM via Ollama.
"""

import logging
from threading import Lock

logger = logging.getLogger(__name__)

_initialized = False
_lock = Lock()


def get_llm(mode: str = "normal"):
    from llama_index.llms.ollama import Ollama
    from config import (
        MODEL_NAME,
        OLLAMA_BASE_URL,
        OLLAMA_REQUEST_TIMEOUT,
        TEMPERATURE,
        MAX_TOKENS,
        CONCISE_MAX_TOKENS,
        CONTEXT_WINDOW,
    )

    max_tokens = CONCISE_MAX_TOKENS if mode == "concise" else MAX_TOKENS
    return Ollama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        request_timeout=OLLAMA_REQUEST_TIMEOUT,
        temperature=TEMPERATURE,
        context_window=CONTEXT_WINDOW,
        additional_kwargs={"num_predict": max_tokens},
    )


def init_llamaindex_settings() -> None:
    global _initialized
    if _initialized:
        return
    with _lock:
        if _initialized:
            return
        from llama_index.core import Settings
        from llama_index.embeddings.ollama import OllamaEmbedding
        from config import EMBEDDING_MODEL, MODEL_NAME, OLLAMA_BASE_URL

        Settings.embed_model = OllamaEmbedding(
            model_name=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        Settings.llm = get_llm()
        _initialized = True
        logger.info(f"LlamaIndex initialized: llm={MODEL_NAME}, embeddings={EMBEDDING_MODEL}")
