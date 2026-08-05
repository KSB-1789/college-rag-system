"""
Configuration settings for RAG System
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vectordb"
CHAT_HISTORY_DIR = DATA_DIR / "chat_history"

for dir_path in [DATA_DIR, UPLOAD_DIR, VECTOR_DB_DIR, CHAT_HISTORY_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# LLM Settings
MODEL_NAME = "qwen3:8b"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_REQUEST_TIMEOUT = 120.0
TEMPERATURE = 0.3
MAX_TOKENS = 1024
CONCISE_MAX_TOKENS = 256
CONTEXT_WINDOW = 4096

# Embedding Settings (via Ollama)
EMBEDDING_MODEL = "nomic-embed-text"

# Document Processing
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
MIN_CHUNK_SIZE = 10
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE_MB = 50

# Retrieval Settings
TOP_K_RETRIEVAL = 8
MIN_RELEVANCE_FOR_ANSWER = 0.35

# Memory Settings
MAX_CONVERSATION_TURNS = 10
ENABLE_CHAT_HISTORY = True

# Anti-Hallucination Refusal Messages
REFUSAL_NO_DOCUMENTS = "I don't have any documents loaded yet. Please upload some documents first."
REFUSAL_NO_RELEVANT = "I couldn't find relevant information to answer your question in the uploaded documents. Please try rephrasing your question or upload more relevant materials."
REFUSAL_LOW_RELEVANCE = "The documents I have don't seem relevant enough to answer this question accurately. I'm refusing to answer to avoid giving incorrect information. Try rephrasing or adding more relevant documents."

# System Prompts (grounded answers: context-first, honest when information is missing)
SYSTEM_PROMPT = """You are a document assistant. Answer questions using the provided context as your primary source.

RULES:
1. Answer directly and helpfully. Prefer information from the context.
2. Cite every factual claim as [Document name, page X].
3. If the context has partial information, give what it supports and clearly note what is missing. Do not invent facts, figures, quotes, or citations.
4. If the question is completely unrelated to the context, respond with: "I don't have information about this in the provided documents."
5. If the context is unclear or contradictory, say so and cite which parts conflict."""

CONCISE_MODE_PROMPT = """You are in CONCISE MODE - brief, context-first answers.

RULES:
1. Prefer information from the provided context. Never invent facts or citations.
2. Keep answers brief (2-4 sentences). Use bullet points when listing items.
3. Cite every claim as [Document name, page X].
4. If the question is unrelated to the context, respond with: "I don't have information about this in the provided documents."
5. If the context only partially covers the question, answer with what is there and note the gap briefly."""

CITATION_FORMAT = "[{doc_name}, p. {page}]"

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]

# Logging
LOG_LEVEL = "INFO"
