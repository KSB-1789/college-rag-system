"""
Configuration settings for College Knowledge Assistant
Modify these to customize behavior
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vectordb"
CHAT_HISTORY_DIR = DATA_DIR / "chat_history"

# Create directories if they don't exist
for dir_path in [DATA_DIR, UPLOAD_DIR, VECTOR_DB_DIR, CHAT_HISTORY_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# LLM Settings
MODEL_NAME = "llama3"  # Options: "llama3", "mistral", "llama2"
OLLAMA_BASE_URL = "http://localhost:11434"
TEMPERATURE = 0.3  # 0.0 = deterministic, 1.0 = creative
MAX_TOKENS = 1024  # Maximum response length
TOP_P = 0.9  # Nucleus sampling
TOP_K_LLM = 40  # Top-k sampling for LLM

# Embedding Settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast and accurate
# Alternative: "all-mpnet-base-v2" (slower, more accurate)
EMBEDDING_DEVICE = "cpu"  # Use "cuda" if GPU available

# Document Processing Settings
CHUNK_SIZE = 400  # Tokens per chunk (300-500 recommended)
CHUNK_OVERLAP = 50  # Token overlap between chunks
# Lowered so very small TXT files (e.g. "my name is karan")
# still produce at least one chunk during local testing.
MIN_CHUNK_SIZE = 10  # Minimum viable chunk size

# Supported file types
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE_MB = 50  # Maximum upload size per file

# Retrieval Settings
TOP_K_RETRIEVAL = 5  # Number of chunks to retrieve
# Relaxed so we don't aggressively drop results during local use.
MIN_SIMILARITY_SCORE = 0.1  # Minimum similarity threshold (0-1)
RERANK_RESULTS = True  # Re-rank results after retrieval
# Phase 1 Anti-Hallucination: refuse to answer if best retrieval score below this
MIN_RELEVANCE_FOR_ANSWER = 0.35  # 0.0-1.0; above this we call LLM, below we refuse

# Memory Settings
MAX_CONVERSATION_TURNS = 10  # Number of turns to keep in memory
ENABLE_CHAT_HISTORY = True  # Save conversations to disk

# ChromaDB Settings
COLLECTION_NAME = "college_documents"
DISTANCE_METRIC = "cosine"  # Options: "cosine", "l2", "ip"

# --- Phase 1 Anti-Hallucination: Refusal messages (used when we do not call LLM) ---
REFUSAL_NO_DOCUMENTS = "I don't have any documents loaded yet. Please upload some documents first."
REFUSAL_NO_RELEVANT = "I couldn't find relevant information to answer your question in the uploaded documents. Please try rephrasing your question or upload more relevant materials."
REFUSAL_LOW_RELEVANCE = "The documents I have don't seem relevant enough to answer this question accurately. I'm refusing to answer to avoid giving incorrect information. Try rephrasing or adding more relevant documents."

# System Prompts (zero-hallucination: context-only, explicit refusal)
SYSTEM_PROMPT = """You are a College Knowledge Assistant. You answer ONLY from the provided context.

ZERO-HALLUCINATION RULES (you MUST follow these):
1. Use ONLY information that appears explicitly in the provided context. Do not use any external or general knowledge.
2. Every factual claim must be traceable to a specific [Source N] in the context. Cite as [Document name, page X].
3. If the context does not contain enough information to answer the question, you MUST respond with exactly: "I don't have information about this in the provided documents."
4. Do NOT guess, infer beyond the text, or add information that is not in the context.
5. If the context is unclear or contradictory, say so and cite which parts conflict.
6. If asked about something not covered in the context, refuse and use the phrase above.

Your goal is to be helpful and educational while never going beyond the provided documents."""

EXAM_MODE_PROMPT = """You are in EXAM MODE - concise, context-only answers.

RULES:
1. Use ONLY the provided context. Never add external knowledge.
2. Keep answers brief (2-4 sentences). Use bullet points when listing items.
3. Cite every claim: [Document name, page X].
4. If the answer is not in the context, say: "I don't have information about this in the provided documents."
5. Do not guess or infer beyond the context."""

ELI12_MODE_PROMPT = """You are in ELI12 MODE - simple language, context-only.

RULES:
1. Use ONLY the provided context. Never add external knowledge.
2. Use simple language, analogies, and examples from the context only.
3. Cite sources: [Document name, page X].
4. If the answer is not in the context, say: "I don't have information about this in the provided documents."
5. Do not guess or use knowledge outside the documents."""

# Prompt template for RAG (enforces context-only and refusal)
RAG_PROMPT_TEMPLATE = """Context from documents (ONLY use this to answer):
{context}

Question: {question}

Instructions (strict):
- Answer ONLY using the context above. Do not use any other knowledge.
- Cite every claim with [Document name, page X].
- If the context does not contain the answer, respond with exactly: "I don't have information about this in the provided documents."
- Do not guess or make up information.

Answer:"""

# Citation format
CITATION_FORMAT = "[{doc_name}, p. {page}]"

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]  # In production, specify exact origins

# Logging
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = BASE_DIR / "app.log"

# Feature flags
ENABLE_CONFIDENCE_SCORES = True
ENABLE_QUESTION_SUGGESTIONS = True
ENABLE_SOURCE_HIGHLIGHTING = True
ENABLE_MULTI_SUBJECT_ROUTING = False  # Advanced feature
# Phase 5: Restaurant vertical (menu-aware routing, domain constraints)
ENABLE_RESTAURANT_VERTICAL = False
RESTAURANT_SYSTEM_PROMPT = """You are a Restaurant Assistant. Answer ONLY from the provided context (menu, hours, policies).
Cite sources. If the question is about items not in the menu or info not in the documents, say: "I don't have that information in the provided documents."
Do not guess prices, ingredients, or availability."""
# Phase 2: Use LlamaIndex for query orchestration (citations, synthesis, routing)
USE_LLAMAINDEX = True

# Performance settings
BATCH_SIZE = 10  # Documents to process in parallel
MAX_WORKERS = 4  # Thread pool size

# Safety settings
BLOCK_NSFW_CONTENT = False  # For academic freedom
SANITIZE_INPUTS = True  # Basic input validation

# Export all settings
__all__ = [
    'BASE_DIR', 'DATA_DIR', 'UPLOAD_DIR', 'VECTOR_DB_DIR', 'CHAT_HISTORY_DIR',
    'MODEL_NAME', 'OLLAMA_BASE_URL', 'TEMPERATURE', 'MAX_TOKENS',
    'EMBEDDING_MODEL', 'EMBEDDING_DEVICE',
    'CHUNK_SIZE', 'CHUNK_OVERLAP', 'MIN_CHUNK_SIZE',
    'SUPPORTED_EXTENSIONS', 'MAX_FILE_SIZE_MB',
    'TOP_K_RETRIEVAL', 'MIN_SIMILARITY_SCORE', 'RERANK_RESULTS', 'MIN_RELEVANCE_FOR_ANSWER',
    'REFUSAL_NO_DOCUMENTS', 'REFUSAL_NO_RELEVANT', 'REFUSAL_LOW_RELEVANCE',
    'MAX_CONVERSATION_TURNS', 'ENABLE_CHAT_HISTORY',
    'COLLECTION_NAME', 'DISTANCE_METRIC',
    'SYSTEM_PROMPT', 'EXAM_MODE_PROMPT', 'ELI12_MODE_PROMPT',
    'RAG_PROMPT_TEMPLATE', 'CITATION_FORMAT',
    'API_HOST', 'API_PORT', 'CORS_ORIGINS',
    'LOG_LEVEL', 'LOG_FILE',
    'ENABLE_RESTAURANT_VERTICAL', 'RESTAURANT_SYSTEM_PROMPT',
    'USE_LLAMAINDEX',
    'ENABLE_CONFIDENCE_SCORES', 'ENABLE_QUESTION_SUGGESTIONS',
    'ENABLE_SOURCE_HIGHLIGHTING', 'ENABLE_MULTI_SUBJECT_ROUTING',
    'BATCH_SIZE', 'MAX_WORKERS',
    'BLOCK_NSFW_CONTENT', 'SANITIZE_INPUTS'
]
