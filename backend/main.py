"""
FastAPI Backend Server
Provides REST API for the RAG System
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config import (
    API_HOST,
    API_PORT,
    CORS_ORIGINS,
    UPLOAD_DIR,
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    ENABLE_CHAT_HISTORY,
    CHAT_HISTORY_DIR,
    EMBEDDING_MODEL,
    MODEL_NAME,
    REFUSAL_NO_DOCUMENTS,
)
from document_processor import DocumentProcessor
from conversation import ConversationManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from llama_settings import init_llamaindex_settings
        init_llamaindex_settings()
    except Exception as e:
        logger.warning(f"LlamaIndex Settings init failed: {e}")
    yield


app = FastAPI(
    title="RAG System API",
    description="Retrieval-Augmented Generation for document Q&A",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

conversations: dict[str, ConversationManager] = {}


class QueryRequest(BaseModel):
    query: str
    mode: str = "normal"
    conversation_id: Optional[str] = None
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    query: str
    mode: str
    conversation_id: str


class DocumentInfo(BaseModel):
    filename: str
    status: str
    chunks: int
    error: Optional[str] = None


class StatsResponse(BaseModel):
    total_chunks: int
    unique_documents: int
    source_files: List[str]
    model_name: str
    embedding_model: str


def get_or_create_conversation(conversation_id: Optional[str]) -> tuple[str, ConversationManager]:
    if conversation_id and conversation_id in conversations:
        return conversation_id, conversations[conversation_id]
    new_id = str(uuid.uuid4())
    conversations[new_id] = ConversationManager()
    return new_id, conversations[new_id]


def save_conversation_to_file(conversation_id: str, conversation: ConversationManager):
    if ENABLE_CHAT_HISTORY:
        filepath = CHAT_HISTORY_DIR / f"{conversation_id}.json"
        conversation.export_to_file(str(filepath))


@app.get("/")
async def root():
    return {"status": "online", "service": "RAG System", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    try:
        from llamaindex_engine import get_stats
        stats = get_stats()
        return {
            "status": "healthy",
            "documents_loaded": stats["total_chunks"] > 0,
            "stats": stats,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/upload", response_model=List[DocumentInfo])
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    uploaded_files = []

    for file in files:
        file_ext = Path(file.filename).suffix.lower()

        if file_ext not in SUPPORTED_EXTENSIONS:
            results.append(DocumentInfo(
                filename=file.filename, status="error", chunks=0,
                error=f"Unsupported file type: {file_ext}"
            ))
            continue

        content = await file.read()
        file_size_mb = len(content) / (1024 * 1024)

        if file_size_mb > MAX_FILE_SIZE_MB:
            results.append(DocumentInfo(
                filename=file.filename, status="error", chunks=0,
                error=f"File too large: {file_size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)"
            ))
            continue

        file_path = UPLOAD_DIR / file.filename
        try:
            with open(file_path, "wb") as f:
                f.write(content)
            uploaded_files.append(file_path)
            logger.info(f"Saved {file.filename} ({file_size_mb:.1f}MB)")
        except Exception as e:
            results.append(DocumentInfo(
                filename=file.filename, status="error", chunks=0,
                error=f"Failed to save file: {str(e)}"
            ))
            continue

    try:
        processor = DocumentProcessor()
        all_chunks = []

        for file_path in uploaded_files:
            try:
                chunks = processor.process_file(file_path)
                all_chunks.extend(chunks)
                results.append(DocumentInfo(
                    filename=file_path.name, status="success", chunks=len(chunks)
                ))
            except Exception as e:
                logger.error(f"Error processing {file_path.name}: {e}")
                results.append(DocumentInfo(
                    filename=file_path.name, status="error", chunks=0, error=str(e)
                ))

        if all_chunks:
            from llamaindex_engine import add_documents
            add_documents(all_chunks)
            logger.info(f"Added {len(all_chunks)} chunks via LlamaIndex")

    except Exception as e:
        logger.error(f"Error during document processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return results


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    try:
        logger.info(f"Received query: {request.query}")
        conversation_id, conversation = get_or_create_conversation(request.conversation_id)

        from llamaindex_engine import query as rag_query, get_stats
        stats = get_stats()
        if stats["total_chunks"] == 0:
            answer = REFUSAL_NO_DOCUMENTS
            sources = []
        else:
            result = rag_query(
                query_text=request.query,
                mode=request.mode,
                top_k=request.top_k,
            )
            answer = result.get("answer") or ""
            sources = result.get("sources") or []

        conversation.add_turn("user", request.query)
        conversation.add_turn("assistant", answer)
        save_conversation_to_file(conversation_id, conversation)

        return QueryResponse(
            answer=answer,
            sources=sources,
            query=request.query,
            mode=request.mode,
            conversation_id=conversation_id,
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    try:
        from llamaindex_engine import get_stats
        stats = get_stats()
        return StatsResponse(
            total_chunks=stats["total_chunks"],
            unique_documents=stats["unique_documents"],
            source_files=stats["source_files"],
            model_name=MODEL_NAME,
            embedding_model=EMBEDDING_MODEL,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    try:
        from llamaindex_engine import delete_by_source
        delete_by_source(filename)
        file_path = UPLOAD_DIR / filename
        if file_path.exists():
            file_path.unlink()
        return {"status": "success", "message": f"Deleted {filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear")
async def clear_all_documents():
    try:
        from llamaindex_engine import clear_all
        clear_all()
        for file_path in UPLOAD_DIR.glob("*"):
            if file_path.is_file():
                file_path.unlink()
        conversations.clear()
        return {"status": "success", "message": "All documents and conversations cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/conversation/{conversation_id}")
async def delete_conversation(conversation_id: str):
    try:
        if conversation_id in conversations:
            del conversations[conversation_id]
        file_path = CHAT_HISTORY_DIR / f"{conversation_id}.json"
        if file_path.exists():
            file_path.unlink()
        return {"status": "success", "message": "Conversation deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    logger.info("Starting RAG System API")
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
