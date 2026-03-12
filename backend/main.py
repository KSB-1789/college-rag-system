"""
FastAPI Backend Server
Provides REST API for the College Knowledge Assistant
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional
import shutil
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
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
    MIN_RELEVANCE_FOR_ANSWER,
    REFUSAL_NO_DOCUMENTS,
    REFUSAL_NO_RELEVANT,
    REFUSAL_LOW_RELEVANCE,
    USE_LLAMAINDEX,
)
from document_processor import DocumentProcessor, process_multiple_files
from retrieval import get_vector_store, Retriever
from llm_handler import get_llm_handler, ConversationManager
from embeddings import get_embedding_generator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize global LlamaIndex Settings once per process.
    # This prevents re-loading the embedding model for each upload/query.
    try:
        if USE_LLAMAINDEX:
            from llama_settings import init_llamaindex_settings

            init_llamaindex_settings()
    except Exception as e:
        # Don't crash startup if optional components fail; endpoints will surface errors.
        logger.warning(f"LlamaIndex Settings init failed: {e}")
    yield


# Initialize FastAPI app
app = FastAPI(
    title="College Knowledge Assistant API",
    description="RAG-based academic question answering system",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components (legacy path when USE_LLAMAINDEX is False)
vector_store = get_vector_store()
retriever = Retriever(vector_store)
llm_handler = get_llm_handler()
embedding_generator = get_embedding_generator()

# Active conversations
conversations: dict[str, ConversationManager] = {}


# Request/Response Models
class QueryRequest(BaseModel):
    query: str
    mode: str = "normal"  # "normal", "exam", "eli12"
    conversation_id: Optional[str] = None
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    query: str
    mode: str
    conversation_id: str
    followup_questions: Optional[List[str]] = None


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


# Helper functions
def get_or_create_conversation(conversation_id: Optional[str]) -> tuple[str, ConversationManager]:
    """Get existing conversation or create new one"""
    if conversation_id and conversation_id in conversations:
        return conversation_id, conversations[conversation_id]
    
    new_id = str(uuid.uuid4())
    conversations[new_id] = ConversationManager()
    return new_id, conversations[new_id]


def save_conversation_to_file(conversation_id: str, conversation: ConversationManager):
    """Save conversation history to disk"""
    if ENABLE_CHAT_HISTORY:
        filepath = CHAT_HISTORY_DIR / f"{conversation_id}.json"
        conversation.export_to_file(str(filepath))


# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "College Knowledge Assistant",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        if USE_LLAMAINDEX:
            try:
                from llamaindex_engine import get_stats as llama_get_stats
                stats = llama_get_stats()
            except Exception:
                stats = {"total_chunks": 0, "unique_documents": 0, "source_files": []}
        else:
            stats = vector_store.get_stats()
        llm_status = "connected"
        try:
            llm_handler._verify_setup()
        except Exception:
            llm_status = "disconnected"
        return {
            "status": "healthy",
            "vector_store": "online",
            "llm": llm_status,
            "documents_loaded": stats["total_chunks"] > 0,
            "stats": stats,
            "use_llamaindex": USE_LLAMAINDEX,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/upload", response_model=List[DocumentInfo])
async def upload_documents(
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and process documents
    
    Files are saved, processed, chunked, and added to vector store
    """
    results = []
    uploaded_files = []
    
    for file in files:
        # Validate file
        file_ext = Path(file.filename).suffix.lower()
        
        if file_ext not in SUPPORTED_EXTENSIONS:
            results.append(DocumentInfo(
                filename=file.filename,
                status="error",
                chunks=0,
                error=f"Unsupported file type: {file_ext}"
            ))
            continue
        
        # Check file size
        file_size_mb = 0
        content = await file.read()
        file_size_mb = len(content) / (1024 * 1024)
        
        if file_size_mb > MAX_FILE_SIZE_MB:
            results.append(DocumentInfo(
                filename=file.filename,
                status="error",
                chunks=0,
                error=f"File too large: {file_size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)"
            ))
            continue
        
        # Save file
        file_path = UPLOAD_DIR / file.filename
        try:
            with open(file_path, "wb") as f:
                f.write(content)
            uploaded_files.append(file_path)
            logger.info(f"Saved {file.filename} ({file_size_mb:.1f}MB)")
        except Exception as e:
            results.append(DocumentInfo(
                filename=file.filename,
                status="error",
                chunks=0,
                error=f"Failed to save file: {str(e)}"
            ))
            continue
    
    # Process all uploaded files
    try:
        processor = DocumentProcessor()
        all_chunks = []
        
        for file_path in uploaded_files:
            try:
                chunks = processor.process_file(file_path)
                all_chunks.extend(chunks)
                
                results.append(DocumentInfo(
                    filename=file_path.name,
                    status="success",
                    chunks=len(chunks)
                ))
            except Exception as e:
                logger.error(f"Error processing {file_path.name}: {e}")
                results.append(DocumentInfo(
                    filename=file_path.name,
                    status="error",
                    chunks=0,
                    error=str(e)
                ))
        
        # Add to vector store (LlamaIndex or legacy Chroma)
        if all_chunks:
            if USE_LLAMAINDEX:
                try:
                    from llamaindex_engine import add_documents as llama_add_documents
                    llama_add_documents(all_chunks)
                    logger.info(f"Added {len(all_chunks)} chunks via LlamaIndex")
                except Exception as e:
                    logger.error(f"LlamaIndex add_documents failed: {e}")
                    raise HTTPException(status_code=500, detail=f"LlamaIndex indexing failed: {str(e)}")
            else:
                vector_store.add_documents(all_chunks)
                logger.info(f"Added {len(all_chunks)} chunks to vector store")
        
    except Exception as e:
        logger.error(f"Error during document processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    return results


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the knowledge base.
    Uses LlamaIndex when USE_LLAMAINDEX else legacy retrieval + LLM.
    """
    try:
        logger.info(f"Received query: {request.query}")
        conversation_id, conversation = get_or_create_conversation(request.conversation_id)
        conversation_history = conversation.get_history()

        if USE_LLAMAINDEX:
            from llamaindex_engine import query as llama_query, get_stats as llama_get_stats
            stats = llama_get_stats()
            if stats["total_chunks"] == 0:
                answer = REFUSAL_NO_DOCUMENTS
                sources = []
                followup_questions = []
            else:
                result = llama_query(
                    query_text=request.query,
                    mode=request.mode,
                    top_k=request.top_k,
                    conversation_history=conversation_history,
                )
                answer = result.get("answer") or ""
                sources = result.get("sources") or []
                if result.get("refused"):
                    followup_questions = []
                else:
                    try:
                        followup_questions = llm_handler.suggest_followup_questions(
                            request.query, answer, sources
                        ) if sources else []
                    except Exception as e:
                        logger.warning(f"Followup questions failed: {e}")
                        followup_questions = []
            conversation.add_turn("user", request.query)
            conversation.add_turn("assistant", answer)
            save_conversation_to_file(conversation_id, conversation)
            return QueryResponse(
                answer=answer,
                sources=sources,
                query=request.query,
                mode=request.mode,
                conversation_id=conversation_id,
                followup_questions=followup_questions,
            )

        # Legacy path
        stats = vector_store.get_stats()
        logger.info(f"Vector store stats: {stats['total_chunks']} chunks, {stats['unique_documents']} documents")
        if stats['total_chunks'] == 0:
            logger.warning("No documents in vector store!")
            return QueryResponse(
                answer=REFUSAL_NO_DOCUMENTS,
                sources=[],
                query=request.query,
                mode=request.mode,
                conversation_id=conversation_id,
                followup_questions=[]
            )
        if conversation_history:
            retrieved_docs = retriever.retrieve_with_context(
                query=request.query,
                conversation_history=[turn["content"] for turn in conversation_history],
                top_k=request.top_k
            )[0]
        else:
            retrieved_docs = retriever.retrieve(
                query=request.query,
                top_k=request.top_k
            )
        logger.info(f"Retrieved {len(retrieved_docs)} documents")
        if not retrieved_docs:
            answer = REFUSAL_NO_RELEVANT
            sources = []
            followup_questions = []
        else:
            best_score = max(d["score"] for d in retrieved_docs)
            if best_score < MIN_RELEVANCE_FOR_ANSWER:
                logger.warning(f"Best retrieval score {best_score:.3f} below threshold; refusing")
                answer = REFUSAL_LOW_RELEVANCE
                sources = []
                followup_questions = []
            else:
                for i, doc in enumerate(retrieved_docs):
                    logger.info(f"  Doc {i+1}: {doc['metadata']['source_file']} (score: {doc['score']:.3f})")
                result = llm_handler.generate_with_retrieval(
                    query=request.query,
                    retrieved_docs=retrieved_docs,
                    mode=request.mode,
                    conversation_history=conversation_history
                )
                answer = result["answer"]
                sources = result["sources"]
                logger.info(f"Generated answer: {len(answer)} characters")
                try:
                    followup_questions = llm_handler.suggest_followup_questions(
                        request.query, answer, sources
                    ) if sources else []
                except Exception as e:
                    logger.warning(f"Failed to generate followup questions: {e}")
                    followup_questions = []
        conversation.add_turn("user", request.query)
        conversation.add_turn("assistant", answer)
        save_conversation_to_file(conversation_id, conversation)
        return QueryResponse(
            answer=answer,
            sources=sources,
            query=request.query,
            mode=request.mode,
            conversation_id=conversation_id,
            followup_questions=followup_questions
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get system statistics"""
    try:
        if USE_LLAMAINDEX:
            try:
                from llamaindex_engine import get_stats as llama_get_stats
                stats = llama_get_stats()
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        else:
            stats = vector_store.get_stats()
        return StatsResponse(
            total_chunks=stats["total_chunks"],
            unique_documents=stats["unique_documents"],
            source_files=stats["source_files"],
            model_name=llm_handler.model_name,
            embedding_model=EMBEDDING_MODEL
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a specific document from the system"""
    try:
        if USE_LLAMAINDEX:
            try:
                from llamaindex_engine import delete_by_source
                delete_by_source(filename)
            except Exception as e:
                logger.warning(f"LlamaIndex delete_by_source: {e}")
        else:
            vector_store.delete_by_source(filename)
        file_path = UPLOAD_DIR / filename
        if file_path.exists():
            file_path.unlink()
        return {"status": "success", "message": f"Deleted {filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clear")
async def clear_all_documents():
    """Clear all documents from the system"""
    try:
        if USE_LLAMAINDEX:
            try:
                from llamaindex_engine import clear_all as llama_clear_all
                llama_clear_all()
            except Exception as e:
                logger.warning(f"LlamaIndex clear_all: {e}")
        else:
            vector_store.clear_all()
        for file_path in UPLOAD_DIR.glob("*"):
            if file_path.is_file():
                file_path.unlink()
        conversations.clear()
        return {"status": "success", "message": "All documents and conversations cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Phase 6: Voice – WebSocket for real-time query/response (Bland.ai TTS/STT optional)
@app.websocket("/ws/voice")
async def websocket_voice(websocket: WebSocket):
    """Accept text query over WebSocket; stream back answer chunks. Ready for Bland.ai STT/TTS pipeline."""
    await websocket.accept()
    conversation_id = None
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "")
            if msg_type == "query" and data.get("text"):
                query_text = data["text"].strip()
                if not query_text:
                    await websocket.send_json({"type": "error", "message": "Empty query"})
                    continue
                try:
                    if USE_LLAMAINDEX:
                        from llamaindex_engine import query as llama_query, get_stats as llama_get_stats
                        if llama_get_stats()["total_chunks"] == 0:
                            answer = REFUSAL_NO_DOCUMENTS
                            sources = []
                        else:
                            result = llama_query(
                                query_text=query_text,
                                mode=data.get("mode", "normal"),
                                top_k=data.get("top_k", 5),
                            )
                            answer = result.get("answer") or ""
                            sources = result.get("sources") or []
                    else:
                        stats = vector_store.get_stats()
                        if stats["total_chunks"] == 0:
                            answer = REFUSAL_NO_DOCUMENTS
                            sources = []
                        else:
                            retrieved = retriever.retrieve(query_text, top_k=data.get("top_k", 5))
                            if not retrieved or max(d["score"] for d in retrieved) < MIN_RELEVANCE_FOR_ANSWER:
                                answer = REFUSAL_LOW_RELEVANCE
                                sources = []
                            else:
                                cid, conv = get_or_create_conversation(conversation_id)
                                conversation_id = cid
                                out = llm_handler.generate_with_retrieval(
                                    query_text, retrieved, data.get("mode", "normal"), conv.get_history()
                                )
                                answer = out["answer"]
                                sources = out["sources"]
                    # Stream answer in chunks (e.g. for TTS)
                    chunk_size = 50
                    for i in range(0, len(answer), chunk_size):
                        await websocket.send_json({
                            "type": "chunk",
                            "content": answer[i : i + chunk_size],
                        })
                    await websocket.send_json({
                        "type": "done",
                        "answer": answer,
                        "sources": [{"file": s.get("file"), "page": s.get("page")} for s in (sources or [])],
                    })
                except Exception as e:
                    logger.exception("Voice WS query failed")
                    await websocket.send_json({"type": "error", "message": str(e)})
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
            else:
                await websocket.send_json({"type": "error", "message": "Unknown message type"})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("Voice WebSocket error: %s", e)


@app.delete("/conversation/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a specific conversation"""
    try:
        if conversation_id in conversations:
            del conversations[conversation_id]
        
        # Remove saved file
        file_path = CHAT_HISTORY_DIR / f"{conversation_id}.json"
        if file_path.exists():
            file_path.unlink()
        
        return {"status": "success", "message": "Conversation deleted"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run server
if __name__ == "__main__":
    logger.info("Starting College Knowledge Assistant API")
    logger.info(f"Upload directory: {UPLOAD_DIR}")
    logger.info(f"Vector DB directory: {vector_store.persist_directory}")
    
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info"
    )
