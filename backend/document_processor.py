"""
Document Processing Pipeline
Handles PDF, DOCX, TXT extraction and chunking
"""

import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import PyPDF2
from docx import Document
import tiktoken

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    SUPPORTED_EXTENSIONS
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of document text with metadata"""
    text: str
    source_file: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any]


class DocumentProcessor:
    """Handles document extraction, cleaning, and chunking"""
    
    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def process_file(self, file_path: Path) -> List[DocumentChunk]:
        extension = file_path.suffix.lower()
        
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")
        
        logger.info(f"Processing {file_path.name}")
        
        if extension == ".pdf":
            pages = self._extract_pdf(file_path)
        elif extension == ".docx":
            pages = self._extract_docx(file_path)
        elif extension in {".txt", ".md"}:
            pages = self._extract_txt(file_path)
        else:
            raise ValueError(f"Unsupported extension: {extension}")
        
        chunks = []
        for page_num, page_text in enumerate(pages, start=1):
            cleaned_text = self._clean_text(page_text)
            page_chunks = self._chunk_text(
                cleaned_text,
                source_file=file_path.name,
                page_number=page_num
            )
            chunks.extend(page_chunks)
        
        logger.info(f"Created {len(chunks)} chunks from {file_path.name}")
        return chunks
    
    def _extract_pdf(self, file_path: Path) -> List[str]:
        pages = []
        try:
            with open(file_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text.strip():
                        pages.append(text)
        except Exception as e:
            logger.error(f"Error reading PDF {file_path.name}: {e}")
            raise
        return pages
    
    def _extract_docx(self, file_path: Path) -> List[str]:
        try:
            doc = Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            return [text] if text.strip() else []
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path.name}: {e}")
            raise
    
    def _extract_txt(self, file_path: Path) -> List[str]:
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()
            return [text] if text.strip() else []
        except Exception as e:
            logger.error(f"Error reading TXT {file_path.name}: {e}")
            raise
    
    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        text = text.replace("“", '"').replace("”", '"')
        text = text.replace("‘", "'").replace("’", "'")
        text = re.sub(r' +', ' ', text)

        return text.strip()

    
    def _chunk_text(
        self,
        text: str,
        source_file: str,
        page_number: int
    ) -> List[DocumentChunk]:
        """
        SAFE FIX:
        First split by meaningful lines (tables),
        then apply existing token chunking per line.
        """

        # 🔒 NEW: line-based pre-splitting
        lines = text.split("\n")
        meaningful_lines = [l.strip() for l in lines if len(l.strip()) > 20]

        chunks = []
        chunk_index = 0

        for line in meaningful_lines:
            tokens = self.tokenizer.encode(line)
            start = 0

            while start < len(tokens):
                end = min(start + CHUNK_SIZE, len(tokens))
                chunk_tokens = tokens[start:end]
                chunk_text = self.tokenizer.decode(chunk_tokens)

                if len(chunk_tokens) >= MIN_CHUNK_SIZE:
                    chunk = DocumentChunk(
                        text=chunk_text.strip(),
                        source_file=source_file,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        metadata={
                            "token_count": len(chunk_tokens),
                            "char_count": len(chunk_text)
                        }
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                start += CHUNK_SIZE - CHUNK_OVERLAP
        
        return chunks
    
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        metadata = {
            "filename": file_path.name,
            "extension": file_path.suffix,
            "size_bytes": file_path.stat().st_size,
            "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2)
        }
        
        if file_path.suffix.lower() == ".pdf":
            try:
                with open(file_path, "rb") as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    metadata["page_count"] = len(pdf_reader.pages)
                    if pdf_reader.metadata:
                        metadata["title"] = pdf_reader.metadata.get("/Title", "")
                        metadata["author"] = pdf_reader.metadata.get("/Author", "")
                        metadata["subject"] = pdf_reader.metadata.get("/Subject", "")
            except:
                pass
        
        return metadata


def process_multiple_files(file_paths: List[Path]) -> List[DocumentChunk]:
    processor = DocumentProcessor()
    all_chunks = []
    
    for file_path in file_paths:
        try:
            chunks = processor.process_file(file_path)
            all_chunks.extend(chunks)
        except Exception as e:
            logger.error(f"Failed to process {file_path.name}: {e}")
            continue
    
    return all_chunks
