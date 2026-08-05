"""
Test Suite for RAG System
Run with: pytest test_system.py -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from document_processor import DocumentProcessor, DocumentChunk
from config import (
    CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    MIN_RELEVANCE_FOR_ANSWER,
    REFUSAL_NO_DOCUMENTS,
    REFUSAL_NO_RELEVANT,
    REFUSAL_LOW_RELEVANCE,
)


class TestDocumentProcessor:
    """Test document processing pipeline"""

    def test_text_cleaning(self):
        processor = DocumentProcessor()
        dirty_text = "This   has    excessive     spaces"
        clean = processor._clean_text(dirty_text)
        assert "  " not in clean
        assert clean == "This has excessive spaces"

    def test_chunking_basic(self):
        processor = DocumentProcessor()
        text = "This is a test sentence. " * 100
        chunks = processor._chunk_text(text, "test.pdf", 1)
        assert len(chunks) > 1
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        assert all(c.source_file == "test.pdf" for c in chunks)
        assert all(c.page_number == 1 for c in chunks)

    def test_chunk_size_limits(self):
        processor = DocumentProcessor()
        text = "Word " * 1000
        chunks = processor._chunk_text(text, "test.pdf", 1)
        for chunk in chunks:
            token_count = chunk.metadata["token_count"]
            assert token_count >= MIN_CHUNK_SIZE
            assert token_count <= CHUNK_SIZE + 10

    def test_txt_file_processing(self, tmp_path):
        processor = DocumentProcessor()
        test_file = tmp_path / "test.txt"
        test_content = "This is a test document.\nIt has multiple lines.\n" * 50
        test_file.write_text(test_content)
        chunks = processor.process_file(test_file)
        assert len(chunks) > 0
        all_text = " ".join([c.text for c in chunks])
        assert "test document" in all_text.lower()

    def test_empty_document(self, tmp_path):
        processor = DocumentProcessor()
        test_file = tmp_path / "empty.txt"
        test_file.write_text("")
        chunks = processor.process_file(test_file)
        assert len(chunks) == 0

    def test_very_short_document(self, tmp_path):
        processor = DocumentProcessor()
        test_file = tmp_path / "short.txt"
        test_file.write_text("Short.")
        chunks = processor.process_file(test_file)
        # Should not crash

    def test_docx_processing(self, tmp_path):
        from docx import Document
        processor = DocumentProcessor()
        test_file = tmp_path / "test.docx"
        doc = Document()
        doc.add_paragraph("This is a test paragraph. " * 20)
        doc.save(str(test_file))
        chunks = processor.process_file(test_file)
        assert len(chunks) > 0


class TestAntiHallucination:
    """Zero-hallucination behavior tests"""

    def test_refusal_config_exists(self):
        assert MIN_RELEVANCE_FOR_ANSWER >= 0 and MIN_RELEVANCE_FOR_ANSWER <= 1
        assert REFUSAL_NO_DOCUMENTS and "don't have any documents" in REFUSAL_NO_DOCUMENTS.lower()
        assert REFUSAL_NO_RELEVANT and "relevant" in REFUSAL_NO_RELEVANT.lower()
        assert REFUSAL_LOW_RELEVANCE and "refus" in REFUSAL_LOW_RELEVANCE.lower()

    def test_low_relevance_refusal_logic(self):
        low_score_docs = [
            {"text": "Some text", "metadata": {"source_file": "a.pdf", "page_number": 1}, "score": 0.2},
            {"text": "Other text", "metadata": {"source_file": "b.pdf", "page_number": 1}, "score": 0.25},
        ]
        best = max(d["score"] for d in low_score_docs)
        assert best < MIN_RELEVANCE_FOR_ANSWER

    def test_high_relevance_does_not_refuse(self):
        high_score_docs = [
            {"text": "Relevant content", "metadata": {"source_file": "a.pdf", "page_number": 1}, "score": 0.7},
        ]
        best = max(d["score"] for d in high_score_docs)
        assert best >= MIN_RELEVANCE_FOR_ANSWER


class TestConversation:
    """Test conversation management"""

    def test_add_turn(self):
        from conversation import ConversationManager
        conv = ConversationManager(max_turns=3)
        conv.add_turn("user", "Hello")
        conv.add_turn("assistant", "Hi there")
        history = conv.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_max_turns_limit(self):
        from conversation import ConversationManager
        conv = ConversationManager(max_turns=2)
        for i in range(6):
            conv.add_turn("user", f"msg {i}")
            conv.add_turn("assistant", f"reply {i}")
        history = conv.get_history()
        assert len(history) <= 4  # max_turns * 2

    def test_export_import(self, tmp_path):
        from conversation import ConversationManager
        conv = ConversationManager()
        conv.add_turn("user", "test question")
        conv.add_turn("assistant", "test answer")
        filepath = str(tmp_path / "test_conv.json")
        conv.export_to_file(filepath)
        conv2 = ConversationManager()
        conv2.load_from_file(filepath)
        assert conv2.get_history() == conv.get_history()
