"""
Test Suite for College Knowledge Assistant
Run with: pytest test_system.py -v
"""

import pytest
import sys
from pathlib import Path
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from document_processor import DocumentProcessor, DocumentChunk
from embeddings import EmbeddingGenerator
from retrieval import VectorStore, Retriever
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
        """Test text cleaning functionality"""
        processor = DocumentProcessor()
        
        # Test whitespace removal
        dirty_text = "This   has    excessive     spaces"
        clean = processor._clean_text(dirty_text)
        assert "  " not in clean
        assert clean == "This has excessive spaces"
    
    def test_chunking_basic(self):
        """Test basic text chunking"""
        processor = DocumentProcessor()
        
        # Create text long enough to chunk
        text = "This is a test sentence. " * 100
        chunks = processor._chunk_text(text, "test.pdf", 1)
        
        # Should create multiple chunks
        assert len(chunks) > 1
        
        # Each chunk should be DocumentChunk
        assert all(isinstance(c, DocumentChunk) for c in chunks)
        
        # Chunks should have metadata
        assert all(c.source_file == "test.pdf" for c in chunks)
        assert all(c.page_number == 1 for c in chunks)
    
    def test_chunk_size_limits(self):
        """Test that chunks respect size limits"""
        processor = DocumentProcessor()
        
        text = "Word " * 1000
        chunks = processor._chunk_text(text, "test.pdf", 1)
        
        # All chunks should be within limits
        for chunk in chunks:
            token_count = chunk.metadata["token_count"]
            assert token_count >= MIN_CHUNK_SIZE
            assert token_count <= CHUNK_SIZE + 10  # Allow small overflow
    
    def test_txt_file_processing(self, tmp_path):
        """Test TXT file processing"""
        processor = DocumentProcessor()
        
        # Create temporary TXT file
        test_file = tmp_path / "test.txt"
        test_content = "This is a test document.\nIt has multiple lines.\n" * 50
        test_file.write_text(test_content)
        
        # Process file
        chunks = processor.process_file(test_file)
        
        # Should create chunks
        assert len(chunks) > 0
        
        # Content should be preserved
        all_text = " ".join([c.text for c in chunks])
        assert "test document" in all_text.lower()


class TestEmbeddings:
    """Test embedding generation"""
    
    def test_embedding_generation(self):
        """Test single text embedding"""
        generator = EmbeddingGenerator()
        
        text = "This is a test sentence for embedding."
        embedding = generator.embed_text(text)
        
        # Should be numpy array
        assert isinstance(embedding, np.ndarray)
        
        # Should have correct dimension
        assert embedding.shape == (generator.embedding_dim,)
        
        # Should be normalized (L2 norm ≈ 1)
        norm = np.linalg.norm(embedding)
        assert 0.99 <= norm <= 1.01
    
    def test_batch_embedding(self):
        """Test batch embedding generation"""
        generator = EmbeddingGenerator()
        
        texts = [
            "First test sentence.",
            "Second test sentence.",
            "Third test sentence."
        ]
        
        embeddings = generator.embed_batch(texts, show_progress=False)
        
        # Should have correct shape
        assert embeddings.shape == (len(texts), generator.embedding_dim)
        
        # All should be normalized
        norms = np.linalg.norm(embeddings, axis=1)
        assert all(0.99 <= n <= 1.01 for n in norms)
    
    def test_similarity_calculation(self):
        """Test similarity calculation"""
        generator = EmbeddingGenerator()
        
        # Same text should have high similarity
        text = "Machine learning is awesome"
        emb1 = generator.embed_text(text)
        emb2 = generator.embed_text(text)
        
        similarity = generator.similarity(emb1, emb2)
        assert similarity > 0.99  # Should be nearly identical
        
        # Different texts should have lower similarity
        emb3 = generator.embed_text("Cooking recipes for dinner")
        similarity_diff = generator.similarity(emb1, emb3)
        assert similarity_diff < 0.5  # Should be quite different


class TestVectorStore:
    """Test vector storage and retrieval"""
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample document chunks"""
        return [
            DocumentChunk(
                text="Machine learning is a subset of artificial intelligence.",
                source_file="ai.pdf",
                page_number=1,
                chunk_index=0,
                metadata={"token_count": 10}
            ),
            DocumentChunk(
                text="Deep learning uses neural networks with multiple layers.",
                source_file="ai.pdf",
                page_number=2,
                chunk_index=1,
                metadata={"token_count": 12}
            ),
            DocumentChunk(
                text="Python is a popular programming language.",
                source_file="programming.pdf",
                page_number=1,
                chunk_index=0,
                metadata={"token_count": 8}
            )
        ]
    
    def test_add_documents(self, sample_chunks, tmp_path):
        """Test adding documents to vector store"""
        store = VectorStore(persist_directory=tmp_path / "test_db")
        
        # Add chunks
        store.add_documents(sample_chunks)
        
        # Check stats
        stats = store.get_stats()
        assert stats["total_chunks"] == len(sample_chunks)
        assert stats["unique_documents"] == 2  # ai.pdf and programming.pdf
    
    def test_search_basic(self, sample_chunks, tmp_path):
        """Test basic search functionality"""
        store = VectorStore(persist_directory=tmp_path / "test_db")
        store.add_documents(sample_chunks)
        
        # Search for relevant query
        results = store.search("What is machine learning?", top_k=2)
        
        # Should return results
        assert len(results) > 0
        
        # Results should have required fields
        assert all("text" in r for r in results)
        assert all("metadata" in r for r in results)
        assert all("score" in r for r in results)
        
        # Top result should be relevant
        assert "machine learning" in results[0]["text"].lower()
    
    def test_search_with_filter(self, sample_chunks, tmp_path):
        """Test search with metadata filtering"""
        store = VectorStore(persist_directory=tmp_path / "test_db")
        store.add_documents(sample_chunks)
        
        # Search only in ai.pdf
        results = store.search(
            "What is AI?",
            filter_metadata={"source_file": "ai.pdf"}
        )
        
        # All results should be from ai.pdf
        assert all(r["metadata"]["source_file"] == "ai.pdf" for r in results)


class TestRetriever:
    """Test retrieval engine"""
    
    @pytest.fixture
    def setup_retriever(self, tmp_path):
        """Set up retriever with sample data"""
        store = VectorStore(persist_directory=tmp_path / "test_db")
        
        chunks = [
            DocumentChunk(
                text="Photosynthesis is the process by which plants convert light into energy.",
                source_file="biology.pdf",
                page_number=1,
                chunk_index=0,
                metadata={"token_count": 15}
            ),
            DocumentChunk(
                text="Cellular respiration breaks down glucose to produce ATP.",
                source_file="biology.pdf",
                page_number=2,
                chunk_index=1,
                metadata={"token_count": 12}
            )
        ]
        
        store.add_documents(chunks)
        return Retriever(store)
    
    def test_basic_retrieval(self, setup_retriever):
        """Test basic retrieval"""
        retriever = setup_retriever
        
        results = retriever.retrieve("How do plants make energy?", top_k=2)
        
        # Should return results
        assert len(results) > 0
        
        # Should be relevant
        assert "photosynthesis" in results[0]["text"].lower()
    
    def test_context_aware_retrieval(self, setup_retriever):
        """Test retrieval with conversation context"""
        retriever = setup_retriever
        
        conversation_history = [
            "Tell me about plant biology",
            "Plants use photosynthesis..."
        ]
        
        results, contextualized_query = retriever.retrieve_with_context(
            query="How does this process work?",
            conversation_history=conversation_history,
            top_k=2
        )
        
        # Should include context in query
        assert "plant" in contextualized_query.lower() or "photosynthesis" in contextualized_query.lower()
        
        # Should still return results
        assert len(results) > 0


class TestIntegration:
    """Integration tests for complete pipeline"""
    
    def test_end_to_end_query(self, tmp_path):
        """Test complete query pipeline"""
        # 1. Create test document
        test_file = tmp_path / "test.txt"
        test_file.write_text("""
        Quantum mechanics is a fundamental theory in physics.
        It describes nature at the scale of atoms and subatomic particles.
        Unlike classical mechanics, quantum mechanics is probabilistic.
        """ * 20)  # Repeat to create multiple chunks
        
        # 2. Process document
        processor = DocumentProcessor()
        chunks = processor.process_file(test_file)
        assert len(chunks) > 0
        
        # 3. Add to vector store
        store = VectorStore(persist_directory=tmp_path / "test_db")
        store.add_documents(chunks)
        
        # 4. Query
        results = store.search("What is quantum mechanics?", top_k=3)
        
        # 5. Verify results
        assert len(results) > 0
        assert "quantum mechanics" in results[0]["text"].lower()
        assert results[0]["score"] > 0.5  # Should be reasonably confident


class TestPhase1AntiHallucination:
    """Phase 1: Zero-hallucination behavior (refusal and relevance threshold)."""

    def test_refusal_config_exists(self):
        """Refusal messages and relevance threshold are defined."""
        assert MIN_RELEVANCE_FOR_ANSWER >= 0 and MIN_RELEVANCE_FOR_ANSWER <= 1
        assert REFUSAL_NO_DOCUMENTS and "don't have any documents" in REFUSAL_NO_DOCUMENTS.lower()
        assert REFUSAL_NO_RELEVANT and "relevant" in REFUSAL_NO_RELEVANT.lower()
        assert REFUSAL_LOW_RELEVANCE and "refus" in REFUSAL_LOW_RELEVANCE.lower()

    def test_low_relevance_refusal_logic(self):
        """When best retrieval score is below threshold, we should refuse (logic check)."""
        # Simulated retrieved_docs with low scores
        low_score_docs = [
            {"text": "Some text", "metadata": {"source_file": "a.pdf", "page_number": 1}, "score": 0.2},
            {"text": "Other text", "metadata": {"source_file": "b.pdf", "page_number": 1}, "score": 0.25},
        ]
        best = max(d["score"] for d in low_score_docs)
        assert best < MIN_RELEVANCE_FOR_ANSWER
        # Same condition as in main.py: refuse when best_score < MIN_RELEVANCE_FOR_ANSWER
        should_refuse = best < MIN_RELEVANCE_FOR_ANSWER
        assert should_refuse is True

    def test_high_relevance_does_not_refuse(self):
        """When best retrieval score is above threshold, we should not refuse."""
        high_score_docs = [
            {"text": "Relevant content", "metadata": {"source_file": "a.pdf", "page_number": 1}, "score": 0.7},
        ]
        best = max(d["score"] for d in high_score_docs)
        assert best >= MIN_RELEVANCE_FOR_ANSWER
        should_refuse = best < MIN_RELEVANCE_FOR_ANSWER
        assert should_refuse is False

    def test_retrieval_scores_present(self, tmp_path):
        """Retrieved documents include score so we can enforce relevance threshold."""
        store = VectorStore(persist_directory=tmp_path / "test_db")
        chunks = [
            DocumentChunk(
                text="Machine learning is a subset of AI.",
                source_file="ai.pdf",
                page_number=1,
                chunk_index=0,
                metadata={"token_count": 8},
            ),
        ]
        store.add_documents(chunks)
        results = store.search("What is machine learning?", top_k=1)
        assert len(results) > 0
        assert "score" in results[0]
        assert 0 <= results[0]["score"] <= 1


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_document(self, tmp_path):
        """Test processing empty document"""
        processor = DocumentProcessor()
        
        test_file = tmp_path / "empty.txt"
        test_file.write_text("")
        
        chunks = processor.process_file(test_file)
        assert len(chunks) == 0  # Should handle gracefully
    
    def test_very_short_document(self, tmp_path):
        """Test processing very short document"""
        processor = DocumentProcessor()
        
        test_file = tmp_path / "short.txt"
        test_file.write_text("Short.")
        
        chunks = processor.process_file(test_file)
        # May or may not create chunks depending on MIN_CHUNK_SIZE
        # Should not crash
    
    def test_search_empty_store(self, tmp_path):
        """Test searching empty vector store"""
        store = VectorStore(persist_directory=tmp_path / "empty_db")
        
        results = store.search("test query")
        assert len(results) == 0  # Should return empty list


# Performance benchmarks (optional)
class TestPerformance:
    """Performance benchmarks"""
    
    def test_embedding_speed(self, benchmark):
        """Benchmark embedding generation"""
        generator = EmbeddingGenerator()
        texts = ["Test sentence"] * 100
        
        result = benchmark(
            generator.embed_batch,
            texts,
            show_progress=False
        )
        
        assert len(result) == 100
    
    def test_search_speed(self, benchmark, tmp_path):
        """Benchmark search speed"""
        # Setup
        store = VectorStore(persist_directory=tmp_path / "bench_db")
        processor = DocumentProcessor()
        
        # Create large document
        test_file = tmp_path / "large.txt"
        test_file.write_text("Test sentence. " * 10000)
        
        chunks = processor.process_file(test_file)
        store.add_documents(chunks)
        
        # Benchmark search
        result = benchmark(
            store.search,
            "test query",
            top_k=5
        )
        
        assert len(result) > 0


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
