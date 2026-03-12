"""
Embeddings Generation Module
Converts text chunks into vector representations
"""

import logging
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from config import EMBEDDING_MODEL, EMBEDDING_DEVICE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Handles text-to-vector conversion using sentence transformers"""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = EMBEDDING_DEVICE):
        """
        Initialize the embedding model
        
        Args:
            model_name: HuggingFace model name
            device: 'cpu' or 'cuda'
        """
        logger.info(f"Loading embedding model: {model_name}")
        
        # Auto-detect GPU if available
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            device = "cpu"
        
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Embedding model loaded on {device}")
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text string
            
        Returns:
            Numpy array of shape (embedding_dim,)
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalization for cosine similarity
        )
        return embedding
    
    def embed_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for multiple texts efficiently
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])
        
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query (alias for consistency)
        Some models have separate query/document encoders
        
        Args:
            query: Query text
            
        Returns:
            Numpy array of shape (embedding_dim,)
        """
        return self.embed_text(query)
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score between -1 and 1 (higher is more similar)
        """
        # Embeddings are already normalized, so dot product = cosine similarity
        return float(np.dot(embedding1, embedding2))
    
    def batch_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate similarity between one query and multiple documents
        
        Args:
            query_embedding: Query embedding of shape (embedding_dim,)
            doc_embeddings: Document embeddings of shape (n_docs, embedding_dim)
            
        Returns:
            Array of similarity scores of shape (n_docs,)
        """
        # Matrix multiplication for batch similarity
        similarities = np.dot(doc_embeddings, query_embedding)
        return similarities


class EmbeddingCache:
    """Simple in-memory cache for embeddings to avoid recomputation"""
    
    def __init__(self, max_size: int = 10000):
        self.cache = {}
        self.max_size = max_size
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """Retrieve cached embedding if exists"""
        return self.cache.get(text)
    
    def set(self, text: str, embedding: np.ndarray):
        """Store embedding in cache"""
        if len(self.cache) >= self.max_size:
            # Simple LRU: remove first item
            self.cache.pop(next(iter(self.cache)))
        self.cache[text] = embedding
    
    def clear(self):
        """Clear all cached embeddings"""
        self.cache.clear()


# Global embedding generator instance (singleton pattern)
_embedding_generator: Optional[EmbeddingGenerator] = None


def get_embedding_generator() -> EmbeddingGenerator:
    """
    Get or create the global embedding generator instance
    Singleton pattern to avoid loading model multiple times
    """
    global _embedding_generator
    
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    
    return _embedding_generator


def embed_documents(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Convenience function to embed a list of documents
    
    Args:
        texts: List of document texts
        batch_size: Batch size for processing
        
    Returns:
        Array of embeddings
    """
    generator = get_embedding_generator()
    return generator.embed_batch(texts, batch_size=batch_size)


def embed_query(query: str) -> np.ndarray:
    """
    Convenience function to embed a single query
    
    Args:
        query: Query text
        
    Returns:
        Query embedding
    """
    generator = get_embedding_generator()
    return generator.embed_query(query)


# Example usage and testing
if __name__ == "__main__":
    # Test the embedding system
    print("Testing Embedding System...")
    
    generator = EmbeddingGenerator()
    
    # Single text
    text = "This is a test sentence about machine learning."
    embedding = generator.embed_text(text)
    print(f"\nSingle embedding shape: {embedding.shape}")
    print(f"First 5 values: {embedding[:5]}")
    
    # Batch embeddings
    texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks.",
        "Natural language processing handles text data.",
        "Computer vision processes images.",
    ]
    
    batch_embeddings = generator.embed_batch(texts, show_progress=False)
    print(f"\nBatch embeddings shape: {batch_embeddings.shape}")
    
    # Test similarity
    query = "What is AI?"
    query_emb = generator.embed_query(query)
    
    similarities = generator.batch_similarity(query_emb, batch_embeddings)
    print(f"\nSimilarity scores for query '{query}':")
    for text, score in zip(texts, similarities):
        print(f"  {score:.3f}: {text}")
    
    # Test cache
    cache = EmbeddingCache(max_size=2)
    cache.set(texts[0], batch_embeddings[0])
    cache.set(texts[1], batch_embeddings[1])
    
    cached = cache.get(texts[0])
    print(f"\nCache test - embeddings match: {np.allclose(cached, batch_embeddings[0])}")
