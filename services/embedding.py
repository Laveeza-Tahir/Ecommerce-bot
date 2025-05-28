from sentence_transformers import SentenceTransformer
from typing import List, Dict, Union
import numpy as np
from config import get_settings

settings = get_settings()

class EmbeddingService:
    """Service for generating embeddings using Sentence Transformers."""
    
    def __init__(self):
        """Initialize the embedding model."""
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.model.encode(text)
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        return self.model.encode(texts)
    
    def get_product_embedding(self, product: Dict) -> np.ndarray:
        """Generate embedding for a product by combining its title and description."""
        text = f"{product['title']} {product.get('description', '')}"
        return self.generate_embedding(text)
    
    def get_faq_embedding(self, faq: Dict) -> np.ndarray:
        """Generate embedding for an FAQ by combining question and answer."""
        text = f"{faq['question']} {faq['answer']}"
        return self.generate_embedding(text)
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        return np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
