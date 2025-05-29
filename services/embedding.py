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
        """Generate embedding for a product by combining all important fields including variants."""
        if not product:
            return np.array([])
        text_parts = [
            str(product.get('title', '')),
            str(product.get('description', '')),
            str(product.get('product_type', '')),
            str(product.get('vendor', '')),
            str(product.get('compare_at_price'))
            if product.get('compare_at_price')
            else str(product.get('price', '')),
            str(product.get('currency', '')),
            ",".join(product.get('colors', [])) if isinstance(product.get('colors', []), list) else str(product.get('colors', '')),
            ",".join(product.get('sizes', [])) if isinstance(product.get('sizes', []), list) else str(product.get('sizes', '')),
            str(product.get('available', '')),
        ]

        # Variants info ko bhi text me add karo
        variants = product.get('variants', [])
        variant_texts = []
        for v in variants:
            variant_parts = [
                str(v.get('title', '')),
                str(v.get('available', '')),
                str(v.get('quantity', '')),
                str(v.get('compare_at_price'))
                if v.get('compare_at_price')
                else str(v.get('price', '')),
                str(v.get('currency', '')),
                ",".join([f"{opt['name']}:{opt['value']}" for opt in v.get('selectedOptions', [])]) if v.get('selectedOptions') else ""
            ]
            variant_texts.append(" ".join([part for part in variant_parts if part]))
        if variant_texts:
            text_parts.append(" ".join(variant_texts))

        text = " ".join([part for part in text_parts if part])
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
