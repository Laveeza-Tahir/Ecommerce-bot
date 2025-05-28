import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Optional
import numpy as np
from config import get_settings

settings = get_settings()

class ChromaDBHandler:
    """Handler for ChromaDB vector operations."""
    def __init__(self):
        """Initialize ChromaDB client and collections."""
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIRECTORY
        )
        
        # Create collections if they don't exist
        self.product_collection = self.client.get_or_create_collection(
            name="products",
            metadata={"description": "Product embeddings for semantic search"}
        )
        
        self.faq_collection = self.client.get_or_create_collection(
            name="faqs",
            metadata={"description": "FAQ embeddings for semantic search"}
        )
    
    async def add_product(
        self,
        product_id: str,
        embedding: List[float],
        metadata: Dict
    ) -> None:
        """Add or update a product embedding."""
        # Normalize embedding
        embedding_np = np.array(embedding)
        embedding_normalized = embedding_np / np.linalg.norm(embedding_np)
        
        self.product_collection.upsert(
            ids=[product_id],
            embeddings=[embedding_normalized.tolist()],
            metadatas=[metadata]
        )
    
    async def add_faq(
        self,
        faq_id: str,
        embedding: List[float],
        metadata: Dict
    ) -> None:
        """Add or update an FAQ embedding."""
        # Normalize embedding
        embedding_np = np.array(embedding)
        embedding_normalized = embedding_np / np.linalg.norm(embedding_np)
        
        self.faq_collection.upsert(
            ids=[faq_id],
            embeddings=[embedding_normalized.tolist()],
            metadatas=[metadata]
        )
    
    async def search_products(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar products."""
        # Normalize query embedding
        query_embedding_np = np.array(query_embedding)
        query_embedding_normalized = query_embedding_np / np.linalg.norm(query_embedding_np)
        
        results = self.product_collection.query(
            query_embeddings=[query_embedding_normalized.tolist()],
            n_results=n_results,
            where=filter_dict
        )
        
        return [
            {"id": id, "metadata": metadata, "similarity": 1 - (distance * distance) / 2}
            for id, metadata, distance in zip(
                results["ids"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ]
    
    async def search_faqs(
        self,
        query_embedding: List[float],
        n_results: int = 3,
        min_similarity: float = 0.1  # Lowered threshold since we're using L2 distance
    ) -> List[Dict]:
        """Search for relevant FAQs."""
        
        # Normalize query embedding
        query_embedding_np = np.array(query_embedding)
        query_embedding_normalized = query_embedding_np / np.linalg.norm(query_embedding_np)
        
        results = self.faq_collection.query(
            query_embeddings=[query_embedding_normalized.tolist()],
            n_results=n_results
        )
    
        
        # Convert L2 distance to cosine similarity and filter
        filtered_results = []
        for id, metadata, distance in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            # Convert L2 distance to cosine similarity
            # For normalized vectors: cosine_similarity = 1 - distance^2/2
            similarity = 1 - (distance * distance) / 2
            if similarity >= min_similarity:
                filtered_results.append({
                    "id": id,
                    "metadata": metadata,
                    "similarity": similarity
                })
        
        return filtered_results
