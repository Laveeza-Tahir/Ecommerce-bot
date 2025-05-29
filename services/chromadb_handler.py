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
        self.product_collection.upsert(
            ids=[product_id],
            embeddings=[embedding],
            metadatas=[metadata]
        )
    
    async def add_faq(
        self,
        faq_id: str,
        embedding: List[float],
        metadata: Dict
    ) -> None:
        """Add or update an FAQ embedding."""
        self.faq_collection.upsert(
            ids=[faq_id],
            embeddings=[embedding],
            metadatas=[metadata]
        )
    
    async def search_products(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar products."""
        results = self.product_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_dict
        )
        return [
            {"id": id, "metadata": metadata, "distance": distance}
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
        min_similarity: float = 0.7
    ) -> List[Dict]:
        """Search for relevant FAQs."""
        results = self.faq_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        # Filter by similarity threshold
        filtered_results = []
        for id, metadata, distance in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            similarity = 1 - distance  # Convert distance to similarity
            if similarity >= min_similarity:
                filtered_results.append({
                    "id": id,
                    "metadata": metadata,
                    "similarity": similarity
                })
        
        return filtered_results
