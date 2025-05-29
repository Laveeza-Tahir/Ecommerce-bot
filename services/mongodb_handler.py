from motor.motor_asyncio import AsyncIOMotorClient
from typing import Dict, List, Optional
from config import get_settings
from datetime import datetime

settings = get_settings()

class MongoDBHandler:
    """Handler for MongoDB operations."""
    
    def __init__(self):
        """Initialize MongoDB client and collections."""
        self.client = AsyncIOMotorClient(settings.MONGODB_URI)
        self.db = self.client.ecommerce
        self.products = self.db.products
        self.user_interactions = self.db.user_interactions
    
    async def add_product(self, product: Dict) -> str:
        """Add or update a product in MongoDB."""
        result = await self.products.update_one(
            {"shopify_id": product["shopify_id"]},
            {"$set": product},
            upsert=True
        )
        return str(result.upserted_id) if result.upserted_id else product["shopify_id"]
    
    async def get_product(self, product_id: str) -> Optional[Dict]:
        """Retrieve a product by ID."""
        return await self.products.find_one({"shopify_id": product_id})
    
    
    async def get_products_by_ids(self, product_ids: List[str]) -> List[Dict]:
        """Retrieve multiple products by a list of product_ids."""
        cursor = self.products.find({"product_id": {"$in": product_ids}})
        return await cursor.to_list(length=None)
    
    async def filter_products(
        self,
        filters: Dict,
        sort_by: Optional[str] = None,
        sort_order: int = 1,
        limit: int = 10,
        skip: int = 0
    ) -> List[Dict]:
        """Filter and sort products based on criteria."""
        cursor = self.products.find(filters)
        
        if sort_by:
            cursor = cursor.sort(sort_by, sort_order)
        
        cursor = cursor.skip(skip).limit(limit)
        return await cursor.to_list(length=None)
    
    async def log_user_interaction(
        self,
        user_id: str,
        interaction_type: str,
        product_id: Optional[str] = None,
        query: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """Log user interactions for personalization."""
        interaction = {
            "user_id": user_id,
            "type": interaction_type,
            "timestamp": datetime.utcnow(),
            "product_id": product_id,
            "query": query
        }
        
        if metadata:
            interaction["metadata"] = metadata
        
        result = await self.user_interactions.insert_one(interaction)
        return str(result.inserted_id)
    
    async def get_user_preferences(self, user_id: str) -> Dict:
        """Get user preferences based on past interactions."""
        pipeline = [
            {"$match": {"user_id": user_id}},
            {"$sort": {"timestamp": -1}},
            {"$limit": 50},
            {
                "$group": {
                    "_id": "$user_id",
                    "viewed_products": {
                        "$addToSet": "$product_id"
                    },
                    "queries": {
                        "$addToSet": "$query"
                    },
                    "recent_categories": {
                        "$push": "$metadata.category"
                    }
                }
            }
        ]
        
        result = await self.user_interactions.aggregate(pipeline).to_list(length=1)
        return result[0] if result else {}
