from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings."""
    GOOGLE_API_KEY: str
    SHOPIFY_STORE_URL: str
    SHOPIFY_STOREFRONT_ACCESS_TOKEN: str
    MONGODB_URI: str
    
    # ChromaDB settings
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    
    # Model settings
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    
    # API settings
    API_V1_PREFIX: str = "/api/v1"
    
    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
