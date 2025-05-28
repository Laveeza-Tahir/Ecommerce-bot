from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Optional
import json
from datetime import datetime
from loguru import logger

from config import get_settings
from services.graphql_client import ShopifyClient
from services.embedding import EmbeddingService
from services.chromadb_handler import ChromaDBHandler
from services.mongodb_handler import MongoDBHandler
from services.langgraph_flow import create_chat_flow, ChatState

# Initialize settings
settings = get_settings()

# Setup logging
logger.add(
    "logs/app.log",
    rotation="500 MB",
    level="INFO",
    serialize=True
)

app = FastAPI(title="E-commerce AI Chatbot")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
shopify_client = ShopifyClient()
embedding_service = EmbeddingService()
chroma_handler = ChromaDBHandler()
mongodb_handler = MongoDBHandler()

# Create chat flow
chat_flow = create_chat_flow(
    shopify_client,
    embedding_service,
    chroma_handler,
    mongodb_handler
)

class ChatRequest(BaseModel):
    """Chat request model."""
    message: str
    user_id: Optional[str] = None
    language: Optional[str] = "en"


class ChatResponse(BaseModel):
    """Chat response model."""
    response: str
    context: Optional[Dict] = None


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Handle chat requests."""
    try:
        # Initialize chat state
        state = ChatState(
            messages=[{"role": "user", "content": request.message}],
            context={
                "user_id": request.user_id,
                "language": request.language,
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        # Execute chat flow
        final_state = await chat_flow.ainvoke(state)
        
        # Log the interaction
        await mongodb_handler.log_user_interaction(
            user_id=request.user_id or "anonymous",
            interaction_type="chat",
            query=request.message,
            metadata={"language": request.language}
        )
        
        # Access the final state messages and context
        final_messages = final_state["messages"]
        last_message = final_messages[-1] if final_messages else {"content": "No response generated"}
          # Filter out large data from context
        filtered_context = {
            k: v for k, v in final_state.get("context", {}).items()
            if k not in ["query_embedding", "embeddings"]  # Add any other large fields to exclude
        }
        
        # Return response
        return ChatResponse(
            response=last_message["content"],
            context=filtered_context
        )
    
    except Exception as e:
        logger.exception(f"Error processing chat request: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your request"
        )


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    
    try:
        # Load FAQs and generate embeddings
        with open("faqs.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            faqs = data["faqs"]
        
        for faq in faqs:
            embedding = embedding_service.get_faq_embedding(faq)
            await chroma_handler.add_faq(
                faq_id=faq["id"],
                embedding=embedding.tolist(),
                metadata=faq
            )
        
        logger.info("Successfully initialized services and loaded FAQs")
    
    except Exception as e:
        logger.exception(f"Error during startup: {str(e)}")
        raise