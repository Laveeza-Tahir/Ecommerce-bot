import google.generativeai as genai
from typing import Dict
from services.chat_flow.state import ChatState
from config import get_settings
from services.chromadb_handler import ChromaDBHandler
from services.embedding import EmbeddingService  # ya jo bhi aapka Shopify client class hai
from services.mongodb_handler import MongoDBHandler

mongodb_handler = MongoDBHandler()
chroma_handler = ChromaDBHandler()
embeddingservice = EmbeddingService()
# shopify_client = ShopifyClient()  # yahan config pass karen agar zaroori ho

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

async def handle_product_search(
    state: ChatState, 
    # shopify_client=None,
    chroma_handler=chroma_handler
) -> ChatState:
    """Handle product search queries."""
    # if not (shopify_client and chroma_handler):
    if not chroma_handler:
        state.add_message("assistant", "Sorry, product search is not available at the moment.")
        return state
        
    # query_embedding = state.context.get("query_embedding")
    last_message = state.messages[-1]["content"] if state.messages else ""

    if not last_message:
        state.add_message("assistant", "Sorry, could not process your search query.")
        return state
    
    # embed query
    embed_last_message = embeddingservice.generate_embedding(last_message).tolist()
    
    try:
        # Search for products using vector similarity
        similar_products = await chroma_handler.search_products(
            query_embedding=embed_last_message,
            n_results=5
        )
        if not similar_products:
            state.add_message("assistant", "I couldn't find any products matching your search.")
            return state
        
        # MongoDB se products fetch karo
        product_ids = [p["id"] for p in similar_products]
        mongo_products = await mongodb_handler.get_products_by_ids(product_ids)

        
        # Display ke liye sirf required fields nikalo
        product_details = []
        for p in mongo_products:
            product_details.append({
                "title": p.get("title"),
                "product_url": p.get("product_url"),
                "sizes": p.get("sizes"),
                "colors": p.get("colors"),
                "price": p.get("price"),
                "currency": p.get("currency"),
            })
            
        if not product_details:
            state.add_message("assistant", "I couldn't find any products matching your search.")
            return state

        # Generate response using Gemini
        chat = model.start_chat(history=[])
        response = chat.send_message(
            f"""Given these products and the user's query: "{state.messages[-1]['content']}", 
            generate a helpful response highlighting the most relevant products.
            
            Products: {product_details}
            
            Format the response in a clear, conversational way."""
        )
        
    
        # Add response to chat state
        state.add_message("assistant", response.text)
        
    except Exception as e:
        state.add_message("assistant", "Sorry, I encountered an error while searching for products.")
    
    
    
    # Retrun state with updated messages
    return state