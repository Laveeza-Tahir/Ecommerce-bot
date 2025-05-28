import google.generativeai as genai
from typing import Dict
from services.chat_flow.state import ChatState
from config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

async def handle_product_search(
    state: ChatState, 
    shopify_client=None,
    chroma_handler=None
) -> ChatState:
    """Handle product search queries."""
    if not (shopify_client and chroma_handler):
        state.add_message("assistant", "Sorry, product search is not available at the moment.")
        return state
        
    query_embedding = state.context.get("query_embedding")
    if not query_embedding:
        state.add_message("assistant", "Sorry, could not process your search query.")
        return state
        
    try:
        # Search for products using vector similarity
        similar_products = await chroma_handler.search_products(
            query_embedding=query_embedding,
            n_results=5
        )
        
        # Get full product details from Shopify
        product_details = []
        for product in similar_products:
            details = await shopify_client.get_product_by_id(product["id"])
            if details:
                product_details.append(details)
        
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
        
        state.add_message("assistant", response.text)
        
    except Exception as e:
        state.add_message("assistant", "Sorry, I encountered an error while searching for products.")
        
    return state