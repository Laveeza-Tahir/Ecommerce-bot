import google.generativeai as genai
from typing import Dict
from services.chat_flow.state import ChatState
from config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

async def handle_product_recommendation(state: ChatState, shopify_client=None, chroma_handler=None, mongodb_handler=None) -> ChatState:
    """Handle product recommendation queries."""
    if not all([shopify_client, chroma_handler]):
        state.add_message("assistant", "Sorry, product recommendations are not available at the moment.")
        return state

    try:
        # Get user preferences if available
        user_id = state.context.get("user_id")
        user_prefs = await mongodb_handler.get_user_preferences(user_id) if mongodb_handler and user_id else {}
        
        # Get query embedding
        query_embedding = state.context.get("query_embedding")
        if not query_embedding:
            state.add_message("assistant", "Sorry, could not process your recommendation request.")
            return state
        
        # Search for recommended products
        filter_dict = {"category": {"$in": user_prefs.get("recent_categories", [])}} if user_prefs else {}
        recommended_products = await chroma_handler.search_products(
            query_embedding=query_embedding,
            n_results=5,
            filter_dict=filter_dict
        )
        
        # Get full product details
        product_details = []
        for product in recommended_products:
            details = await shopify_client.get_product_by_id(product["id"])
            if details:
                product_details.append(details)
        
        if not product_details:
            state.add_message("assistant", "I couldn't find any products to recommend at the moment.")
            return state
            
        # Generate personalized response
        chat = model.start_chat(history=[])
        response = chat.send_message(
            f"""Generate personalized product recommendations based on:
            User Query: "{state.messages[-1]['content']}"
            User Preferences: {user_prefs if user_prefs else 'No previous preferences found'}
            Available Products: {product_details}
            
            Format the response in a helpful, conversational way."""
        )
        
        state.add_message("assistant", response.text)
        
    except Exception as e:
        state.add_message("assistant", "Sorry, I encountered an error while generating recommendations.")
        
    return state