import google.generativeai as genai
from typing import Dict
from services.chat_flow.state import ChatState
from config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

def handle_general_query(state: ChatState) -> ChatState:
    """Handle general queries."""
    try:
        last_message = state.messages[-1]["content"] if state.messages else ""
        
        chat = model.start_chat(history=[])
        response = chat.send_message(
            f"""You are a helpful e-commerce assistant. Answer this question:
            "{last_message}"
            
            Consider:
            1. If they're asking about products, suggest using specific product search
            2. If they're asking about policies or common questions, point them to FAQs
            3. If they want personalized suggestions, mention our recommendation feature
            4. Keep the response within 2 short, clear lines.
            Provide a helpful, conversational response."""
        )
        
        # Update state with assistant's response
        state.add_message("assistant", response.text)
        
    except Exception as e:
        state.add_message("assistant", "Sorry, I encountered an error while processing your query.")
        
    return state