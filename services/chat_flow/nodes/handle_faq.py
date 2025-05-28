import google.generativeai as genai
from typing import Dict
from services.chat_flow.state import ChatState
from config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

async def handle_faq(state: ChatState, chroma_handler=None) -> ChatState:
    """Handle FAQ queries."""
    if not chroma_handler:
        state.add_message("assistant", "Sorry, FAQ lookup is not available at the moment.")
        return state

    try:
        query_embedding = state.context.get("query_embedding")
        if not query_embedding:
            state.add_message("assistant", "Sorry, could not process your FAQ query.")
            return state
        
        # Search for relevant FAQs
        relevant_faqs = await chroma_handler.search_faqs(
            query_embedding=query_embedding,
            n_results=3
        )
        
        if not relevant_faqs:
            state.add_message("assistant", "I couldn't find any relevant FAQs for your question.")
            return state
        
        # Generate response using relevant FAQs
        chat = model.start_chat(history=[])
        response = chat.send_message(
            f"""Answer this question using these relevant FAQs:
            Question: "{state.messages[-1]['content']}"
            FAQs: {relevant_faqs}
            
            Provide a natural, conversational response."""
        )
        
        state.add_message("assistant", response.text)
        
    except Exception as e:
        state.add_message("assistant", "Sorry, I encountered an error while searching the FAQs.")
        
    return state