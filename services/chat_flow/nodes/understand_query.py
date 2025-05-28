import google.generativeai as genai
from services.chat_flow.state import ChatState
from config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

async def understand_query(state: ChatState, embedding_service=None) -> ChatState:
    """Understand the user's query and determine the next step."""
    user_message = state.messages[-1]["content"] if state.messages else ""
    
    # Analyze query intent
    chat = model.start_chat(history=[])
    response = chat.send_message(
        f"""Analyze this e-commerce query and classify it as one of:
        - product_search
        - product_recommendation
        - faq
        - general_query
        
        Query: {user_message}
        
        Respond with only the classification."""
    )
    
    # Store intent in context
    intent = response.text.strip().lower()
    state.context["intent"] = intent
    
    # Generate query embedding if service available
    if embedding_service:
        query_embedding = embedding_service.generate_embedding(user_message)
        state.context["query_embedding"] = query_embedding.tolist()  # Convert numpy array to list for serialization
    
    return state
