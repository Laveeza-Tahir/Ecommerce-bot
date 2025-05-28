from typing import Dict, List, Tuple, Optional, Annotated
from langgraph.graph import StateGraph, Graph
import google.generativeai as genai
from config import get_settings
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

settings = get_settings()

# Configure Gemini
genai.configure(api_key=settings.GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-pro')

class ChatState(BaseModel):
    """State for the chat flow."""
    messages: List[Dict[str, str]] = []
    context: Dict = {}
    current_step: str = "understand_query"
    next_step: Optional[str] = None

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the state."""
        self.messages.append({"role": role, "content": content})

    def get_last_message(self) -> Optional[Dict[str, str]]:
        """Get the last message from the state."""
        return self.messages[-1] if self.messages else None
    

def create_chat_flow(
    shopify_client,
    embedding_service,
    chroma_handler,
    mongodb_handler
) -> Graph:
    """Create the LangGraph conversation flow with the latest API."""
    
    workflow = StateGraph(ChatState)
    
    async def understand_query(state: ChatState) -> Tuple[ChatState, str]:
        """Understand the user's query and determine next step."""
        user_message = state.messages[-1]["content"]
        
        # Analyze query intent
        chat = model.start_chat(history=[])
        response = await chat.send_message(
            f"""Analyze this e-commerce query and classify it as one of:
            - product_search
            - product_recommendation
            - faq
            - general_query
            
            Query: {user_message}
            
            Respond with only the classification."""
        )
        
        intent = response.text.strip().lower()
        state.context["intent"] = intent
        
        # Generate query embedding
        query_embedding = embedding_service.generate_embedding(user_message)
        state.context["query_embedding"] = query_embedding
        
        return state, intent
    
    async def handle_product_search(state: ChatState) -> ChatState:
        """Handle product search queries."""
        query_embedding = state.context["query_embedding"]
        
        # Search for products using vector similarity
        similar_products = await chroma_handler.search_products(
            query_embedding=query_embedding,
            n_results=5
        )
        
        # Get full product details from Shopify
        product_details = []
        for product in similar_products:
            details = await shopify_client.get_product_by_id(product["id"])
            product_details.append(details)
        
        # Generate response using Gemini
        chat = model.start_chat(history=[])
        response = await chat.send_message(
            f"""Given these products and the user's query: "{state.messages[-1]['content']}", 
            generate a helpful response highlighting the most relevant products.
            
            Products: {product_details}
            
            Format the response in a clear, conversational way."""
        )
        
        state.messages.append({"role": "assistant", "content": response.text})
        return state
    
    async def handle_product_recommendation(state: ChatState) -> ChatState:
        """Handle product recommendation queries."""
        # Get user preferences if available
        user_id = state.context.get("user_id")
        user_prefs = await mongodb_handler.get_user_preferences(user_id) if user_id else {}
        
        # Combine query embedding with user preferences
        query_embedding = state.context["query_embedding"]
        
        # Search for recommended products
        recommended_products = await chroma_handler.search_products(
            query_embedding=query_embedding,
            n_results=5,
            filter_dict={"category": {"$in": user_prefs.get("recent_categories", [])}}
        )
        
        # Get full product details
        product_details = []
        for product in recommended_products:
            details = await shopify_client.get_product_by_id(product["id"])
            product_details.append(details)
        
        # Generate personalized response
        chat = model.start_chat(history=[])
        response = await chat.send_message(
            f"""Generate personalized product recommendations based on:
            User Query: "{state.messages[-1]['content']}"
            User Preferences: {user_prefs}
            Available Products: {product_details}
            
            Format the response in a helpful, conversational way."""
        )
        
        state.messages.append({"role": "assistant", "content": response.text})
        return state
    
    async def handle_faq(state: ChatState) -> ChatState:
        """Handle FAQ queries."""
        query_embedding = state.context["query_embedding"]
        
        # Search for relevant FAQs
        relevant_faqs = await chroma_handler.search_faqs(
            query_embedding=query_embedding,
            n_results=3
        )
        
        if not relevant_faqs:
            # Fall back to general query if no relevant FAQs found
            return await handle_general_query(state)
        
        # Generate response using relevant FAQs
        chat = model.start_chat(history=[])
        response = await chat.send_message(
            f"""Answer this question using these relevant FAQs:
            Question: "{state.messages[-1]['content']}"
            FAQs: {relevant_faqs}
            
            Provide a natural, conversational response."""
        )
        
        state.messages.append({"role": "assistant", "content": response.text})
        return state
    
    async def handle_general_query(state: ChatState) -> ChatState:
        """Handle general queries."""
        chat = model.start_chat(history=[])
        response = await chat.send_message(
            f"""You are a helpful e-commerce assistant. Answer this question:
            "{state.messages[-1]['content']}"
            
            If relevant, guide the user to ask about products or check FAQs."""
        )
        
        state.messages.append({"role": "assistant", "content": response.text})
        return state
      # Add nodes to the graph
    workflow.add_node("understand_query", understand_query)
    workflow.add_node("product_search", handle_product_search)
    workflow.add_node("product_recommendation", handle_product_recommendation)
    workflow.add_node("faq", handle_faq)
    workflow.add_node("general_query", handle_general_query)

    # Define conditional edges
    workflow.add_conditional_edges(
        "understand_query",
        lambda x: x.context.get("intent", "general_query"),
        {
            "product_search": lambda x: x.context["intent"] == "product_search",
            "product_recommendation": lambda x: x.context["intent"] == "product_recommendation",
            "faq": lambda x: x.context["intent"] == "faq",
            "general_query": lambda x: x.context["intent"] == "general_query",
        }
    )

    # End states
    workflow.set_finish_states(["product_search", "product_recommendation", "faq", "general_query"])
    
    # Set entry point
    workflow.set_entry_point("understand_query")
    
    return workflow.compile()
