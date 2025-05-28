from typing import Dict
from langgraph.graph import StateGraph, Graph
from .state import ChatState
import asyncio
# Import node handlers
from .nodes.understand_query import understand_query
from .nodes.handle_product_search import handle_product_search
from .nodes.handle_product_recommendation import handle_product_recommendation
from .nodes.handle_faq import handle_faq
from .nodes.handle_general_query import handle_general_query
from functools import partial

def create_chat_flow(
    shopify_client,
    embedding_service,
    chroma_handler,
    mongodb_handler
) -> Graph:
    """Create the LangGraph conversation flow with the latest API."""
    
    workflow = StateGraph(ChatState)
    
    # Add nodes to the graph
    workflow.add_node("understand_query", partial(understand_query, embedding_service=embedding_service))
    workflow.add_node("product_search", handle_product_search)
    workflow.add_node("product_recommendation", handle_product_recommendation)
    workflow.add_node("faq", partial(handle_faq, chroma_handler=chroma_handler))
    workflow.add_node("general_query", handle_general_query)

    # Define the router function that determines the next node
    def router(state: ChatState) -> str:
        """Route to the next node based on the intent in the state context."""
        return state.context.get("intent", "general_query")

    # Add conditional edges from understand_query to other nodes
    workflow.add_conditional_edges(
        "understand_query",
        router,
        {
            "product_search": "product_search",
            "product_recommendation": "product_recommendation",
            "faq": "faq",
            "general_query": "general_query"
        }
    )

    # Set end states
    workflow.set_finish_point(["product_search", "product_recommendation", "faq", "general_query"])
    
    # Set entry point
    workflow.set_entry_point("understand_query")
    
    return workflow.compile()