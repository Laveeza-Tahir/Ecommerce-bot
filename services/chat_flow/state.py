from typing import Dict, List, Optional
from pydantic import BaseModel


class ChatState(BaseModel):
    """State for the chat flow."""
    messages: List[Dict[str, str]] = []
    context: Dict = {}
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the state."""
        self.messages.append({"role": role, "content": content})

    def get_last_message(self) -> Optional[Dict[str, str]]:
        """Get the last message from the state."""
        return self.messages[-1] if self.messages else None

    def model_dump(self) -> Dict:
        """Convert state to dictionary."""
        return {
            "messages": self.messages,
            "context": self.context
        }

    class Config:
        """Pydantic config."""
        arbitrary_types_allowed = True