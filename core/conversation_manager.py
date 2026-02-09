from typing import List, Dict
from datetime import datetime

class Message:
    def __init__(self, role: str, content: str, model: str = None, 
                 timestamp: datetime = None):
        self.role = role  # "user" or "assistant"
        self.content = content
        self.model = model  # Which LLM generated this (for assistant messages)
        self.timestamp = timestamp or datetime.now()
    
    def to_dict(self) -> Dict[str, str]:
        return {
            "role": self.role,
            "content": self.content
        }

class ConversationManager:
    """Manages chat history and context window"""
    
    def __init__(self, max_messages: int = 10):
        self.messages: List[Message] = []
        self.max_messages = max_messages
    
    def add_message(self, role: str, content: str, model: str = None):
        """Add a message to history"""
        msg = Message(role, content, model)
        self.messages.append(msg)
        
        # Trim to max_messages (keep recent context)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_context(self, last_n: int = 5) -> List[Dict[str, str]]:
        """Get recent messages for context"""
        recent = self.messages[-last_n:] if len(self.messages) > last_n else self.messages
        return [msg.to_dict() for msg in recent]
    
    def get_context_string(self, last_n: int = 3) -> str:
        """Get formatted context string for LLM routing"""
        recent = self.messages[-last_n:] if len(self.messages) > last_n else self.messages
        
        if not recent:
            return "No previous context"
        
        context_lines = []
        for msg in recent:
            role_label = "User" if msg.role == "user" else f"Assistant ({msg.model})"
            context_lines.append(f"{role_label}: {msg.content[:150]}...")
        
        return "\n".join(context_lines)
    
    def get_last_user_query(self) -> str:
        """Get the most recent user message"""
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return ""
    
    def clear(self):
        """Clear all conversation history"""
        self.messages = []
    
    def export_history(self) -> List[Dict]:
        """Export full history with metadata"""
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "model": msg.model,
                "timestamp": msg.timestamp.isoformat()
            }
            for msg in self.messages
        ]