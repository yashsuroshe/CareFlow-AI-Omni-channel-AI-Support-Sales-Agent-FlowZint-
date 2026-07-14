"""
CareFlow AI — Conversation Memory Manager
Maintains multi-turn context per session using in-memory storage.
"""

from datetime import datetime, timedelta
from config import MAX_CONVERSATION_TURNS, SESSION_TIMEOUT_MINUTES


class ConversationMemory:
    """In-memory conversation history manager."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}

    def create_session(self, session_id: str) -> dict:
        """Create a new conversation session."""
        self._sessions[session_id] = {
            "history": [],
            "created_at": datetime.utcnow().isoformat(),
            "last_active": datetime.utcnow().isoformat(),
            "turn_count": 0,
            "escalated": False,
            "consecutive_low_confidence": 0,
        }
        return self._sessions[session_id]

    def get_session(self, session_id: str) -> dict | None:
        """Get session data, create if doesn't exist."""
        if session_id not in self._sessions:
            return self.create_session(session_id)

        session = self._sessions[session_id]

        # Check timeout
        last_active = datetime.fromisoformat(session["last_active"])
        if datetime.utcnow() - last_active > timedelta(minutes=SESSION_TIMEOUT_MINUTES):
            # Session expired, create new one
            return self.create_session(session_id)

        return session

    def add_message(self, session_id: str, role: str, content: str, metadata: dict = None):
        """Add a message to the conversation history."""
        session = self.get_session(session_id)

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }
        session["history"].append(message)
        session["last_active"] = datetime.utcnow().isoformat()

        if role == "user":
            session["turn_count"] += 1

        # Trim history to max turns (keep last N pairs)
        max_messages = MAX_CONVERSATION_TURNS * 2
        if len(session["history"]) > max_messages:
            session["history"] = session["history"][-max_messages:]

    def get_history(self, session_id: str, max_turns: int = None) -> list[dict]:
        """Get conversation history formatted for LLM context."""
        session = self.get_session(session_id)
        history = session["history"]

        if max_turns:
            # Get last N turns (each turn is user + assistant)
            history = history[-(max_turns * 2):]

        return history

    def get_history_text(self, session_id: str, max_turns: int = 5) -> str:
        """Get history as formatted text string for prompts."""
        history = self.get_history(session_id, max_turns)
        if not history:
            return "No previous conversation."

        lines = []
        for msg in history:
            role = "Customer" if msg["role"] == "user" else "Agent"
            lines.append(f"{role}: {msg['content']}")

        return "\n".join(lines)

    def get_turn_count(self, session_id: str) -> int:
        """Get the number of user turns in the session."""
        session = self.get_session(session_id)
        return session["turn_count"]

    def update_low_confidence(self, session_id: str, is_low: bool):
        """Track consecutive low confidence responses."""
        session = self.get_session(session_id)
        if is_low:
            session["consecutive_low_confidence"] += 1
        else:
            session["consecutive_low_confidence"] = 0

    def get_consecutive_low_confidence(self, session_id: str) -> int:
        """Get count of consecutive low confidence responses."""
        session = self.get_session(session_id)
        return session["consecutive_low_confidence"]

    def mark_escalated(self, session_id: str):
        """Mark session as escalated to human."""
        session = self.get_session(session_id)
        session["escalated"] = True

    def is_escalated(self, session_id: str) -> bool:
        """Check if session has been escalated."""
        session = self.get_session(session_id)
        return session.get("escalated", False)

    def get_all_sessions_count(self) -> int:
        """Get total number of sessions."""
        return len(self._sessions)


# Global singleton instance
memory = ConversationMemory()
