"""
CareFlow AI — Central Configuration
All constants, thresholds, and model settings live here.
No magic numbers in logic files.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API Keys ────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# ─── Model Configuration ────────────────────────────────────
GEMINI_MODEL: str = "gemini-3.1-flash-lite"
EMBEDDING_MODEL: str = "gemini-embedding-001"
MULTILINGUAL_INSTRUCTION: str = (
    "LANGUAGE RULE: Detect the language of the customer's message and ALWAYS respond "
    "in the SAME language. Supported languages: "
    "English, Hindi (हिंदी), Tamil (தமிழ்), Telugu (తెలుగు), Bengali (বাংলা), "
    "Marathi (मराठी), Gujarati (ગુજરાતી), Kannada (ಕನ್ನಡ), Malayalam (മലയാളം), "
    "Punjabi (ਪੰਜਾਬੀ), Urdu (اردو), French (Français), Arabic (العربية), "
    "Chinese (中文), Spanish (Español), and Hinglish (Hindi-English mix). "
    "If the customer writes in Tamil, respond in Tamil. If Bengali, respond in Bengali. "
    "NEVER switch languages. Match the customer's language exactly."
)

# ─── RAG Configuration ──────────────────────────────────────
RAG_TOP_K: int = 5
RAG_SIMILARITY_THRESHOLD: float = 0.7
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
CHROMA_COLLECTION: str = "careflow_knowledge"
CHROMA_PERSIST_DIR: str = "chroma_data"

# ─── Conversation Configuration ─────────────────────────────
MAX_CONVERSATION_TURNS: int = 20
SESSION_TIMEOUT_MINUTES: int = 30

# ─── Escalation Thresholds ──────────────────────────────────
SENTIMENT_ESCALATION_THRESHOLD: float = -0.6
CONFIDENCE_ESCALATION_THRESHOLD: float = 0.3
MAX_ESCALATION_TURNS: int = 20
CONSECUTIVE_LOW_CONFIDENCE_LIMIT: int = 4

# ─── Intent Categories ──────────────────────────────────────
VALID_INTENTS: list[str] = [
    "order_tracking",
    "returns",
    "refund",
    "complaints",
    "product_info",
    "shipping",
    "greeting",
    "faq",
    "out_of_scope",
]

# ─── Agent Routing Map ──────────────────────────────────────
AGENT_MAP: dict[str, str] = {
    "order_tracking": "order_agent",
    "returns": "returns_agent",
    "refund": "returns_agent",
    "complaints": "complaints_agent",
    "product_info": "faq_agent",
    "shipping": "faq_agent",
    "greeting": "faq_agent",
    "faq": "faq_agent",
    "out_of_scope": "faq_agent",
}

# ─── Server Configuration ───────────────────────────────────
BACKEND_HOST: str = "0.0.0.0"
BACKEND_PORT: int = 8000
FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:3000")

# ─── Company Info (for prompts) ─────────────────────────────
COMPANY_NAME: str = "ShopEase"
COMPANY_TAGLINE: str = "Your Trusted Online Shopping Destination"
REFUND_PROCESSING_DAYS: int = 7
RETURN_WINDOW_DAYS: int = 15
SUPPORT_EMAIL: str = "support@shopease.com"
SUPPORT_PHONE: str = "+91-1800-123-4567"
