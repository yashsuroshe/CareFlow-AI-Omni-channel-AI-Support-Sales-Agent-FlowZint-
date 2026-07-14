"""
CareFlow AI — Pydantic Request/Response Schemas
All API data models and validation live here.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ─── Request Models ─────────────────────────────────────────

class ChatRequest(BaseModel):
    """Incoming chat message from frontend."""
    session_id: str = Field(..., description="Unique session identifier")
    message: str = Field(..., min_length=1, max_length=2000, description="User message text")


class SessionCreateRequest(BaseModel):
    """Optional: create session with customer info."""
    customer_name: Optional[str] = Field(None, description="Customer name for personalization")
    customer_email: Optional[str] = Field(None, description="Customer email for order lookup")


# ─── Response Models ────────────────────────────────────────

class ChatResponse(BaseModel):
    """Bot response returned to frontend."""
    response: str = Field(..., description="Bot's reply text")
    intent: str = Field(..., description="Detected intent category")
    sentiment: float = Field(..., description="Sentiment score -1.0 to 1.0")
    confidence: float = Field(..., description="Classification confidence 0.0 to 1.0")
    escalated: bool = Field(False, description="Whether escalation to human was triggered")
    escalation_risk: float = Field(0.0, description="Predicted escalation risk 0.0-1.0")
    agent_used: str = Field(..., description="Which sub-agent handled the query")
    entities: dict = Field(default_factory=dict, description="Extracted entities")
    session_id: str = Field(..., description="Session identifier")
    turn_count: int = Field(0, description="Current turn count in session")
    intent_history: list[str] = Field(default_factory=list, description="Last 5 intents")
    suggested_coupon: Optional[str] = Field(None, description="Dynamic coupon code given to angry customers")
    upsell_product: Optional[dict] = Field(None, description="Product recommended for cross-selling")

class SessionResponse(BaseModel):
    """New session creation response."""
    session_id: str
    created_at: str


class MetricsResponse(BaseModel):
    """Analytics metrics response."""
    total_conversations: int = 0
    total_messages: int = 0
    containment_rate: float = 0.0
    avg_turns_to_resolve: float = 0.0
    intent_distribution: dict = Field(default_factory=dict)
    avg_sentiment: float = 0.0
    escalation_rate: float = 0.0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    components: dict = Field(default_factory=dict)


class ImageAnalysisResponse(BaseModel):
    """Response from image analysis endpoint."""
    analysis: str
    detected_issue: str = "unknown"
    suggested_action: str = ""
    complaint_ref: str = ""


# ─── Internal Models (used between agents) ──────────────────

class IntentResult(BaseModel):
    """Output from intent classifier agent."""
    intent: str = "faq"
    entities: dict = Field(default_factory=dict)
    sentiment: float = 0.0
    confidence: float = 0.5


class AgentResponse(BaseModel):
    """Output from any sub-agent."""
    response: str
    confidence: float = 0.8
    sources: list[str] = Field(default_factory=list)
    escalate: bool = False


class EscalationDecision(BaseModel):
    """Output from escalation handler."""
    should_escalate: bool = False
    reason: str = ""
    context_summary: str = ""
