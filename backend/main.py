"""
CareFlow AI — FastAPI Application Entry Point
Multi-agent RAG-powered customer care bot API.
"""

import uuid
import base64
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from config import FRONTEND_URL, BACKEND_HOST, BACKEND_PORT, GEMINI_API_KEY, GEMINI_MODEL
from models.schemas import (
    ChatRequest, ChatResponse, SessionResponse,
    MetricsResponse, HealthResponse, ImageAnalysisResponse,
)
from models.database import init_db, log_conversation, ConversationLog, engine
from data.seed_db import seed_orders
from rag.knowledge_loader import load_knowledge_base
from memory.conversation import memory
from agents.intent_classifier import classify_intent
from agents.router import route_to_agent
from escalation.handler import check_escalation, get_escalation_message
from google import genai as _genai

_vision_client = _genai.Client(api_key=GEMINI_API_KEY)


# ─── Lifespan (startup/shutdown) ────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database, seed data, and load knowledge base on startup."""
    print("🚀 CareFlow AI starting up...")
    init_db()
    seed_orders()
    load_knowledge_base()
    print("✅ CareFlow AI ready!")
    yield
    print("👋 CareFlow AI shutting down...")


# ─── App Setup ──────────────────────────────────────────────

app = FastAPI(
    title="CareFlow AI",
    description="Multi-agent RAG-powered customer care bot for ShopEase e-commerce",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:3000", "http://localhost:3001", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helper: compute escalation risk ────────────────────────

def _compute_escalation_risk(session_id: str, intent_result, turn_count: int) -> float:
    """Compute a 0.0-1.0 escalation risk score based on multiple signals."""
    sentiment_hist = [
        m.get("sentiment", 0.0)
        for m in memory.get_history(session_id, max_turns=6)
        if m.get("role") == "user" and "sentiment" in m
    ]
    risk = 0.0
    if intent_result.sentiment < -0.4:
        risk += 0.3
    if intent_result.confidence < 0.5:
        risk += 0.2
    if turn_count >= 10:
        risk += 0.2
    # Worsening sentiment trend
    if len(sentiment_hist) >= 2 and sentiment_hist[-1] < sentiment_hist[0] - 0.3:
        risk += 0.3
    return round(min(risk, 1.0), 2)


def _get_intent_history(session_id: str) -> list:
    """Get list of last 5 detected intents for the session."""
    return [
        m.get("intent", "")
        for m in memory.get_history(session_id, max_turns=5)
        if m.get("role") == "user" and m.get("intent")
    ]


# ─── Routes ─────────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    from rag.vector_store import get_or_create_collection
    collection = get_or_create_collection()

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        components={
            "database": "connected",
            "vector_store": f"{collection.count()} chunks loaded",
            "memory": f"{memory.get_all_sessions_count()} active sessions",
        },
    )


@app.post("/api/session", response_model=SessionResponse)
async def create_session():
    """Create a new chat session."""
    session_id = str(uuid.uuid4())
    memory.create_session(session_id)

    return SessionResponse(
        session_id=session_id,
        created_at=datetime.utcnow().isoformat(),
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint — the core of CareFlow AI.

    Pipeline:
    1. Get/create session & add user message to memory
    2. Classify intent (intent, entities, sentiment, confidence)
    3. Compute escalation risk score proactively
    4. Check hard escalation triggers
    5. Route to specialized sub-agent
    6. Add bot response to memory & log
    7. Return structured response with all signals
    """
    session_id = request.session_id
    message = request.message

    # Ensure session exists
    memory.get_session(session_id)

    # Add user message to memory
    memory.add_message(session_id, "user", message)

    # Get conversation history for context
    history_text = memory.get_history_text(session_id, max_turns=5)

    # Step 1: Classify intent
    intent_result = await classify_intent(message, history_text)

    # Step 2: Compute derived signals
    turn_count = memory.get_turn_count(session_id)
    escalation_risk = _compute_escalation_risk(session_id, intent_result, turn_count)
    intent_hist = _get_intent_history(session_id)

    # Step 3: Check hard escalation triggers
    escalation = check_escalation(session_id, intent_result, intent_result.confidence)

    if escalation.should_escalate:
        escalation_msg = get_escalation_message()
        memory.add_message(session_id, "assistant", escalation_msg, {"escalated": True})

        log_conversation(
            session_id=session_id, role="user", message=message,
            intent=intent_result.intent, sentiment=intent_result.sentiment,
            agent_used="escalation_handler", escalated=True,
        )
        log_conversation(
            session_id=session_id, role="assistant", message=escalation_msg,
            intent=intent_result.intent, agent_used="escalation_handler", escalated=True,
        )

        return ChatResponse(
            response=escalation_msg,
            intent=intent_result.intent,
            sentiment=intent_result.sentiment,
            confidence=intent_result.confidence,
            escalated=True,
            escalation_risk=1.0,
            agent_used="escalation_handler",
            entities=intent_result.entities,
            session_id=session_id,
            turn_count=turn_count,
            intent_history=intent_hist,
        )

    # Step 4: Route to appropriate agent
    agent_response, agent_name = await route_to_agent(intent_result, message, history_text)

    # Step 5: Check if agent wants to escalate
    if agent_response.escalate:
        escalation_msg = get_escalation_message()
        final_response = f"{agent_response.response}\n\n{escalation_msg}"
        memory.add_message(session_id, "assistant", final_response, {"escalated": True})
    else:
        final_response = agent_response.response
        memory.add_message(session_id, "assistant", final_response)

    # Step 6: Smart Value Adds (Hackathon Winning Features)
    suggested_coupon = None
    upsell_product = None
    
    # Auto-Apology Coupon for Angry Customers
    if escalation_risk > 0.7 or (intent_result.sentiment < -0.5 and intent_result.intent == "complaints"):
        suggested_coupon = "SORRY500"
        final_response += "\n\nWe sincerely apologize for the inconvenience. Here is a ₹500 coupon code to attach to your next order: **SORRY500**."
        
    # Smart Upsell for Happy Tracking Customers
    if intent_result.intent == "order_tracking" and intent_result.sentiment > 0:
        import random
        upsells = [
            {"name": "1-Year Extended Warranty", "price": "₹999", "emoji": "🛡️"},
            {"name": "Priority VIP Shipping", "price": "₹149", "emoji": "🚀"},
            {"name": "Premium Gift Wrapping", "price": "₹99", "emoji": "🎁"}
        ]
        upsell_product = random.choice(upsells)
        final_response += f"\n\nWould you like to add an upgrade to this order?"

    # Step 7: Log to database
    log_conversation(
        session_id=session_id, role="user", message=message,
        intent=intent_result.intent, sentiment=intent_result.sentiment,
        agent_used=agent_name,
    )
    log_conversation(
        session_id=session_id, role="assistant", message=final_response,
        intent=intent_result.intent, agent_used=agent_name,
        escalated=agent_response.escalate,
    )

    return ChatResponse(
        response=final_response,
        intent=intent_result.intent,
        sentiment=intent_result.sentiment,
        confidence=intent_result.confidence,
        escalated=agent_response.escalate,
        escalation_risk=escalation_risk,
        agent_used=agent_name,
        entities=intent_result.entities,
        session_id=session_id,
        turn_count=turn_count,
        intent_history=intent_hist,
        suggested_coupon=suggested_coupon,
        upsell_product=upsell_product,
    )


@app.post("/api/analyze-image", response_model=ImageAnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    session_id: str = Form(...),
    message: str = Form(default="Please analyze this image"),
):
    """
    Gemini Vision endpoint — analyze uploaded images for product complaints.
    Customer can attach photo of damaged/wrong product for instant AI analysis.
    """
    contents = await file.read()
    b64_data = base64.b64encode(contents).decode("utf-8")
    mime = file.content_type or "image/jpeg"

    from datetime import datetime
    ref = f"CMP-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

    prompt = (
        f"You are a customer care agent for ShopEase e-commerce. "
        f"A customer has uploaded an image with this message: '{message}'. "
        f"Analyze the image carefully and:\n"
        f"1. Describe what you see in the image\n"
        f"2. Identify the issue (damaged product, wrong item, packaging problem, etc.)\n"
        f"3. Provide a helpful, empathetic customer service response\n"
        f"4. Suggest a concrete resolution step\n"
        f"Complaint reference: {ref}\n"
        f"Be concise but thorough. Format with clear sections."
    )

    try:
        response = _vision_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64_data}},
                    ]
                }
            ],
        )
        analysis_text = response.text.strip()

        # Extract issue type from response
        lower = analysis_text.lower()
        if "damage" in lower or "broken" in lower or "crack" in lower:
            detected = "damaged_product"
            action = "Initiate replacement or refund request"
        elif "wrong" in lower or "incorrect" in lower or "different" in lower:
            detected = "wrong_item"
            action = "Arrange return pickup and correct item dispatch"
        elif "packaging" in lower or "box" in lower:
            detected = "packaging_issue"
            action = "Log packaging complaint and arrange replacement"
        else:
            detected = "general_complaint"
            action = "Review image and contact customer within 24 hours"

        # Log to conversation memory if session exists
        memory.add_message(
            session_id, "user",
            f"[Image attached] {message}",
            {"image_complaint": True, "complaint_ref": ref},
        )
        memory.add_message(session_id, "assistant", analysis_text)

        return ImageAnalysisResponse(
            analysis=analysis_text,
            detected_issue=detected,
            suggested_action=action,
            complaint_ref=ref,
        )

    except Exception as e:
        print(f"Image analysis error: {e}")
        return ImageAnalysisResponse(
            analysis=f"I apologize, I couldn't analyze the image at this time. Your complaint (Ref: {ref}) has been logged and our team will review it within 24 hours.",
            detected_issue="unknown",
            suggested_action="Manual review by support team",
            complaint_ref=ref,
        )


@app.get("/api/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get analytics metrics from conversation logs."""
    from sqlmodel import Session as DBSession, select, func

    with DBSession(engine) as session:
        total_sessions_result = session.exec(
            select(func.count(func.distinct(ConversationLog.session_id)))
        ).first()
        total_sessions = total_sessions_result or 0

        total_messages_result = session.exec(
            select(func.count(ConversationLog.id))
        ).first()
        total_messages = total_messages_result or 0

        escalated_sessions_result = session.exec(
            select(func.count(func.distinct(ConversationLog.session_id))).where(
                ConversationLog.escalated == True
            )
        ).first()
        escalated_sessions = escalated_sessions_result or 0

        escalation_rate = (escalated_sessions / total_sessions) if total_sessions > 0 else 0.0
        containment_rate = 1.0 - escalation_rate

        avg_sentiment_result = session.exec(
            select(func.avg(ConversationLog.sentiment)).where(
                ConversationLog.role == "user",
                ConversationLog.sentiment.is_not(None),
            )
        ).first()
        avg_sentiment = float(avg_sentiment_result) if avg_sentiment_result else 0.0

        intent_rows = session.exec(
            select(ConversationLog.intent, func.count(ConversationLog.id)).where(
                ConversationLog.role == "user",
                ConversationLog.intent.is_not(None),
            ).group_by(ConversationLog.intent)
        ).all()

        total_intents = sum(count for _, count in intent_rows) if intent_rows else 1
        intent_distribution = {
            intent: round(count / total_intents, 2)
            for intent, count in intent_rows
        } if intent_rows else {}

        avg_turns = round((total_messages / 2) / total_sessions, 1) if total_sessions > 0 else 0.0

    return MetricsResponse(
        total_conversations=total_sessions,
        total_messages=total_messages,
        containment_rate=round(containment_rate, 2),
        avg_turns_to_resolve=avg_turns,
        intent_distribution=intent_distribution,
        avg_sentiment=round(avg_sentiment, 2),
        escalation_rate=round(escalation_rate, 2),
    )


# ─── Run ────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=BACKEND_HOST, port=BACKEND_PORT)
