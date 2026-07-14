"""
CareFlow AI — Complaints Agent
Handles escalated complaints with empathy and resolution steps.
"""

from datetime import datetime
from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL, COMPANY_NAME, SUPPORT_EMAIL, SUPPORT_PHONE, MULTILINGUAL_INSTRUCTION
from models.schemas import AgentResponse
from models.database import get_order_by_id
from rag.vector_store import query_similar


client = genai.Client(api_key=GEMINI_API_KEY)

COMPLAINTS_AGENT_PROMPT = """You are {company}'s Complaints Resolution Specialist, part of the CareFlow AI customer care system. You handle escalated complaints with empathy and urgency.

RULES:
1. Always acknowledge the customer's frustration FIRST before anything else.
2. Apologize sincerely before offering solutions.
3. Provide concrete next steps with specific timelines.
4. For high-severity issues (damaged product, wrong item, payment problems), offer compensation: 10% discount coupon or ₹200 ShopEase Wallet credit.
5. Generate a complaint reference number in format: CMP-{timestamp}
6. If the issue cannot be resolved by you, escalate to human with full context summary.
7. Be specific about resolution timelines (e.g., "within 24-48 hours" not "soon").
8. Never be defensive. Always take the customer's side.

Complaint Reference Number: CMP-{ref_number}

Complaint Procedures:
{rag_context}

Order Data (if relevant):
{order_context}

Conversation history:
{history}

Customer complaint: {message}

Respond with empathy and provide a clear resolution path:

{multilingual}"""


async def handle_complaint(
    message: str,
    entities: dict,
    history_text: str,
) -> AgentResponse:
    """Handle customer complaints with empathy and resolution steps."""
    # Get order context if available
    order_context = "No specific order referenced."
    order_id = entities.get("order_id")
    if order_id:
        order = get_order_by_id(order_id)
        if order:
            from agents.order_agent import _format_order
            order_context = _format_order(order)

    # Get complaint procedures context
    rag_results = query_similar(f"complaint resolution procedure escalation {message}", n_results=4)
    rag_context = "\n\n".join([r["text"] for r in rag_results]) if rag_results else "Standard complaint handling applies."

    # Generate reference number
    ref_number = datetime.utcnow().strftime("%Y%m%d%H%M%S")

    prompt = COMPLAINTS_AGENT_PROMPT.format(
        company=COMPANY_NAME,
        timestamp=ref_number,
        ref_number=ref_number,
        support_email=SUPPORT_EMAIL,
        support_phone=SUPPORT_PHONE,
        rag_context=rag_context,
        order_context=order_context,
        history=history_text,
        message=message,
        multilingual=MULTILINGUAL_INSTRUCTION,
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0.4},
        )

        return AgentResponse(
            response=response.text.strip(),
            confidence=0.75,
            sources=[r["metadata"].get("source", "") for r in rag_results],
        )
    except Exception as e:
        print(f"Complaints agent error: {e}")
        return AgentResponse(
            response=f"I sincerely apologize for the inconvenience. Your complaint has been logged with reference CMP-{ref_number}. Our senior team will contact you within 4 hours at your registered email. You can also reach us at {SUPPORT_PHONE}.",
            confidence=0.3,
            escalate=True,
        )
