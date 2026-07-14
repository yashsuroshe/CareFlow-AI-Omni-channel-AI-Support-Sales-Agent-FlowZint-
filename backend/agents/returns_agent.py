"""
CareFlow AI — Returns & Refund Agent
Handles return requests, refund status, and exchange queries.
"""

from google import genai
from config import (
    GEMINI_API_KEY, GEMINI_MODEL, COMPANY_NAME,
    SUPPORT_EMAIL, REFUND_PROCESSING_DAYS, RETURN_WINDOW_DAYS, MULTILINGUAL_INSTRUCTION,
)
from models.schemas import AgentResponse
from models.database import get_order_by_id, get_orders_by_email
from rag.vector_store import query_similar


client = genai.Client(api_key=GEMINI_API_KEY)

RETURNS_AGENT_PROMPT = """You are {company}'s Returns & Refund Specialist, part of the CareFlow AI customer care system. You help customers with returns, exchanges, and refunds.

RULES:
1. Check return eligibility using order data (return_eligible field + return_window_end date).
2. If eligible, guide through the return process step by step.
3. If not eligible, explain why clearly and empathetically (e.g., beyond {return_window} day window, non-returnable category).
4. Standard refund processing time: {refund_days} business days after item is received.
5. Never approve returns outside the policy window.
6. For damaged items, always recommend escalating to the complaints team.
7. ShopEase Wallet refund option is instant (within 2 hours).
8. Keep responses warm, clear, and action-oriented.

Return Policy Context:
{rag_context}

Order Data:
{order_context}

Conversation history:
{history}

Customer query: {message}

Respond naturally as a helpful returns specialist:

{multilingual}"""


async def handle_returns_query(
    message: str,
    entities: dict,
    history_text: str,
) -> AgentResponse:
    """Handle return, refund, and exchange queries."""
    order_context = "No order found. Please provide your Order ID or registered email to check return eligibility."
    order_id = entities.get("order_id")
    email = entities.get("email")

    if order_id:
        order = get_order_by_id(order_id)
        if order:
            from agents.order_agent import _format_order
            order_context = _format_order(order)
    elif email:
        orders = get_orders_by_email(email)
        if orders:
            from agents.order_agent import _format_order
            order_context = "\n---\n".join([_format_order(o) for o in orders])

    # Get return policy context
    rag_results = query_similar(f"return refund exchange policy {message}", n_results=4)
    rag_context = "\n\n".join([r["text"] for r in rag_results]) if rag_results else "No relevant policy found."

    prompt = RETURNS_AGENT_PROMPT.format(
        company=COMPANY_NAME,
        return_window=RETURN_WINDOW_DAYS,
        refund_days=REFUND_PROCESSING_DAYS,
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
            config={"temperature": 0.3},
        )

        return AgentResponse(
            response=response.text.strip(),
            confidence=0.8,
            sources=[r["metadata"].get("source", "") for r in rag_results],
        )
    except Exception as e:
        print(f"Returns agent error: {e}")
        return AgentResponse(
            response=f"I'm having trouble processing your return request right now. Please email us at {SUPPORT_EMAIL} with your Order ID and we'll get back to you within 24 hours.",
            confidence=0.2,
            escalate=True,
        )
