"""
CareFlow AI — Order Tracking Agent
Handles order status, tracking, and delivery queries.
"""

from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL, COMPANY_NAME, SUPPORT_EMAIL, SUPPORT_PHONE, MULTILINGUAL_INSTRUCTION
from models.schemas import AgentResponse
from models.database import get_order_by_id, get_orders_by_email
from rag.vector_store import query_similar


client = genai.Client(api_key=GEMINI_API_KEY)

ORDER_AGENT_PROMPT = """You are {company}'s Order Specialist, part of the CareFlow AI customer care system. You help customers track orders, check delivery status, and resolve order-related issues.

RULES:
1. Always verify the order ID before providing details.
2. Use the order data provided to give accurate, specific answers.
3. Be empathetic and professional.
4. If you cannot find the order, ask for the correct Order ID or registered email.
5. Never make up order information — only use provided data.
6. If the issue requires human intervention, say: "I'd like to connect you with a specialist who can help further."
7. For pending orders, reassure the customer that processing has begun.
8. For in_transit orders, provide the tracking ID and estimated delivery.
9. For delivered orders, confirm delivery date and mention return eligibility if applicable.
10. Keep responses concise but helpful. Use bullet points for multiple details.

Contact info for escalation: {support_email} or {support_phone}

Available order data:
{order_context}

Relevant policies:
{rag_context}

Conversation history:
{history}

Customer query: {message}

Respond naturally as a helpful customer care agent:

{multilingual}"""


def _format_order(order) -> str:
    """Format an order object into readable text."""
    if order is None:
        return "No order found."
    return (
        f"Order ID: {order.order_id}\n"
        f"Product: {order.product}\n"
        f"Quantity: {order.quantity}\n"
        f"Price: ₹{order.price:.2f}\n"
        f"Status: {order.status}\n"
        f"Order Date: {order.order_date}\n"
        f"Delivery Date: {order.delivery_date or 'Not yet delivered'}\n"
        f"Tracking ID: {order.tracking_id or 'Not yet assigned'}\n"
        f"Return Eligible: {'Yes' if order.return_eligible else 'No'}\n"
        f"Return Window: {order.return_window_end or 'N/A'}"
    )


async def handle_order_query(
    message: str,
    entities: dict,
    history_text: str,
) -> AgentResponse:
    """Handle order tracking and status queries."""
    # Try to find order from entities
    order_context = "No order found matching the query."
    order_id = entities.get("order_id")
    email = entities.get("email")

    if order_id:
        order = get_order_by_id(order_id)
        if order:
            order_context = _format_order(order)
    elif email:
        orders = get_orders_by_email(email)
        if orders:
            order_context = "\n---\n".join([_format_order(o) for o in orders])

    # Get relevant knowledge
    rag_results = query_similar(message, n_results=3)
    rag_context = "\n\n".join([r["text"] for r in rag_results]) if rag_results else "No relevant policies found."

    prompt = ORDER_AGENT_PROMPT.format(
        company=COMPANY_NAME,
        support_email=SUPPORT_EMAIL,
        support_phone=SUPPORT_PHONE,
        order_context=order_context,
        rag_context=rag_context,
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
            confidence=0.85 if order_id and order_context != "No order found matching the query." else 0.5,
            sources=[r["metadata"].get("source", "") for r in rag_results],
        )
    except Exception as e:
        print(f"Order agent error: {e}")
        return AgentResponse(
            response=f"I apologize, but I'm having trouble looking up your order right now. Please try again or contact us at {SUPPORT_EMAIL}.",
            confidence=0.2,
            escalate=True,
        )
