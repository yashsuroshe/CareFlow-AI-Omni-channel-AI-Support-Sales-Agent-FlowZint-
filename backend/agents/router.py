"""
CareFlow AI — Agent Router
Routes classified intents to the appropriate specialized sub-agent.
"""

from config import AGENT_MAP
from models.schemas import IntentResult, AgentResponse
from agents.order_agent import handle_order_query
from agents.returns_agent import handle_returns_query
from agents.complaints_agent import handle_complaint
from agents.faq_agent import handle_faq_query


async def route_to_agent(
    intent_result: IntentResult,
    message: str,
    history_text: str,
) -> tuple[AgentResponse, str]:
    """
    Route the user message to the appropriate sub-agent based on classified intent.

    Returns:
        tuple of (AgentResponse, agent_name)
    """
    agent_key = AGENT_MAP.get(intent_result.intent, "faq_agent")

    if agent_key == "order_agent":
        response = await handle_order_query(message, intent_result.entities, history_text)
    elif agent_key == "returns_agent":
        response = await handle_returns_query(message, intent_result.entities, history_text)
    elif agent_key == "complaints_agent":
        response = await handle_complaint(message, intent_result.entities, history_text)
    else:
        response = await handle_faq_query(message, intent_result.entities, history_text)

    return response, agent_key
