"""
CareFlow AI — Escalation Handler
Determines when a conversation should be escalated to a human agent.
"""

from config import (
    SENTIMENT_ESCALATION_THRESHOLD,
    CONFIDENCE_ESCALATION_THRESHOLD,
    MAX_ESCALATION_TURNS,
    CONSECUTIVE_LOW_CONFIDENCE_LIMIT,
    SUPPORT_EMAIL,
    SUPPORT_PHONE,
)
from models.schemas import IntentResult, EscalationDecision
from memory.conversation import memory


def check_escalation(
    session_id: str,
    intent_result: IntentResult,
    agent_confidence: float,
) -> EscalationDecision:
    """
    Check if the conversation should be escalated to a human agent.

    Escalation triggers:
    1. Very negative sentiment + multiple turns
    2. Very low classification confidence
    3. Multiple consecutive low-confidence responses
    4. Too many turns without resolution
    """
    reasons = []

    turn_count = memory.get_turn_count(session_id)
    consecutive_low = memory.get_consecutive_low_confidence(session_id)

    # Check sentiment-based escalation
    if intent_result.sentiment < SENTIMENT_ESCALATION_THRESHOLD and turn_count >= 3:
        reasons.append(f"Customer frustration detected (sentiment: {intent_result.sentiment:.2f}) after {turn_count} turns")

    # Check confidence-based escalation
    if intent_result.confidence < CONFIDENCE_ESCALATION_THRESHOLD:
        reasons.append(f"Low intent classification confidence ({intent_result.confidence:.2f})")

    # Check consecutive low confidence
    is_low = agent_confidence < 0.5
    memory.update_low_confidence(session_id, is_low)
    if consecutive_low >= CONSECUTIVE_LOW_CONFIDENCE_LIMIT:
        reasons.append(f"{consecutive_low} consecutive low-confidence responses")

    # Check turn limit
    if turn_count >= MAX_ESCALATION_TURNS:
        reasons.append(f"Conversation exceeded {MAX_ESCALATION_TURNS} turns without resolution")

    if reasons:
        # Build context summary for human agent
        history_text = memory.get_history_text(session_id, max_turns=10)
        context = (
            f"ESCALATION SUMMARY\n"
            f"Session: {session_id}\n"
            f"Turns: {turn_count}\n"
            f"Last Intent: {intent_result.intent}\n"
            f"Sentiment: {intent_result.sentiment:.2f}\n"
            f"Reasons: {'; '.join(reasons)}\n\n"
            f"CONVERSATION HISTORY:\n{history_text}"
        )

        memory.mark_escalated(session_id)

        return EscalationDecision(
            should_escalate=True,
            reason="; ".join(reasons),
            context_summary=context,
        )

    return EscalationDecision(should_escalate=False)


def get_escalation_message() -> str:
    """Get the standard escalation message shown to the customer."""
    return (
        "I understand this is frustrating, and I want to make sure you get the best help possible. "
        "I'm connecting you with a senior customer care specialist who can resolve this for you. "
        f"They'll reach out within the next 30 minutes.\n\n"
        f"In the meantime, you can also reach us at:\n"
        f"📧 Email: {SUPPORT_EMAIL}\n"
        f"📞 Phone: {SUPPORT_PHONE} (Mon-Sat, 9 AM - 8 PM)"
    )
