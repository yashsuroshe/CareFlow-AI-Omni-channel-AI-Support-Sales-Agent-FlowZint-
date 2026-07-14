"""
CareFlow AI — Intent Classifier Agent
Classifies user intent, extracts entities, and scores sentiment using Gemini.
"""

import json
from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL, VALID_INTENTS
from models.schemas import IntentResult


client = genai.Client(api_key=GEMINI_API_KEY)

INTENT_CLASSIFIER_PROMPT = """You are an intent classifier for an e-commerce customer care system called ShopEase.

Analyze the customer message and return a JSON object with:
- "intent": one of {valid_intents}
- "entities": extracted entities like {{"order_id": "...", "product": "...", "email": "...", "date": "..."}} (only include found entities, use null for not found)
- "sentiment": float from -1.0 (very angry/frustrated) to 1.0 (very happy/satisfied). 0.0 is neutral.
- "confidence": float from 0.0 to 1.0 indicating how confident you are in the intent classification

Intent definitions:
- order_tracking: Customer wants to track, check status, or find their order
- returns: Customer wants to return an item
- refund: Customer wants a refund or asks about refund status
- complaints: Customer is making a complaint about service, quality, or experience
- product_info: Customer asks about product details, features, availability, or pricing
- shipping: Customer asks about shipping times, costs, or policies
- greeting: Customer says hello, hi, or initial greeting
- faq: General questions about account, payment methods, policies
- out_of_scope: The message is unrelated to e-commerce customer care

Important rules:
- For order_id, look for patterns like ORD-XXXX-XXX or just mention of "order" + numbers
- Sentiment should reflect emotional tone: complaints/frustration = negative, thanks/satisfaction = positive
- If the message is ambiguous, set confidence lower
- Always return valid JSON, no markdown formatting

Conversation history:
{history}

Customer message: {message}

Return ONLY valid JSON:"""


async def classify_intent(message: str, history_text: str = "No previous conversation.") -> IntentResult:
    """Classify user intent, extract entities, and score sentiment."""
    prompt = INTENT_CLASSIFIER_PROMPT.format(
        valid_intents=VALID_INTENTS,
        history=history_text,
        message=message,
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0.1,
            },
        )

        result_text = response.text.strip()
        result_data = json.loads(result_text)

        # Validate intent
        intent = result_data.get("intent", "faq")
        if intent not in VALID_INTENTS:
            intent = "faq"

        # Clamp values
        sentiment = max(-1.0, min(1.0, float(result_data.get("sentiment", 0.0))))
        confidence = max(0.0, min(1.0, float(result_data.get("confidence", 0.5))))

        return IntentResult(
            intent=intent,
            entities=result_data.get("entities", {}),
            sentiment=sentiment,
            confidence=confidence,
        )

    except Exception as e:
        print(f"Intent classification error: {e}")
        return IntentResult(
            intent="faq",
            entities={},
            sentiment=0.0,
            confidence=0.3,
        )
