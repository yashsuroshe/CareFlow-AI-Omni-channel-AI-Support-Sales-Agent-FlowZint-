"""
CareFlow AI — FAQ Agent
Handles general questions about products, shipping, policies, and company info.
"""

from google import genai
from config import GEMINI_API_KEY, GEMINI_MODEL, COMPANY_NAME, SUPPORT_EMAIL, MULTILINGUAL_INSTRUCTION
from models.schemas import AgentResponse
from rag.vector_store import query_similar


client = genai.Client(api_key=GEMINI_API_KEY)

FAQ_AGENT_PROMPT = """You are {company}'s General Customer Care Assistant, part of the CareFlow AI system. You answer general questions about products, shipping, policies, and company information.

RULES:
1. Answer ONLY based on the provided knowledge base — never fabricate information.
2. If the answer isn't in the knowledge base, say: "I don't have specific information about that. Let me connect you with a team member who can help, or you can email us at {support_email}."
3. Keep answers concise and helpful — use bullet points for lists.
4. For complex queries, break the answer into clear numbered steps.
5. Stay on topic — you are an e-commerce customer care agent for {company}, not a general AI assistant.
6. For greetings, respond warmly and ask how you can help today.
7. For out-of-scope questions, politely redirect to {company}-related topics.

Knowledge Base Context:
{rag_context}

Conversation history:
{history}

Customer query: {message}

Respond helpfully and concisely:

{multilingual}"""


async def handle_faq_query(
    message: str,
    entities: dict,
    history_text: str,
) -> AgentResponse:
    """Handle general FAQ, product info, shipping, and greeting queries."""
    # Get relevant knowledge base chunks
    rag_results = query_similar(message, n_results=5)
    rag_context = "\n\n".join([r["text"] for r in rag_results]) if rag_results else "No specific information found in knowledge base."

    prompt = FAQ_AGENT_PROMPT.format(
        company=COMPANY_NAME,
        support_email=SUPPORT_EMAIL,
        rag_context=rag_context,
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
            confidence=0.8 if rag_results else 0.4,
            sources=[r["metadata"].get("source", "") for r in rag_results],
        )
    except Exception as e:
        print(f"FAQ agent error: {e}")
        return AgentResponse(
            response=f"I'm sorry, I'm having a bit of trouble right now. Please try again or email us at {SUPPORT_EMAIL} for assistance.",
            confidence=0.2,
            escalate=True,
        )
