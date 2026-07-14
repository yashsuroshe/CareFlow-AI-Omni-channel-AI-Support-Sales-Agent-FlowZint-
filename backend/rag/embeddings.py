"""
CareFlow AI — Gemini Embedding Wrapper
Generates text embeddings using Gemini text-embedding-004.
"""

from google import genai
from config import GEMINI_API_KEY, EMBEDDING_MODEL


# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


def get_embedding(text: str) -> list[float]:
    """Generate embedding for a single text string."""
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return result.embeddings[0].values


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of texts."""
    embeddings = []
    for text in texts:
        emb = get_embedding(text)
        embeddings.append(emb)
    return embeddings
