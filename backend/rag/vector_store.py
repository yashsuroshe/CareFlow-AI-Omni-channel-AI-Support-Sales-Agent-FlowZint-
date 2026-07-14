"""
CareFlow AI — ChromaDB Vector Store
Handles document storage and similarity search.
"""

import chromadb
from config import CHROMA_COLLECTION, CHROMA_PERSIST_DIR, RAG_TOP_K
from rag.embeddings import get_embedding


# Initialize ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def get_or_create_collection():
    """Get or create the knowledge base collection."""
    return chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(doc_ids: list[str], texts: list[str], metadatas: list[dict] = None):
    """Add documents with embeddings to ChromaDB."""
    collection = get_or_create_collection()

    # Generate embeddings
    embeddings = [get_embedding(text) for text in texts]

    collection.add(
        ids=doc_ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas or [{}] * len(texts),
    )
    print(f"Added {len(texts)} documents to ChromaDB collection '{CHROMA_COLLECTION}'.")


def query_similar(query_text: str, n_results: int = RAG_TOP_K) -> list[dict]:
    """Find the most similar documents to a query."""
    collection = get_or_create_collection()

    # Check if collection has documents
    if collection.count() == 0:
        return []

    query_embedding = get_embedding(query_text)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Format results
    formatted = []
    for i in range(len(results["ids"][0])):
        formatted.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    return formatted
