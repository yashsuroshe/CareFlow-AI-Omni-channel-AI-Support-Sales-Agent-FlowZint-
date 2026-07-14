"""
CareFlow AI — Knowledge Base Loader
Loads markdown documents, chunks them, and stores in ChromaDB.
"""

import os
import re
from config import CHUNK_SIZE, CHUNK_OVERLAP
from rag.vector_store import add_documents, get_or_create_collection


KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks by paragraphs, respecting chunk_size."""
    paragraphs = re.split(r"\n\n+", text.strip())
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk += ("\n\n" + para) if current_chunk else para
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # If single paragraph exceeds chunk_size, split by sentences
            if len(para) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                current_chunk = ""
                for sent in sentences:
                    if len(current_chunk) + len(sent) + 1 <= chunk_size:
                        current_chunk += (" " + sent) if current_chunk else sent
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sent
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def load_knowledge_base():
    """Load all markdown files from knowledge_base directory into ChromaDB."""
    collection = get_or_create_collection()

    # Skip if already loaded
    if collection.count() > 0:
        print(f"Knowledge base already loaded ({collection.count()} chunks). Skipping.")
        return

    all_ids = []
    all_texts = []
    all_metadatas = []

    kb_path = os.path.normpath(KNOWLEDGE_BASE_DIR)
    if not os.path.exists(kb_path):
        print(f"Knowledge base directory not found: {kb_path}")
        return

    for filename in sorted(os.listdir(kb_path)):
        if not filename.endswith(".md"):
            continue

        filepath = os.path.join(kb_path, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        doc_name = filename.replace(".md", "").replace("_", " ").title()
        chunks = chunk_text(content)

        for i, chunk in enumerate(chunks):
            doc_id = f"{filename}__chunk_{i}"
            all_ids.append(doc_id)
            all_texts.append(chunk)
            all_metadatas.append({
                "source": filename,
                "document": doc_name,
                "chunk_index": i,
            })

    if all_texts:
        add_documents(all_ids, all_texts, all_metadatas)
        print(f"Loaded {len(all_texts)} chunks from {len(os.listdir(kb_path))} documents.")
    else:
        print("No knowledge base documents found.")


if __name__ == "__main__":
    load_knowledge_base()
