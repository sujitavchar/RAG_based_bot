from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from app.core.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBED_MODEL, TOP_K
)

# Load once at import time
_embedder = SentenceTransformer(EMBED_MODEL)
_pc = Pinecone(api_key=PINECONE_API_KEY)
_index = _pc.Index(PINECONE_INDEX_NAME)


def embed(text: str) -> list[float]:
    return _embedder.encode(text).tolist()


def retrieve(query: str) -> str:
    """
    Returns a context string of the top-K relevant chunks.
    This is the function WhatsApp will call too — unchanged.
    """
    query_vector = embed(query)

    results = _index.query(
        vector=query_vector,
        top_k=TOP_K,
        include_metadata=True
    )

    if not results["matches"]: # type: ignore
        return ""

    # Filter low-confidence matches
    good_matches = [
        m for m in results["matches"] # type: ignore
        if m["score"] > 0.4
    ]

    if not good_matches:
        return ""

    chunks = [m["metadata"]["text"] for m in good_matches]
    return "\n\n---\n\n".join(chunks)