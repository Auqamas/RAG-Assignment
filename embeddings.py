"""Local embeddings with sentence-transformers.

The model is all-MiniLM-L6-v2. Each text becomes a 384-number vector.
"""

import os

from sentence_transformers import SentenceTransformer

MODEL_ID = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384

_model = None


def get_model():
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        print(f"Loading local model {MODEL_ID}...")
        _model = SentenceTransformer(MODEL_ID)
    return _model


def embed_texts(texts):
    """Return one 384-number vector for each text."""
    vectors = get_model().encode(list(texts), normalize_embeddings=True)
    result = []
    for vector in vectors:
        values = vector.tolist()
        if len(values) != EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                f"Expected a {EMBEDDING_DIMENSIONS}-dimension embedding "
                f"from {MODEL_ID}, but received {len(values)} numbers."
            )
        result.append(values)
    return result


def require_env(name):
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill in the value."
        )
    return value
