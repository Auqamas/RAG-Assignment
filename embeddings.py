"""Gemini API embeddings for cloud-friendly deployment.

Uses gemini-embedding-001 with 768 dimensions.
Documents use RETRIEVAL_DOCUMENT and queries use RETRIEVAL_QUERY.
"""

import math
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

MODEL_ID = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"

_client = None


def require_env(name):
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill in the value."
        )
    return value


def get_client():
    """Create one Gemini client and reuse it."""
    global _client
    if _client is None:
        load_dotenv()
        _client = genai.Client(api_key=require_env("GEMINI_API_KEY"))
    return _client


def _l2_normalize(values):
    """Normalize truncated Gemini embeddings for cosine search."""
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return list(values)
    return [value / norm for value in values]


def embed_texts(texts, task_type=TASK_DOCUMENT, batch_size=16):
    """Return one 768-number vector for each text using Gemini."""
    texts = list(texts)
    if not texts:
        return []

    client = get_client()
    vectors = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(
            model=MODEL_ID,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS,
            ),
        )

        if not response.embeddings or len(response.embeddings) != len(batch):
            raise RuntimeError(
                "Gemini returned an unexpected number of embeddings "
                f"for task_type={task_type}."
            )

        for embedding in response.embeddings:
            values = list(embedding.values)
            if len(values) != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Expected a {EMBEDDING_DIMENSIONS}-dimension embedding "
                    f"from {MODEL_ID}, but received {len(values)} numbers."
                )
            vectors.append(_l2_normalize(values))

    return vectors
