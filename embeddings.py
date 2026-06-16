"""
embeddings.py - Sentence Embedding Generator

Wraps sentence-transformers to produce dense vector embeddings for:
  - Chunks of resume text
  - Job description text

Using 'all-MiniLM-L6-v2': a compact (80MB), fast model that achieves
strong semantic similarity scores for short-to-medium length texts.

The model is loaded once at module import time and reused across all
requests (thread-safe for inference).
"""

import logging
import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"

# Batching: number of sentences encoded per forward pass.
# Tune based on available RAM/VRAM.
ENCODE_BATCH_SIZE = 32


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """
    Loads the sentence-transformer model exactly once (singleton via lru_cache).
    
    The model is cached in memory for the lifetime of the process, ensuring
    subsequent requests do not pay the cold-start loading cost (~1-2 seconds).

    Returns:
        Loaded SentenceTransformer instance.
    """
    logger.info("Loading sentence-transformer model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    logger.info("Model loaded successfully.")
    return model


class EmbeddingGenerator:
    """
    Generates L2-normalised sentence embeddings using the MiniLM model.

    Normalised embeddings allow cosine similarity to be computed as a
    simple dot product, which is faster and numerically equivalent.
    """

    def __init__(self) -> None:
        self._model = _load_model()

    def embed_text(self, text: str) -> np.ndarray:
        """
        Encode a single piece of text into a 1-D embedding vector.

        The text is split into sentences/segments internally by the model's
        tokeniser; the pooled [CLS] representation is returned.

        Args:
            text: Any string up to the model's token limit (256 tokens for
                  MiniLM; longer texts are automatically truncated).

        Returns:
            numpy array of shape (384,), dtype float32, L2-normalised.
        """
        if not text or not text.strip():
            # Return a zero vector so downstream cosine similarity yields 0.0
            return np.zeros(self._model.get_sentence_embedding_dimension(), dtype=np.float32)

        embedding: np.ndarray = self._model.encode(
            text,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,  # L2-normalise so dot == cosine
            show_progress_bar=False,
        )
        return embedding

    def embed_skills(self, skills: list[str]) -> dict[str, np.ndarray]:
        """
        Encode a list of skill strings into individual embeddings.

        Batching all skills in one forward pass is significantly faster
        than calling encode() in a loop.

        Args:
            skills: List of skill name strings (e.g. ["Python", "Docker"]).

        Returns:
            Dict mapping each skill name → its L2-normalised embedding vector.
        """
        if not skills:
            return {}

        embeddings: np.ndarray = self._model.encode(
            skills,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Pair each skill with its corresponding embedding row
        return {skill: embeddings[idx] for idx, skill in enumerate(skills)}

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the model's output vectors (384 for MiniLM)."""
        return self._model.get_sentence_embedding_dimension()
