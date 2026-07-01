"""Shared config and helpers for the basic RAG project."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "docs"        # drop your PDFs here
INDEX_PATH = PROJECT_ROOT / "index.pkl"  # built by ingest.py

# --- Models --------------------------------------------------------------
# Local embedding model (downloaded on first run, then cached).
# 384-dim, small and fast; good enough for a basic RAG.
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Claude model used to generate the final answer.
ANSWER_MODEL = "claude-opus-4-8"

# --- Chunking ------------------------------------------------------------
WORDS_PER_CHUNK = 200
CHUNK_OVERLAP = 40


@dataclass
class Chunk:
    """One retrievable piece of a document."""

    text: str
    source: str  # file name
    page: int    # 1-indexed page number


# The embedding model is heavy to import, so load it lazily and cache it.
_embedder = None


def get_embedder():
    """Return a cached SentenceTransformer instance."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def embed(texts: list[str]) -> np.ndarray:
    """Embed a list of strings into L2-normalized vectors (rows)."""
    model = get_embedder()
    # normalize_embeddings=True lets us use a plain dot product for cosine sim.
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 32,
    )


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []

    step = max(1, WORDS_PER_CHUNK - CHUNK_OVERLAP)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + WORDS_PER_CHUNK]
        if window:
            chunks.append(" ".join(window))
        if start + WORDS_PER_CHUNK >= len(words):
            break
    return chunks


def save_index(chunks: list[Chunk], embeddings: np.ndarray) -> None:
    with INDEX_PATH.open("wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)


def load_index() -> tuple[list[Chunk], np.ndarray]:
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"No index found at {INDEX_PATH}. Run `python ingest.py` first."
        )
    with INDEX_PATH.open("rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["embeddings"]
