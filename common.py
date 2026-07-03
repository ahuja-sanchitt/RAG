"""Shared config and helpers for the basic RAG project."""

from __future__ import annotations

import pickle
import re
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

# Local cross-encoder used to rerank retrieved candidates (see ask.py).
# Ships with sentence-transformers, so no extra dependency.
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Claude model used to generate the final answer.
ANSWER_MODEL = "claude-opus-4-8"

# --- Chunking ------------------------------------------------------------
# Chunks are built by packing whole sentences up to WORDS_PER_CHUNK words,
# carrying SENTENCE_OVERLAP sentences into the next chunk for continuity.
WORDS_PER_CHUNK = 200
SENTENCE_OVERLAP = 1


@dataclass
class Chunk:
    """One retrievable piece of a document."""

    text: str
    source: str  # file name
    page: int    # 1-indexed page number


# The models are heavy to import, so load them lazily and cache them.
_embedder = None
_reranker = None


def get_embedder():
    """Return a cached SentenceTransformer instance."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def get_reranker():
    """Return a cached CrossEncoder for reranking (downloaded on first use)."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker


def embed(texts: list[str]) -> np.ndarray:
    """Embed a list of strings into L2-normalized vectors (rows)."""
    model = get_embedder()
    # normalize_embeddings=True lets us use a plain dot product for cosine sim.
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 32,
    )


# Split on sentence-ending punctuation followed by whitespace. Simple and
# dependency-free; good enough for chunking (not perfect on abbreviations).
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Break text into sentences, collapsing whitespace."""
    text = " ".join(text.split())  # normalize newlines/spaces from PDF extraction
    if not text:
        return []
    return [s for s in (p.strip() for p in _SENTENCE_RE.split(text)) if s]


def chunk_text(text: str) -> list[str]:
    """Group whole sentences into chunks of ~WORDS_PER_CHUNK words.

    Chunks respect sentence boundaries (so we never cut mid-thought) and carry
    SENTENCE_OVERLAP trailing sentences into the next chunk for continuity.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    i = 0
    n = len(sentences)
    while i < n:
        words = 0
        j = i
        while j < n and words < WORDS_PER_CHUNK:
            words += len(sentences[j].split())
            j += 1  # always take at least one sentence, even if it's huge
        chunks.append(" ".join(sentences[i:j]))
        if j >= n:
            break
        # Step forward, leaving SENTENCE_OVERLAP sentences of overlap.
        i = max(i + 1, j - SENTENCE_OVERLAP)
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
