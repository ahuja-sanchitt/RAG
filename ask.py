"""Answer questions about your PDFs using retrieval + Claude.

Embeds the question, retrieves the most similar chunks from index.pkl, and
asks Claude to answer using only those chunks (with page citations).

Usage:
    python ask.py "What is the refund policy?"
    python ask.py            # interactive loop
"""

from __future__ import annotations

import sys

import numpy as np
from anthropic import Anthropic
from dotenv import load_dotenv

from common import ANSWER_MODEL, Chunk, embed, get_reranker, load_index

load_dotenv()  # load ANTHROPIC_API_KEY from a local .env if present

RETRIEVE_K = 20  # candidates pulled by embedding search (fast, approximate)
TOP_K = 4        # kept after cross-encoder reranking (slow, accurate)

SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context excerpts. "
    "Each excerpt is labeled with its source file and page. "
    "Cite the source and page for any claim, like (report.pdf p.3). "
    "If the answer is not in the context, say you don't know — do not guess."
)


def retrieve(question: str, chunks: list[Chunk], embeddings: np.ndarray) -> list[Chunk]:
    """Fast first pass: return the RETRIEVE_K chunks most similar to the question."""
    q = embed([question])[0]              # normalized query vector
    scores = embeddings @ q               # cosine similarity (rows are normalized)
    top_idx = np.argsort(scores)[::-1][:RETRIEVE_K]
    return [chunks[i] for i in top_idx]


def rerank(question: str, candidates: list[Chunk]) -> list[tuple[Chunk, float]]:
    """Second pass: rescore candidates with a cross-encoder, keep the best TOP_K.

    The cross-encoder reads the question and each chunk *together*, so it judges
    relevance far more accurately than the bi-encoder embedding similarity used
    for the first pass — at the cost of speed, which is why we only run it on the
    RETRIEVE_K shortlist.
    """
    if not candidates:
        return []
    model = get_reranker()
    scores = model.predict([(question, c.text) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda cs: cs[1], reverse=True)
    return [(c, float(s)) for c, s in ranked[:TOP_K]]


def build_context(hits: list[tuple[Chunk, float]]) -> str:
    blocks = [f"[{c.source} p.{c.page}]\n{c.text}" for c, _ in hits]
    return "\n\n---\n\n".join(blocks)


def print_sources(hits: list[tuple[Chunk, float]]) -> None:
    """Show the reranked chunks, so you can see what the answer is based on."""
    print("Retrieved snippets (reranked):")
    for c, score in hits:
        preview = " ".join(c.text.split())[:120]
        print(f"  [{score:+.2f}] {c.source} p.{c.page}: {preview}...")
    print()


def answer(question: str, client: Anthropic, chunks: list[Chunk], embeddings: np.ndarray) -> str:
    candidates = retrieve(question, chunks, embeddings)
    hits = rerank(question, candidates)
    print_sources(hits)
    context = build_context(hits)

    user_message = (
        f"Context excerpts:\n\n{context}\n\n"
        f"Question: {question}"
    )

    response = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def main() -> None:
    chunks, embeddings = load_index()
    client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(answer(question, client, chunks, embeddings))
        return

    print("Ask a question about your PDFs (Ctrl+C or empty line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        print()
        print(answer(question, client, chunks, embeddings))


if __name__ == "__main__":
    main()
