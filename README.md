# Basic RAG

A minimal Retrieval-Augmented Generation setup: ask questions about your PDFs
and get answers from **Claude** grounded in the actual document text, with page
citations.

## How it works

```
docs/*.pdf ──ingest.py──▶ index.pkl ──ask.py──▶ answer
             (chunk +                 (retrieve top chunks +
              embed locally)           ask Claude)
```

1. **Ingest** – `ingest.py` extracts text from each PDF page, splits it into
   **sentence-aware** chunks (whole sentences packed to ~200 words, with a
   one-sentence overlap), and embeds each chunk **locally** with
   `sentence-transformers` (no embedding API key needed). The result is saved to
   `index.pkl`.
2. **Ask** – `ask.py` uses **two-stage retrieval**: it embeds your question and
   pulls the top ~20 chunks by cosine similarity (fast), then **reranks** them
   with a local cross-encoder and keeps the best 4 (accurate). Those go to
   `claude-opus-4-8`, which answers using only that context.

### Why two-stage retrieval?

Embedding search is fast but approximate — it compares the question and each
chunk as separate vectors. The **cross-encoder** reads the question and a chunk
*together* and scores their relevance directly, which is much more accurate but
too slow to run over every chunk. So we use embeddings to shortlist candidates,
then the cross-encoder to pick the winners. This is the single biggest lever on
retrieval quality here.

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Anthropic API key
copy .env.example .env        # Windows  (cp on macOS/Linux)
# then edit .env and paste your key
```

Only the **answer** step needs an API key — embeddings run on your machine.

## Use it

```bash
# 1. Put one or more PDFs in the docs/ folder, then build the index:
python ingest.py

# 2. Ask questions:
python ask.py "What is the refund policy?"

# ...or run an interactive loop:
python ask.py
```

Re-run `python ingest.py` whenever you add or change PDFs.

## Files

| File             | Purpose                                            |
| ---------------- | -------------------------------------------------- |
| `common.py`      | Config, chunking, embedding, index load/save       |
| `ingest.py`      | Build `index.pkl` from `docs/*.pdf`                |
| `ask.py`         | Retrieve + answer with Claude                      |
| `requirements.txt` | Dependencies                                     |

## Tuning knobs

- **Chunk size / overlap** – `WORDS_PER_CHUNK`, `SENTENCE_OVERLAP` in `common.py`.
- **Retrieval width / final count** – `RETRIEVE_K` (shortlist) and `TOP_K` (kept
  after reranking) in `ask.py`.
- **Embedding model** – `EMBED_MODEL_NAME` in `common.py` (first run downloads it).
- **Reranker model** – `RERANK_MODEL_NAME` in `common.py` (downloaded on first
  question).
- **Answer model** – `ANSWER_MODEL` in `common.py`.

## Notes & next steps

This is deliberately minimal — the "vector store" is a NumPy array searched by
brute force, which is perfectly fine up to tens of thousands of chunks. To push
retrieval quality further you might: swap in a stronger embedding model
(e.g. `BAAI/bge-small-en-v1.5`), add **hybrid** keyword + semantic search (BM25)
so exact terms and names aren't missed, or move to a real vector DB
(Chroma, FAISS, pgvector) once the corpus grows.
