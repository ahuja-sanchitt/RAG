"""Build the search index from PDFs in docs/.

Reads every .pdf in docs/, extracts text page by page, splits it into
overlapping chunks, embeds each chunk locally, and saves index.pkl.

Usage:
    python ingest.py
"""

from __future__ import annotations

from pypdf import PdfReader

from common import DOCS_DIR, Chunk, chunk_text, embed, save_index


def load_chunks() -> list[Chunk]:
    pdf_paths = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(
            f"No PDFs found in {DOCS_DIR}. Add some .pdf files and re-run."
        )

    chunks: list[Chunk] = []
    for path in pdf_paths:
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for piece in chunk_text(text):
                chunks.append(Chunk(text=piece, source=path.name, page=page_num))
        print(f"  {path.name}: {len(reader.pages)} pages")

    return chunks


def main() -> None:
    print("Reading PDFs...")
    chunks = load_chunks()
    if not chunks:
        raise SystemExit("PDFs contained no extractable text.")

    print(f"Embedding {len(chunks)} chunks with the local model...")
    embeddings = embed([c.text for c in chunks])

    save_index(chunks, embeddings)
    print(f"Done. Indexed {len(chunks)} chunks -> index.pkl")


if __name__ == "__main__":
    main()
