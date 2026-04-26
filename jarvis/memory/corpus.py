"""
Layer 3 — Knowledge corpus.
PDFs, textbooks, scraped articles, code snippets — chunked, embedded, searchable.
Separate index from session memory so recency weighting doesn't pollute reference material.
"""

from . import _connect, save_corpus_chunk, search_corpus

CHUNK_SIZE = 1000  # characters per chunk
OVERLAP    = 100   # overlap between consecutive chunks


async def ingest(content: str, source: str, llm_client) -> int:
    """
    Chunk text, embed each chunk, insert into corpus.
    llm_client: LLMClient instance (must be running).
    Returns count of chunks inserted.
    """
    chunks = _chunk(content)
    embeddings = await llm_client.embed(chunks)
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        save_corpus_chunk(chunk, emb, source, i)
    return len(chunks)


def _chunk(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start = end - OVERLAP
    return [c for c in chunks if c.strip()]


__all__ = ["ingest", "search_corpus"]
