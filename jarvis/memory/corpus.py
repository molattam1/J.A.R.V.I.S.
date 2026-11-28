"""Chunking and ingestion for the document corpus."""

import asyncio

from ..brain.llm import EmbeddingProvider
from . import MemoryStore

CHUNK_SIZE = 1000
OVERLAP = 100


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    chunks = []
    if not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than the chunk size")
    for start in range(0, len(text), size - overlap):
        chunk = text[start : start + size]
        if chunk.strip():
            chunks.append(chunk)
        if start + size >= len(text):
            break
    return chunks


async def ingest(
    content: str,
    source: str,
    embedder: EmbeddingProvider,
    memory: MemoryStore,
    *,
    chunk_chars: int = CHUNK_SIZE,
    chunk_overlap: int = OVERLAP,
) -> int:
    chunks = _chunk(content, chunk_chars, chunk_overlap)
    if not chunks:
        return 0
    embeddings = await embedder.embed(chunks)
    return await asyncio.to_thread(
        memory.replace_document, source, embeddings.index, chunks, embeddings.vectors
    )
