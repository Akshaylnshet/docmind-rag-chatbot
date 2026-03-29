"""
Text Chunker — Ingestion Module
Splits documents into overlapping chunks suitable for embedding and retrieval.
Supports recursive character splitting and semantic (paragraph-based) splitting.
"""

import logging
import re
from typing import List, Optional
from dataclasses import dataclass, field

from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits Document objects into smaller, overlapping chunks.
    Each chunk retains its source metadata plus chunk-specific fields.
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize with optional config dict.

        Args:
            config: Loaded config.yaml dict. Falls back to sane defaults if None.
        """
        chunking_cfg = (config or {}).get("chunking", {})
        self.chunk_size: int = chunking_cfg.get("chunk_size", 500)
        self.chunk_overlap: int = chunking_cfg.get("chunk_overlap", 100)
        self.min_chunk_size: int = chunking_cfg.get("min_chunk_size", 50)
        self.separators: List[str] = chunking_cfg.get(
            "separators", ["\n\n", "\n", ". ", " ", ""]
        )
        logger.debug(
            f"TextChunker initialized: size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, min={self.min_chunk_size}"
        )

    # ── Core Splitting Logic ──────────────────────────────────────────────────

    def _split_text_recursive(
        self,
        text: str,
        separators: List[str],
        chunk_size: int,
        chunk_overlap: int,
    ) -> List[str]:
        """
        Recursively split text using a priority-ordered list of separators.
        Tries the next separator if chunks are still too large.

        Args:
            text: Text to split
            separators: Ordered list of separator strings to try
            chunk_size: Maximum characters per chunk
            chunk_overlap: Characters to overlap between chunks

        Returns:
            List of text chunks within the size limit
        """
        if not text.strip():
            return []

        # If text is already small enough, return as-is
        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        # Try each separator in priority order
        for i, sep in enumerate(separators):
            if sep == "":
                # Last resort: hard cut by character count
                chunks = []
                start = 0
                while start < len(text):
                    end = min(start + chunk_size, len(text))
                    chunks.append(text[start:end])
                    start += chunk_size - chunk_overlap
                return [c for c in chunks if len(c.strip()) >= self.min_chunk_size]

            if sep in text:
                parts = text.split(sep)
                # Re-merge small parts and recursively split large ones
                chunks = []
                current = ""

                for part in parts:
                    candidate = (current + sep + part).strip() if current else part.strip()
                    if len(candidate) <= chunk_size:
                        current = candidate
                    else:
                        if current and len(current.strip()) >= self.min_chunk_size:
                            chunks.append(current.strip())

                        if len(part) > chunk_size:
                            # Recurse with remaining separators
                            sub_chunks = self._split_text_recursive(
                                part, separators[i + 1:], chunk_size, chunk_overlap
                            )
                            chunks.extend(sub_chunks)
                            current = ""
                        else:
                            current = part.strip()

                if current and len(current.strip()) >= self.min_chunk_size:
                    chunks.append(current.strip())

                # Apply overlap between chunks
                return self._apply_overlap(chunks, chunk_overlap)

        return []

    def _apply_overlap(self, chunks: List[str], overlap: int) -> List[str]:
        """
        Add overlap text from the end of each chunk to the beginning of the next.

        Args:
            chunks: List of text chunks
            overlap: Number of characters to overlap

        Returns:
            List of chunks with overlap applied
        """
        if len(chunks) <= 1 or overlap <= 0:
            return chunks

        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-overlap:] if len(chunks[i - 1]) > overlap else chunks[i - 1]
            merged = (prev_tail + " " + chunks[i]).strip()
            result.append(merged)
        return result

    # ── Chunking Strategies ───────────────────────────────────────────────────

    def recursive_split(
        self,
        documents: List[Document],
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
    ) -> List[Document]:
        """
        Split documents using recursive character splitting.
        Splits on paragraph boundaries first, then sentence, then word.

        Args:
            documents: List of Document objects to split
            chunk_size: Override config chunk_size
            overlap: Override config chunk_overlap

        Returns:
            List of chunked Document objects with chunk metadata
        """
        size = chunk_size or self.chunk_size
        ovlp = overlap if overlap is not None else self.chunk_overlap

        all_chunks: List[Document] = []
        total_chars = 0

        for doc in documents:
            text_chunks = self._split_text_recursive(
                doc.content, self.separators, size, ovlp
            )

            for chunk_idx, chunk_text in enumerate(text_chunks):
                if len(chunk_text.strip()) < self.min_chunk_size:
                    continue

                # Calculate approximate character positions
                start_char = doc.content.find(chunk_text[:50]) if len(chunk_text) >= 50 else 0
                end_char = start_char + len(chunk_text)

                chunk_meta = {
                    **doc.metadata,
                    "chunk_id": f"{doc.metadata.get('source', 'unknown')}__chunk_{len(all_chunks)}",
                    "chunk_index": chunk_idx,
                    "start_char": max(0, start_char),
                    "end_char": end_char,
                    "chunk_length": len(chunk_text),
                }

                all_chunks.append(Document(content=chunk_text, metadata=chunk_meta))
                total_chars += len(chunk_text)

        avg_length = total_chars / len(all_chunks) if all_chunks else 0
        logger.info(
            f"Recursive split: {len(all_chunks)} chunks from {len(documents)} docs "
            f"(avg chunk size: {avg_length:.0f} chars)"
        )
        return all_chunks

    def semantic_split(
        self,
        documents: List[Document],
        max_size: Optional[int] = None,
        min_paragraph_size: int = 200,
    ) -> List[Document]:
        """
        Split documents on paragraph boundaries.
        Merges short consecutive paragraphs into one chunk.

        Args:
            documents: List of Document objects
            max_size: Maximum chunk size in characters
            min_paragraph_size: Merge paragraphs shorter than this

        Returns:
            List of chunked Document objects
        """
        size = max_size or self.chunk_size
        all_chunks: List[Document] = []

        for doc in documents:
            paragraphs = re.split(r"\n\n+", doc.content)
            paragraphs = [p.strip() for p in paragraphs if p.strip()]

            merged = []
            current = ""

            for para in paragraphs:
                candidate = (current + "\n\n" + para).strip() if current else para

                if len(candidate) <= size:
                    if len(current) < min_paragraph_size:
                        current = candidate  # Keep merging short paras
                    else:
                        current = candidate
                else:
                    if current:
                        merged.append(current)
                    current = para if len(para) <= size else para[:size]

            if current:
                merged.append(current)

            for chunk_idx, chunk_text in enumerate(merged):
                if len(chunk_text.strip()) < self.min_chunk_size:
                    continue

                chunk_meta = {
                    **doc.metadata,
                    "chunk_id": f"{doc.metadata.get('source', 'unknown')}__chunk_{len(all_chunks)}",
                    "chunk_index": chunk_idx,
                    "chunk_length": len(chunk_text),
                }
                all_chunks.append(Document(content=chunk_text, metadata=chunk_meta))

        logger.info(f"Semantic split: {len(all_chunks)} chunks from {len(documents)} docs")
        return all_chunks

    # ── Main Entry Point ──────────────────────────────────────────────────────

    def chunk_documents(
        self,
        documents: List[Document],
        strategy: str = "recursive",
    ) -> List[Document]:
        """
        Split a list of documents into chunks using the specified strategy.

        Args:
            documents: List of Document objects to split
            strategy: "recursive" (default) or "semantic"

        Returns:
            List of chunked Document objects
        """
        if not documents:
            logger.warning("chunk_documents called with empty document list")
            return []

        logger.info(f"Chunking {len(documents)} document(s) with strategy='{strategy}'")

        if strategy == "semantic":
            return self.semantic_split(documents)
        elif strategy == "recursive":
            return self.recursive_split(documents)
        else:
            logger.warning(f"Unknown strategy '{strategy}', falling back to recursive")
            return self.recursive_split(documents)


if __name__ == "__main__":
    """Standalone test — run: python -m src.ingestion.chunker"""
    logging.basicConfig(level=logging.DEBUG)

    from src.ingestion.document_loader import Document

    sample_text = """
    This is the first paragraph of the document. It contains some information about the topic.
    The first paragraph continues with more details and context for the reader.

    This is the second paragraph. It introduces a new concept or idea related to the topic.
    The second paragraph also has multiple sentences to make it realistic.

    This is the third paragraph. It wraps up the section and provides a conclusion.
    The final paragraph summarizes what was discussed and points forward.

    And here is a fourth paragraph with a short follow-up.
    """

    doc = Document(content=sample_text, metadata={"source": "test.txt", "page": 1, "format": "txt"})
    chunker = TextChunker()

    print("=== Recursive Split ===")
    chunks = chunker.chunk_documents([doc], strategy="recursive")
    for i, c in enumerate(chunks):
        print(f"Chunk {i+1} ({len(c.content)} chars): {c.content[:100]}...")

    print("\n=== Semantic Split ===")
    chunks2 = chunker.chunk_documents([doc], strategy="semantic")
    for i, c in enumerate(chunks2):
        print(f"Chunk {i+1} ({len(c.content)} chars): {c.content[:100]}...")
