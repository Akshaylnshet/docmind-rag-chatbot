"""
Context Builder — Retrieval Module
Formats retrieved chunks into a numbered source context string for the LLM.
Handles token budgeting, near-duplicate removal, and source mapping.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4  # Approximation: 1 token ≈ 4 characters


class ContextBuilder:
    """
    Formats ranked retrieval results into a context window for the LLM.

    Responsibilities:
      - Token budget management (truncate from bottom if over limit)
      - Near-duplicate chunk removal (word overlap > threshold)
      - Numbered [Source N] label formatting
      - Source map construction for citation verification
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize with optional config.

        Args:
            config: Loaded config.yaml dict.
        """
        ctx_cfg = (config or {}).get("context", {})
        self.max_tokens: int = ctx_cfg.get("max_tokens", 2048)
        self.chars_per_token: int = ctx_cfg.get("chars_per_token", CHARS_PER_TOKEN)
        self.source_format: str = ctx_cfg.get(
            "source_format", "[Source {n} | {source}, Page {page}]"
        )
        retrieval_cfg = (config or {}).get("retrieval", {})
        self.dedup_threshold: float = retrieval_cfg.get("dedup_threshold", 0.90)

    # ── Token Counting ────────────────────────────────────────────────────────

    def _count_tokens(self, text: str) -> int:
        """
        Estimate token count. Uses tiktoken if available, else char approximation.

        Args:
            text: Input string

        Returns:
            Estimated token count
        """
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except (ImportError, Exception):
            return len(text) // self.chars_per_token

    # ── Deduplication ─────────────────────────────────────────────────────────

    def _word_overlap(self, text_a: str, text_b: str) -> float:
        """
        Compute Jaccard similarity between two texts at the word level.

        Args:
            text_a, text_b: Texts to compare

        Returns:
            Overlap score 0.0 to 1.0
        """
        words_a = set(re.findall(r"\w+", text_a.lower()))
        words_b = set(re.findall(r"\w+", text_b.lower()))
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def _remove_near_duplicates(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove chunks that are nearly identical to a higher-ranked chunk.
        Uses word-level Jaccard similarity.

        Args:
            results: Ranked list of results

        Returns:
            Filtered list with near-duplicates removed
        """
        kept = []
        for result in results:
            is_dup = False
            for existing in kept:
                overlap = self._word_overlap(result.get("text", ""), existing.get("text", ""))
                if overlap >= self.dedup_threshold:
                    is_dup = True
                    logger.debug(
                        f"Near-duplicate removed (overlap={overlap:.2f}): "
                        f"{result.get('text', '')[:50]}..."
                    )
                    break
            if not is_dup:
                kept.append(result)
        return kept

    # ── Formatting ────────────────────────────────────────────────────────────

    def _format_source_label(self, n: int, metadata: Dict) -> str:
        """
        Format the [Source N | file.pdf, Page X] label string.

        Args:
            n: Source number (1-indexed)
            metadata: Chunk metadata dict

        Returns:
            Formatted label string
        """
        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "?")
        section = metadata.get("section", "")

        label = self.source_format.format(n=n, source=source, page=page)
        if section:
            label += f", Section: \"{section}\""
        return label

    # ── Main Build Method ─────────────────────────────────────────────────────

    def build_context(
        self,
        query: str,
        results: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[int, Dict]]:
        """
        Format retrieval results into a context string with numbered sources.

        Process:
          1. Remove near-duplicate chunks
          2. Assign [Source N] numbers
          3. Fit within token budget (truncate from bottom)
          4. Build source_map for citation verification

        Args:
            query: The user's question (used for logging only)
            results: Ranked retrieval results (reranked)
            max_tokens: Override max context tokens

        Returns:
            Tuple of:
              - context_str: Formatted context string for the LLM prompt
              - source_map: {1: {source, page, chunk_id, score, text}, ...}
        """
        budget = max_tokens or self.max_tokens
        budget_chars = budget * self.chars_per_token

        # Step 1: Remove near-duplicates
        deduped = self._remove_near_duplicates(results)
        if len(deduped) < len(results):
            logger.info(f"Deduplication: {len(results)} → {len(deduped)} chunks")

        # Step 2: Fit within token budget
        selected = []
        total_chars = 0

        for result in deduped:
            text = result.get("text", "")
            chunk_chars = len(text) + 100  # +100 for label overhead
            if total_chars + chunk_chars > budget_chars:
                logger.warning(
                    f"Context truncated: kept {len(selected)}/{len(deduped)} chunks "
                    f"to fit {budget} token limit"
                )
                break
            selected.append(result)
            total_chars += chunk_chars

        if not selected:
            logger.warning("No chunks fit in context budget — returning empty context")
            return "", {}

        # Step 3: Build context string and source map
        context_parts = []
        source_map: Dict[int, Dict] = {}

        for n, result in enumerate(selected, start=1):
            metadata = result.get("metadata", {})
            label = self._format_source_label(n, metadata)
            text = result.get("text", "").strip()

            context_parts.append(f"{label}\n{text}")

            source_map[n] = {
                "source": metadata.get("source", "Unknown"),
                "page": metadata.get("page", "?"),
                "section": metadata.get("section", ""),
                "chunk_id": result.get("chunk_id", metadata.get("chunk_id", "")),
                "score": result.get("score", result.get("rerank_score", 0.0)),
                "text": text,
            }

        context_str = "\n\n".join(context_parts)
        estimated_tokens = self._count_tokens(context_str)

        logger.info(
            f"Context built: {len(selected)} sources, ~{estimated_tokens} tokens"
        )
        return context_str, source_map

    # ── Summary ───────────────────────────────────────────────────────────────

    def get_source_summary(self, source_map: Dict[int, Dict]) -> str:
        """
        Generate a human-readable sources summary (for display below answers).

        Args:
            source_map: The source_map returned by build_context()

        Returns:
            Formatted string listing all sources
        """
        if not source_map:
            return "No sources."

        lines = ["---", "Sources:"]
        for n, info in sorted(source_map.items()):
            score = info.get("score", 0.0)
            source = info.get("source", "Unknown")
            page = info.get("page", "?")
            section = info.get("section", "")
            section_str = f", Section: \"{section}\"" if section else ""
            lines.append(f"[{n}] {source}, Page {page}{section_str} (relevance: {score:.2f})")

        return "\n".join(lines)


if __name__ == "__main__":
    """Standalone test — run: python -m src.retrieval.context_builder"""
    logging.basicConfig(level=logging.DEBUG)

    builder = ContextBuilder()

    # Mock retrieval results
    results = [
        {
            "text": "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with language model generation. The model first retrieves relevant documents, then generates an answer grounded in those documents.",
            "chunk_id": "doc1__chunk_0",
            "metadata": {"source": "rag_intro.pdf", "page": 1},
            "score": 0.92,
        },
        {
            "text": "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors. It supports billions of vectors and is highly optimized for CPU.",
            "chunk_id": "doc2__chunk_3",
            "metadata": {"source": "faiss_docs.pdf", "page": 5},
            "score": 0.78,
        },
        {
            "text": "Retrieval-Augmented Generation is a method that retrieves documents and uses them to ground language model outputs. The model retrieves, then generates.",
            "chunk_id": "doc1__chunk_1",
            "metadata": {"source": "rag_intro.pdf", "page": 2},
            "score": 0.75,
        },
    ]

    context, source_map = builder.build_context("What is RAG?", results)

    print("=== Context ===")
    print(context)
    print("\n=== Source Map ===")
    for n, info in source_map.items():
        print(f"  [{n}] {info['source']} p.{info['page']} score={info['score']:.2f}")

    print("\n=== Source Summary ===")
    print(builder.get_source_summary(source_map))
