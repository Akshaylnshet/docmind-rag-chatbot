"""
Citation Tracker — Generation Module
Parses [Source N] citations from LLM responses, verifies them against
the retrieved context, and formats footnotes for display.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# Matches [Source N], [source N], [Source N], [N]
CITATION_PATTERN = re.compile(
    r"\[(?:source\s*)?(\d+)\]",
    re.IGNORECASE,
)


class CitationTracker:
    """
    Parses, verifies, and formats [Source N] citations in LLM responses.

    Pipeline:
      1. parse_citations()  — find all [Source N] references in the answer
      2. verify_citations() — check if cited claims appear in source chunks
      3. format_footnotes() — produce footnote list for display
      4. add_missing_citations() — best-effort fallback for uncited sentences
    """

    def __init__(self, embedder=None):
        """
        Initialize the citation tracker.

        Args:
            embedder: Optional EmbeddingEngine for similarity-based verification.
                      If None, uses keyword overlap for verification.
        """
        self.embedder = embedder

    # ── Parse ─────────────────────────────────────────────────────────────────

    def parse_citations(self, response: str) -> List[int]:
        """
        Extract all [Source N] citation numbers from the LLM response.

        Handles variations: [Source 1], [source 1], [SOURCE 1], [1]

        Args:
            response: The LLM-generated answer text

        Returns:
            Sorted list of unique cited source numbers
        """
        matches = CITATION_PATTERN.findall(response)
        cited = sorted(set(int(m) for m in matches))
        logger.debug(f"Parsed citations: {cited}")
        return cited

    # ── Verify ────────────────────────────────────────────────────────────────

    def _keyword_overlap(self, claim: str, source_text: str) -> float:
        """
        Compute keyword overlap between a claim and a source passage.

        Args:
            claim:       A sentence from the LLM answer
            source_text: The source chunk text

        Returns:
            Fraction of claim keywords found in source_text (0.0–1.0)
        """
        stop_words = {"a", "an", "the", "is", "in", "of", "and", "or", "to", "it", "be"}
        claim_words = set(
            w.lower().strip(".,!?;:()")
            for w in claim.split()
            if w.lower() not in stop_words and len(w) > 2
        )
        if not claim_words:
            return 0.0
        source_lower = source_text.lower()
        found = sum(1 for w in claim_words if w in source_lower)
        return found / len(claim_words)

    def _get_sentence_near_citation(self, response: str, source_num: int) -> str:
        """
        Extract the sentence containing a specific [Source N] citation.

        Args:
            response:   Full LLM response text
            source_num: The source number to look for

        Returns:
            The sentence containing the citation (or empty string)
        """
        # Split into sentences
        sentences = re.split(r"(?<=[.!?])\s+", response)
        pattern = re.compile(rf"\[(?:source\s*)?{source_num}\]", re.IGNORECASE)
        for sentence in sentences:
            if pattern.search(sentence):
                return sentence.strip()
        return ""

    def verify_citations(
        self,
        response: str,
        source_map: Dict[int, Dict],
    ) -> Dict[str, Any]:
        """
        Verify each [Source N] citation in the response against its source chunk.

        Verification logic:
          - Does source N exist in source_map?
          - Do key words from the claim appear in the source chunk text?

        Args:
            response:   LLM-generated answer
            source_map: {N: {source, page, text, score, ...}} from ContextBuilder

        Returns:
            Dict with verification summary and per-citation details
        """
        cited = self.parse_citations(response)
        if not cited:
            return {
                "total_citations": 0,
                "verified": 0,
                "unverified": 0,
                "accuracy": 1.0,
                "details": [],
            }

        details = []
        verified_count = 0

        for n in cited:
            claim_sentence = self._get_sentence_near_citation(response, n)

            if n not in source_map:
                details.append({
                    "source_num": n,
                    "status": "source_not_found",
                    "claim_snippet": claim_sentence[:100],
                    "source_snippet": "",
                    "overlap_score": 0.0,
                })
                continue

            source_text = source_map[n].get("text", "")
            overlap = self._keyword_overlap(claim_sentence, source_text)

            status = "verified" if overlap >= 0.3 else "unverified"
            if status == "verified":
                verified_count += 1

            details.append({
                "source_num": n,
                "status": status,
                "claim_snippet": claim_sentence[:100],
                "source_snippet": source_text[:100],
                "overlap_score": round(overlap, 3),
            })

        total = len(cited)
        accuracy = verified_count / total if total > 0 else 1.0

        logger.info(
            f"Citation verification: {verified_count}/{total} verified "
            f"(accuracy={accuracy:.1%})"
        )

        return {
            "total_citations": total,
            "verified": verified_count,
            "unverified": total - verified_count,
            "accuracy": round(accuracy, 3),
            "details": details,
        }

    # ── Format Footnotes ──────────────────────────────────────────────────────

    def format_footnotes(
        self,
        source_map: Dict[int, Dict],
        cited_sources: Optional[List[int]] = None,
    ) -> str:
        """
        Generate formatted footnotes for cited sources only.

        Args:
            source_map:    Full source map from ContextBuilder
            cited_sources: List of cited source numbers (None = show all)

        Returns:
            Formatted footnote string
        """
        if not source_map:
            return ""

        sources_to_show = cited_sources if cited_sources is not None else list(source_map.keys())
        sources_to_show = sorted(set(sources_to_show) & set(source_map.keys()))

        if not sources_to_show:
            return ""

        lines = ["---", "Sources:"]
        for n in sources_to_show:
            info = source_map[n]
            source = info.get("source", "Unknown")
            page = info.get("page", "?")
            section = info.get("section", "")
            section_str = f", Section: \"{section}\"" if section else ""
            lines.append(f"[{n}] {source}, Page {page}{section_str}")

        return "\n".join(lines)

    # ── Add Missing Citations ─────────────────────────────────────────────────

    def add_missing_citations(
        self,
        response: str,
        source_map: Dict[int, Dict],
        min_overlap: float = 0.5,
    ) -> str:
        """
        Best-effort: find sentences without citations and add the best matching source.
        Only adds a citation if keyword overlap with a source exceeds min_overlap.

        Args:
            response:    LLM-generated answer
            source_map:  Source map from ContextBuilder
            min_overlap: Minimum overlap to add a citation

        Returns:
            Updated response with additional citations where appropriate
        """
        if not source_map:
            return response

        sentences = re.split(r"(?<=[.!?])\s+", response)
        updated_sentences = []

        for sentence in sentences:
            # Skip if already has a citation or is very short
            if CITATION_PATTERN.search(sentence) or len(sentence.split()) < 5:
                updated_sentences.append(sentence)
                continue

            # Find best matching source
            best_n = None
            best_overlap = 0.0
            for n, info in source_map.items():
                overlap = self._keyword_overlap(sentence, info.get("text", ""))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_n = n

            if best_n is not None and best_overlap >= min_overlap:
                # Append citation before final punctuation if possible
                if sentence and sentence[-1] in ".!?":
                    sentence = sentence[:-1] + f" [Source {best_n}]" + sentence[-1]
                else:
                    sentence = sentence + f" [Source {best_n}]"
                logger.debug(f"Added missing citation [Source {best_n}] (overlap={best_overlap:.2f})")

            updated_sentences.append(sentence)

        return " ".join(updated_sentences)


if __name__ == "__main__":
    """Standalone test — run: python -m src.generation.citation_tracker"""
    logging.basicConfig(level=logging.DEBUG)

    tracker = CitationTracker()

    answer = """
    Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval
    with language model generation [Source 1]. The FAISS library enables efficient similarity
    search over dense vectors [Source 2]. Some claims about RAG are made here without citation.
    """

    source_map = {
        1: {
            "source": "rag_paper.pdf",
            "page": 3,
            "text": "RAG combines retrieval with language model generation for grounded answers.",
            "score": 0.92,
        },
        2: {
            "source": "faiss_docs.pdf",
            "page": 7,
            "text": "FAISS enables efficient similarity search over billions of dense vectors.",
            "score": 0.85,
        },
    }

    print("=== Parse Citations ===")
    cited = tracker.parse_citations(answer)
    print(f"Found citations: {cited}")

    print("\n=== Verify Citations ===")
    result = tracker.verify_citations(answer, source_map)
    print(f"Verified: {result['verified']}/{result['total_citations']} ({result['accuracy']:.0%})")
    for detail in result["details"]:
        print(f"  [Source {detail['source_num']}] {detail['status']} (overlap={detail['overlap_score']:.2f})")

    print("\n=== Format Footnotes ===")
    print(tracker.format_footnotes(source_map, cited))

    print("\n=== Add Missing Citations ===")
    updated = tracker.add_missing_citations(answer, source_map, min_overlap=0.3)
    print(updated)
