"""
Cross-Encoder Reranker — Retrieval Module
Uses a cross-encoder model to rerank retrieved passages by relevance.
Much more accurate than bi-encoder similarity alone, at modest CPU cost.
"""

import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class Reranker:
    """
    Reranks retrieved passages using a cross-encoder model.

    Cross-encoders jointly encode (query, passage) pairs and output a
    relevance score — far more accurate than separate embedding similarity.
    Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~80MB, fast on CPU)
    Latency: ~0.5s for 10 passages on M3 Air — well worth the quality gain.
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Load the cross-encoder reranker model.

        Args:
            config: Loaded config.yaml dict. Uses defaults if None.
        """
        reranker_cfg = (config or {}).get("reranker", {})
        self.enabled: bool = reranker_cfg.get("enabled", True)
        self.model_name: str = reranker_cfg.get(
            "model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.device: str = reranker_cfg.get("device", "cpu")

        self._model = None
        if self.enabled:
            self._load_model()

    def _load_model(self):
        """Load the CrossEncoder model from sentence-transformers."""
        try:
            from sentence_transformers.cross_encoder import CrossEncoder
            logger.info(f"Loading reranker: {self.model_name}")
            t0 = time.time()
            self._model = CrossEncoder(self.model_name, device=self.device)
            logger.info(f"Reranker loaded in {time.time() - t0:.1f}s")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. Run: pip install sentence-transformers"
            )
        except Exception as e:
            logger.warning(f"Failed to load reranker model: {e}. Disabling reranker.")
            self.enabled = False

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank a list of retrieved results using the cross-encoder.

        Args:
            query: The original search query
            results: List of result dicts with "text" key
            top_k: Number of top results to return after reranking

        Returns:
            Reranked list of result dicts, with "rerank_score" added to each
        """
        if not results:
            return []

        k = top_k or len(results)

        # If disabled, just truncate and return
        if not self.enabled or self._model is None:
            logger.debug("Reranker disabled — returning input results truncated to top_k")
            return results[:k]

        t0 = time.time()

        # Build (query, passage) pairs for scoring
        pairs = [(query, r.get("text", "")) for r in results]

        try:
            scores = self._model.predict(pairs, show_progress_bar=False)
        except Exception as e:
            logger.warning(f"Reranker prediction failed: {e}. Returning original order.")
            return results[:k]

        # Attach rerank scores and sort
        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)

        reranked = sorted(results, key=lambda x: x.get("rerank_score", 0.0), reverse=True)

        elapsed_ms = (time.time() - t0) * 1000
        score_range = (
            f"{reranked[-1]['rerank_score']:.2f}–{reranked[0]['rerank_score']:.2f}"
            if reranked else "N/A"
        )
        logger.info(
            f"Reranking: {len(results)} → {k} results in {elapsed_ms:.0f}ms "
            f"(score range: {score_range})"
        )

        return reranked[:k]


if __name__ == "__main__":
    """Standalone test — run: python -m src.retrieval.reranker"""
    logging.basicConfig(level=logging.INFO)

    reranker = Reranker()

    query = "How does retrieval-augmented generation work?"
    candidates = [
        {"text": "RAG combines a retriever with a language model to answer questions.", "chunk_id": "1"},
        {"text": "Python is a popular programming language used in data science.", "chunk_id": "2"},
        {"text": "The retriever fetches relevant documents from a vector store.", "chunk_id": "3"},
        {"text": "FAISS enables efficient similarity search over dense vectors.", "chunk_id": "4"},
        {"text": "The weather in San Francisco is often foggy in the summer.", "chunk_id": "5"},
    ]

    print(f"Query: {query}\n")
    print("Before reranking:")
    for i, c in enumerate(candidates):
        print(f"  {i+1}. {c['text'][:60]}")

    reranked = reranker.rerank(query, candidates, top_k=3)

    print("\nAfter reranking (top 3):")
    for i, r in enumerate(reranked):
        print(f"  {i+1}. [score={r['rerank_score']:.3f}] {r['text'][:60]}")
