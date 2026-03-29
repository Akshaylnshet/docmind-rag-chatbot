"""
Hybrid Retriever — Retrieval Module
Combines FAISS semantic search with BM25 keyword search using
Reciprocal Rank Fusion (RRF) for best-of-both-worlds retrieval.
"""

import time
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

# Stop words for query expansion / BM25 tokenization
STOP_WORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "not", "with", "by", "from", "as",
    "be", "was", "are", "were", "has", "have", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "can",
    "this", "that", "these", "those", "what", "which", "who", "how",
    "when", "where", "why", "i", "you", "he", "she", "we", "they",
}

SYNONYM_MAP = {
    "retrieve": ["fetch", "get", "find", "search"],
    "generate": ["produce", "create", "write"],
    "document": ["text", "file", "paper"],
    "embedding": ["vector", "representation"],
    "model": ["llm", "algorithm", "network"],
    "question": ["query", "ask"],
    "answer": ["response", "reply", "result"],
}


class HybridRetriever:
    """
    Combines semantic (FAISS) and keyword (BM25) search via Reciprocal Rank Fusion.

    Retrieval flow:
        1. semantic_search() → FAISS cosine similarity results
        2. bm25_search()     → BM25 keyword frequency results
        3. hybrid_search()   → RRF-fused, deduplicated ranked list
    """

    def __init__(
        self,
        index_builder,
        embedder,
        chunks: List[Dict],
        config: Optional[dict] = None,
    ):
        """
        Initialize the retriever with pre-built index components.

        Args:
            index_builder: FAISSIndexBuilder instance (already loaded)
            embedder:       EmbeddingEngine instance
            chunks:         List of chunk dicts from index_builder._chunks
            config:         Loaded config.yaml dict
        """
        self.index_builder = index_builder
        self.embedder = embedder
        self.chunks = chunks
        cfg = (config or {}).get("retrieval", {})
        self.semantic_top_k: int = cfg.get("semantic_top_k", 20)
        self.bm25_top_k: int = cfg.get("bm25_top_k", 20)
        self.fusion_top_k: int = cfg.get("fusion_top_k", 10)
        self.rrf_k: int = (config or {}).get("retrieval", {}).get("rrf_k", 60)
        self.query_expansion: bool = cfg.get("query_expansion", False)
        self.dedup_threshold: float = cfg.get("dedup_threshold", 0.90)

        # Build BM25 index over all chunks
        logger.info(f"Building BM25 index over {len(chunks)} chunks...")
        self._build_bm25(chunks)
        logger.info("HybridRetriever ready.")

    # ── BM25 ─────────────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> List[str]:
        """Simple lowercase whitespace tokenizer, removes stop words."""
        return [
            w.lower().strip(".,!?;:()")
            for w in text.split()
            if w.lower().strip(".,!?;:()") and w.lower() not in STOP_WORDS
        ]

    def _build_bm25(self, chunks: List[Dict]):
        """Build a BM25Okapi index from chunk texts."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("rank-bm25 not installed. Run: pip install rank-bm25")

        tokenized = [self._tokenize(c.get("text", "")) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.bm25_corpus = chunks  # keep reference for result lookup

    # ── Semantic Search ───────────────────────────────────────────────────────

    def semantic_search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Search the FAISS index with the query embedding.

        Args:
            query: Search query string
            top_k: Number of results (defaults to config semantic_top_k)

        Returns:
            List of [{text, metadata, semantic_score, chunk_id}]
        """
        k = top_k or self.semantic_top_k
        t0 = time.time()
        query_emb = self.embedder.embed_query(query)
        results = self.index_builder.search(query_emb, top_k=k)

        for r in results:
            r["semantic_score"] = r.pop("score", 0.0)
            r["chunk_id"] = r["metadata"].get("chunk_id", str(r.get("faiss_idx", "")))

        logger.debug(f"Semantic search: {len(results)} results in {(time.time()-t0)*1000:.0f}ms")
        return results

    # ── BM25 Search ───────────────────────────────────────────────────────────

    def bm25_search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Search using BM25 keyword frequency scoring.

        Args:
            query: Search query string
            top_k: Number of results (defaults to config bm25_top_k)

        Returns:
            List of [{text, metadata, bm25_score, chunk_id}]
        """
        k = top_k or self.bm25_top_k
        t0 = time.time()
        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        # Get top-k indices
        import numpy as np
        top_indices = scores.argsort()[::-1][:k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk = self.bm25_corpus[idx]
            results.append({
                "text": chunk.get("text", ""),
                "metadata": {k2: v for k2, v in chunk.items() if k2 != "text"},
                "bm25_score": score,
                "chunk_id": chunk.get("chunk_id", str(idx)),
            })

        logger.debug(f"BM25 search: {len(results)} results in {(time.time()-t0)*1000:.0f}ms")
        return results

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[Dict],
        bm25_results: List[Dict],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) for each list the doc appears in.
        k=60 is the standard constant that balances high and low ranks.

        Args:
            semantic_results: Ranked list from FAISS
            bm25_results: Ranked list from BM25
            top_k: Number of results to return

        Returns:
            Merged, deduplicated list sorted by RRF score
        """
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict] = {}

        for rank, result in enumerate(semantic_results, start=1):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_data[cid] = {**result, "in_semantic": True}

        for rank, result in enumerate(bm25_results, start=1):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            if cid not in chunk_data:
                chunk_data[cid] = {**result, "in_bm25": True}
            else:
                chunk_data[cid]["bm25_score"] = result.get("bm25_score", 0.0)
                chunk_data[cid]["in_bm25"] = True

        # Sort by RRF score
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        merged = []
        for cid, rrf_score in ranked[:top_k]:
            entry = chunk_data[cid].copy()
            entry["rrf_score"] = rrf_score
            entry["score"] = rrf_score  # unified score field
            merged.append(entry)

        return merged

    # ── Hybrid Search ─────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query: str,
        semantic_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        fusion_top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run semantic + BM25 search and fuse results with RRF.

        Args:
            query: Search query string
            semantic_top_k: Override for FAISS top-k
            bm25_top_k: Override for BM25 top-k
            fusion_top_k: Final number of results after fusion

        Returns:
            Fused, deduplicated list of top results
        """
        sem_k = semantic_top_k or self.semantic_top_k
        bm_k = bm25_top_k or self.bm25_top_k
        fus_k = fusion_top_k or self.fusion_top_k

        t0 = time.time()
        sem_results = self.semantic_search(query, top_k=sem_k)
        bm25_results = self.bm25_search(query, top_k=bm_k)

        fused = self._reciprocal_rank_fusion(sem_results, bm25_results, top_k=fus_k)

        elapsed_ms = (time.time() - t0) * 1000
        logger.debug(
            f"Hybrid search: sem={len(sem_results)}, bm25={len(bm25_results)}, "
            f"fused={len(fused)} in {elapsed_ms:.0f}ms"
        )
        return fused

    # ── Query Expansion ───────────────────────────────────────────────────────

    def query_expansion_search(self, query: str) -> List[Dict[str, Any]]:
        """
        Generate alternative query phrasings and merge results.
        Optional — adds latency, improves recall for ambiguous queries.

        Args:
            query: Original query

        Returns:
            Merged results from original + expanded queries
        """
        queries = [query]

        # Variant 1: remove stop words
        no_stop = " ".join(w for w in query.split() if w.lower() not in STOP_WORDS)
        if no_stop and no_stop != query:
            queries.append(no_stop)

        # Variant 2: add synonyms for key terms
        words = query.lower().split()
        synonym_variant = list(words)
        for i, word in enumerate(words):
            if word in SYNONYM_MAP:
                synonym_variant[i] = SYNONYM_MAP[word][0]
        syn_query = " ".join(synonym_variant)
        if syn_query != query:
            queries.append(syn_query)

        logger.debug(f"Query expansion variants: {queries}")

        # Search with all variants and merge by chunk_id (max score wins)
        all_results: Dict[str, Dict] = {}
        for q in queries:
            results = self.hybrid_search(q)
            for r in results:
                cid = r["chunk_id"]
                if cid not in all_results or r["score"] > all_results[cid]["score"]:
                    all_results[cid] = r

        return sorted(all_results.values(), key=lambda x: x["score"], reverse=True)[:self.fusion_top_k]

    # ── Main Entry Point ──────────────────────────────────────────────────────

    def search(self, query: str) -> List[Dict[str, Any]]:
        """
        Main retrieval entry point. Uses config settings.

        Args:
            query: User question or search query

        Returns:
            Ranked list of relevant chunks
        """
        if not query or not query.strip():
            logger.warning("Empty query received")
            return []

        t0 = time.time()

        if self.query_expansion:
            results = self.query_expansion_search(query)
        else:
            results = self.hybrid_search(query)

        elapsed_ms = (time.time() - t0) * 1000
        top_score = results[0]["score"] if results else 0.0
        logger.info(
            f"Retrieval: '{query[:60]}' → {len(results)} results, "
            f"top_score={top_score:.4f}, latency={elapsed_ms:.0f}ms"
        )
        return results


if __name__ == "__main__":
    """Standalone test — run: python -m src.retrieval.retriever"""
    logging.basicConfig(level=logging.DEBUG)
    print("HybridRetriever requires a built index. Run after ingestion.")
    print("See src/pipeline/rag_pipeline.py for full integration.")
