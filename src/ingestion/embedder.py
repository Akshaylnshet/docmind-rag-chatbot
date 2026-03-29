"""
Embedding Engine — Ingestion Module
Generates dense vector embeddings using sentence-transformers.
Optimized for CPU/M3 Air with batch processing and disk caching.
"""

import os
import time
import logging
import hashlib
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """
    Generates sentence embeddings using the all-MiniLM-L6-v2 model.
    - Device: CPU (stable on M3; MPS can be unstable with sentence-transformers)
    - Output: L2-normalized float32 embeddings of shape (N, 384)
    - Caching: saves embeddings to disk to avoid recomputation on re-index
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Load the embedding model.

        Args:
            config: Loaded config.yaml dict. Falls back to defaults if None.
        """
        emb_cfg = (config or {}).get("embedding", {})
        self.model_name: str = emb_cfg.get("model", "all-MiniLM-L6-v2")
        self.dimension: int = emb_cfg.get("dimension", 384)
        self.batch_size: int = emb_cfg.get("batch_size", 64)
        self.device: str = emb_cfg.get("device", "cpu")
        self.normalize: bool = emb_cfg.get("normalize", True)
        self.cache_dir: Optional[str] = emb_cfg.get("cache_dir", "data/embedding_cache")

        # Create cache dir
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading embedding model: {self.model_name} (device={self.device})")
        t0 = time.time()
        self._load_model()
        logger.info(f"Model loaded in {time.time() - t0:.1f}s")

    def _load_model(self):
        """Load the SentenceTransformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, device=self.device)
        except ImportError:
            raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")

    # ── Cache Utilities ───────────────────────────────────────────────────────

    def _cache_key(self, texts: List[str]) -> str:
        """Generate a cache key based on content hash of texts."""
        combined = "\n||||\n".join(texts)
        return hashlib.md5(combined.encode("utf-8")).hexdigest()

    def _load_from_cache(self, key: str) -> Optional[np.ndarray]:
        """Load embeddings from disk cache if available."""
        if not self.cache_dir:
            return None
        cache_file = Path(self.cache_dir) / f"{key}.npy"
        if cache_file.exists():
            logger.debug(f"Cache hit: {cache_file.name}")
            return np.load(str(cache_file))
        return None

    def _save_to_cache(self, key: str, embeddings: np.ndarray):
        """Save embeddings to disk cache."""
        if not self.cache_dir:
            return
        cache_file = Path(self.cache_dir) / f"{key}.npy"
        np.save(str(cache_file), embeddings)
        logger.debug(f"Cached embeddings: {cache_file.name}")

    # ── Main Embedding Methods ────────────────────────────────────────────────

    def embed_texts(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        use_cache: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Generate L2-normalized embeddings for a list of texts.
        Processes in batches with a tqdm progress bar.

        Args:
            texts: List of strings to embed
            batch_size: Override default batch size
            use_cache: Whether to use disk cache
            show_progress: Show tqdm progress bar

        Returns:
            Float32 numpy array of shape (len(texts), 384)
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        bs = batch_size or self.batch_size

        # Check cache
        if use_cache:
            cache_key = self._cache_key(texts)
            cached = self._load_from_cache(cache_key)
            if cached is not None and cached.shape[0] == len(texts):
                logger.info(f"Using cached embeddings for {len(texts)} texts")
                return cached

        logger.info(f"Embedding {len(texts)} texts (batch_size={bs})...")
        t0 = time.time()

        try:
            from tqdm import tqdm

            all_embeddings = []
            batches = [texts[i:i + bs] for i in range(0, len(texts), bs)]

            with tqdm(total=len(texts), desc="Embedding", unit="chunks", disable=not show_progress) as pbar:
                for batch in batches:
                    embeddings = self.model.encode(
                        batch,
                        batch_size=bs,
                        normalize_embeddings=self.normalize,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    all_embeddings.append(embeddings)
                    pbar.update(len(batch))

            result = np.vstack(all_embeddings).astype(np.float32)

        except ImportError:
            # tqdm not available, embed without progress bar
            result = self.model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            ).astype(np.float32)

        elapsed = time.time() - t0
        rate = len(texts) / elapsed if elapsed > 0 else 0
        logger.info(f"Embedded {len(texts)} chunks in {elapsed:.1f}s ({rate:.0f} chunks/sec)")

        # Cache result
        if use_cache:
            self._save_to_cache(cache_key, result)

        return result

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate a normalized embedding for a single query string.

        Args:
            query: The search query

        Returns:
            Float32 numpy array of shape (384,)
        """
        if not query.strip():
            logger.warning("embed_query called with empty string")
            return np.zeros(self.dimension, dtype=np.float32)

        embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding[0].astype(np.float32)

    def get_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.dimension


if __name__ == "__main__":
    """Standalone test — run: python -m src.ingestion.embedder"""
    logging.basicConfig(level=logging.INFO)

    engine = EmbeddingEngine()

    sample_texts = [
        "What is retrieval-augmented generation?",
        "FAISS is a library for efficient similarity search.",
        "Sentence transformers generate dense embeddings for text.",
    ]

    print("\n=== Testing embed_texts ===")
    embeddings = engine.embed_texts(sample_texts, use_cache=False, show_progress=True)
    print(f"Shape: {embeddings.shape}")  # (3, 384)
    print(f"Norms: {np.linalg.norm(embeddings, axis=1)}")  # Should all be ≈ 1.0

    print("\n=== Testing embed_query ===")
    q_emb = engine.embed_query("How does RAG work?")
    print(f"Query embedding shape: {q_emb.shape}")  # (384,)
    print(f"Query norm: {np.linalg.norm(q_emb):.4f}")  # ≈ 1.0

    print("\n=== Testing similarity ===")
    q2 = engine.embed_query("What is FAISS?")
    for i, text in enumerate(sample_texts):
        sim = float(np.dot(q2, embeddings[i]))
        print(f"  Similarity to '{text[:50]}': {sim:.4f}")
