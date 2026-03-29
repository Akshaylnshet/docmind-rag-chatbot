"""
FAISS Index Builder — Ingestion Module
Builds, saves, loads, and searches a FAISS vector index.
Stores chunk metadata in a companion JSON file.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)

INDEX_FILE = "faiss.index"
METADATA_FILE = "metadata.json"


class FAISSIndexBuilder:
    """
    Wraps FAISS for building and searching a vector index.
    - Uses IndexFlatIP for small/medium corpora (exact cosine search)
    - Uses IndexIVFFlat for large corpora (>50K chunks, approximate)
    - Stores chunk metadata separately in a JSON file
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize with optional config.

        Args:
            config: Loaded config.yaml dict.
        """
        faiss_cfg = (config or {}).get("faiss", {})
        emb_cfg = (config or {}).get("embedding", {})

        self.dimension: int = emb_cfg.get("dimension", 384)
        self.index_type: str = faiss_cfg.get("index_type", "flat")
        self.ivf_nlist_ratio: int = faiss_cfg.get("ivf_nlist_ratio", 10)

        self._index = None           # FAISS index object
        self._chunks: List[Dict] = []  # Chunk metadata list (index i → chunk i)

        logger.debug(f"FAISSIndexBuilder initialized (dim={self.dimension}, type={self.index_type})")

    # ── Index Construction ────────────────────────────────────────────────────

    def build_index(self, embeddings: np.ndarray, chunks: List[Document]) -> None:
        """
        Build a FAISS index from embeddings and store chunk metadata.

        Args:
            embeddings: Float32 array of shape (N, dimension)
            chunks: List of Document objects (same length as embeddings)
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and chunks ({len(chunks)}) must have same length"
            )

        n = len(embeddings)
        logger.info(f"Building FAISS index: {n} vectors, dim={self.dimension}")
        t0 = time.time()

        embeddings = embeddings.astype(np.float32)

        if self.index_type == "ivf" or n > 50_000:
            # IVF for large corpora
            nlist = min(100, max(10, n // self.ivf_nlist_ratio))
            quantizer = faiss.IndexFlatIP(self.dimension)
            self._index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            self._index.train(embeddings)
            logger.info(f"Using IVF index with nlist={nlist}")
        else:
            # Exact inner-product search (cosine with normalized vectors)
            self._index = faiss.IndexFlatIP(self.dimension)

        self._index.add(embeddings)

        # Store metadata alongside the index
        self._chunks = [
            {
                "text": doc.content,
                **doc.metadata,
            }
            for doc in chunks
        ]

        elapsed = time.time() - t0
        logger.info(f"Index built: {self._index.ntotal} vectors in {elapsed:.2f}s")

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Search the index for the top-k nearest vectors.

        Args:
            query_embedding: Shape (dimension,) float32 array
            top_k: Number of results to return

        Returns:
            List of dicts [{text, metadata..., score}] sorted by relevance
        """
        if self._index is None:
            raise RuntimeError("Index not built or loaded. Call build_index() or load() first.")

        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        actual_k = min(top_k, self._index.ntotal)

        scores, indices = self._index.search(query_embedding, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            results.append({
                "text": chunk["text"],
                "metadata": {k: v for k, v in chunk.items() if k != "text"},
                "score": float(score),
                "faiss_idx": int(idx),
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)

    # ── Incremental Updates ───────────────────────────────────────────────────

    def add_documents(self, new_embeddings: np.ndarray, new_chunks: List[Document]) -> None:
        """
        Add new documents to the existing index without full rebuild.

        Args:
            new_embeddings: Float32 embeddings for new chunks
            new_chunks: Corresponding Document objects
        """
        if self._index is None:
            raise RuntimeError("No existing index. Call build_index() first.")

        new_embeddings = new_embeddings.astype(np.float32)
        self._index.add(new_embeddings)
        self._chunks.extend([
            {"text": doc.content, **doc.metadata} for doc in new_chunks
        ])
        logger.info(f"Added {len(new_chunks)} chunks. Total: {self._index.ntotal}")

    def delete_document(self, source_name: str) -> int:
        """
        Remove all chunks from a specific source document.
        Note: FAISS FlatIP doesn't support direct deletion — rebuilds needed.
        This marks chunks as deleted and rebuilds from scratch.

        Args:
            source_name: The source filename to remove (e.g., "report.pdf")

        Returns:
            Number of chunks removed
        """
        import faiss

        original_count = len(self._chunks)
        kept_chunks = [c for c in self._chunks if c.get("source") != source_name]
        removed = original_count - len(kept_chunks)

        if removed == 0:
            logger.warning(f"No chunks found for source: {source_name}")
            return 0

        # Rebuild index without the deleted document
        # (requires re-embedding, which we can't do here without the embedder)
        # We just update metadata; actual index rebuild must be triggered externally
        logger.warning(
            f"Soft-deleted {removed} metadata entries for '{source_name}'. "
            "Run full re-index to remove from FAISS vector store."
        )
        self._chunks = kept_chunks
        return removed

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: str) -> None:
        """
        Save FAISS index and metadata to disk.

        Args:
            directory: Directory path to save files
        """
        import faiss

        if self._index is None:
            raise RuntimeError("No index to save.")

        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(dir_path / INDEX_FILE))
        with open(dir_path / METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self._chunks, f, ensure_ascii=False, indent=2)

        index_size_mb = (dir_path / INDEX_FILE).stat().st_size / (1024 * 1024)
        logger.info(f"Index saved to {directory}/ ({index_size_mb:.1f} MB)")

    def load(self, directory: str) -> None:
        """
        Load FAISS index and metadata from disk.

        Args:
            directory: Directory path containing saved index files
        """
        import faiss

        dir_path = Path(directory)
        index_path = dir_path / INDEX_FILE
        meta_path = dir_path / METADATA_FILE

        if not index_path.exists():
            raise FileNotFoundError(f"No FAISS index found at {index_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"No metadata file found at {meta_path}")

        self._index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            self._chunks = json.load(f)

        logger.info(f"Index loaded: {self._index.ntotal} vectors from {directory}/")

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """
        Return statistics about the current index.

        Returns:
            Dict with total_chunks, index_size_mb, unique_documents, avg_chunk_length
        """
        if self._index is None:
            return {
                "total_chunks": 0,
                "index_size_mb": 0,
                "unique_documents": 0,
                "avg_chunk_length": 0,
            }

        unique_docs = len(set(c.get("source", "") for c in self._chunks))
        avg_length = (
            sum(len(c.get("text", "")) for c in self._chunks) / len(self._chunks)
            if self._chunks else 0
        )

        # Estimate index size in memory
        index_size_mb = (self._index.ntotal * self.dimension * 4) / (1024 * 1024)

        return {
            "total_chunks": self._index.ntotal,
            "index_size_mb": round(index_size_mb, 2),
            "unique_documents": unique_docs,
            "avg_chunk_length": round(avg_length, 1),
        }

    def is_loaded(self) -> bool:
        """Return True if an index is loaded/built."""
        return self._index is not None and self._index.ntotal > 0


if __name__ == "__main__":
    """Standalone test — run: python -m src.ingestion.index_builder"""
    logging.basicConfig(level=logging.DEBUG)

    from src.ingestion.document_loader import Document
    from src.ingestion.embedder import EmbeddingEngine

    # Create sample chunks
    sample_chunks = [
        Document("RAG stands for Retrieval-Augmented Generation.", {"source": "test.txt", "page": 1, "format": "txt"}),
        Document("FAISS is a library by Meta for efficient similarity search.", {"source": "test.txt", "page": 2, "format": "txt"}),
        Document("Sentence transformers create semantic embeddings.", {"source": "test.txt", "page": 3, "format": "txt"}),
        Document("Ollama runs large language models locally on your machine.", {"source": "guide.txt", "page": 1, "format": "txt"}),
    ]

    print("=== Building FAISS Index ===")
    engine = EmbeddingEngine()
    texts = [c.content for c in sample_chunks]
    embeddings = engine.embed_texts(texts, use_cache=False)

    builder = FAISSIndexBuilder()
    builder.build_index(embeddings, sample_chunks)

    print("\n=== Searching ===")
    query_emb = engine.embed_query("How does semantic search work?")
    results = builder.search(query_emb, top_k=3)
    for r in results:
        print(f"  Score {r['score']:.4f}: {r['text']}")

    print("\n=== Stats ===")
    print(builder.get_stats())

    print("\n=== Save & Load ===")
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        builder.save(tmpdir)
        new_builder = FAISSIndexBuilder()
        new_builder.load(tmpdir)
        results2 = new_builder.search(query_emb, top_k=2)
        print(f"After reload, top result: {results2[0]['text']}")
