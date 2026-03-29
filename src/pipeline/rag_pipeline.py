"""
RAG Pipeline — End-to-End Orchestration
Wires together: Embedder → Index → Retriever → Reranker → Context → LLM → Citations
Supports blocking and streaming modes with full timing metrics.
"""

import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Generator, List

import yaml

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end RAG pipeline: question → retrieve → rerank → generate → cite.

    Initializes all components from config.yaml and verifies readiness.
    Supports three modes: fast, balanced (default), thorough.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize all pipeline components.

        Args:
            config_path: Path to config.yaml
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self._mode = "balanced"

        logger.info("Initializing RAG Pipeline components...")
        t0 = time.time()

        # 1. Embedding engine
        from src.ingestion.embedder import EmbeddingEngine
        self.embedder = EmbeddingEngine(config=self.config)

        # 2. FAISS Index
        from src.ingestion.index_builder import FAISSIndexBuilder
        self.index_builder = FAISSIndexBuilder(config=self.config)

        vs_dir = self.config["paths"]["vector_store_dir"]
        if Path(vs_dir).exists() and (Path(vs_dir) / "faiss.index").exists():
            self.index_builder.load(vs_dir)
            logger.info(f"Index loaded: {self.index_builder.get_stats()['total_chunks']} chunks")
        else:
            logger.warning(
                f"No index found at '{vs_dir}'. "
                "Run 'python run.py ingest' to build the index first."
            )

        # 3. Retriever (only if index is ready)
        self.retriever = None
        if self.index_builder.is_loaded():
            from src.retrieval.retriever import HybridRetriever
            self.retriever = HybridRetriever(
                index_builder=self.index_builder,
                embedder=self.embedder,
                chunks=self.index_builder._chunks,
                config=self.config,
            )

        # 4. Reranker
        from src.retrieval.reranker import Reranker
        self.reranker = Reranker(config=self.config)

        # 5. Context builder
        from src.retrieval.context_builder import ContextBuilder
        self.context_builder = ContextBuilder(config=self.config)

        # 6. LLM engine
        from src.generation.llm_engine import OllamaEngine
        self.llm_engine = OllamaEngine(config=self.config)

        # 7. Prompt builder
        from src.generation.prompt_builder import PromptBuilder
        self.prompt_builder = PromptBuilder(config=self.config)

        # 8. Citation tracker
        from src.generation.citation_tracker import CitationTracker
        self.citation_tracker = CitationTracker(embedder=self.embedder)

        # 9. Conversation manager
        from src.pipeline.conversation import ConversationManager
        max_hist = self.config.get("conversation", {}).get("max_history", 10)
        self.conversation = ConversationManager(max_history=max_hist)

        stats = self.index_builder.get_stats()
        elapsed = time.time() - t0
        logger.info(
            f"RAG Pipeline ready in {elapsed:.1f}s. "
            f"Index: {stats['total_chunks']} chunks from {stats['unique_documents']} docs. "
            f"LLM: {self.llm_engine.model_name} via Ollama."
        )

    # ── Config Helpers ────────────────────────────────────────────────────────

    def _load_config(self, path: str) -> dict:
        """Load and return the YAML config."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        with open(config_path) as f:
            return yaml.safe_load(f)

    def _get_mode_config(self) -> Dict[str, Any]:
        """Return retrieval parameters for the current pipeline mode."""
        modes = self.config.get("pipeline_modes", {})
        mode_cfg = modes.get(self._mode, {})

        if mode_cfg.get("use_config_defaults"):
            return self.config.get("retrieval", {})

        ret_cfg = self.config.get("retrieval", {})
        return {
            "semantic_top_k": mode_cfg.get("semantic_top_k", ret_cfg.get("semantic_top_k", 20)),
            "bm25_top_k": mode_cfg.get("bm25_top_k", ret_cfg.get("bm25_top_k", 20)),
            "fusion_top_k": mode_cfg.get("fusion_top_k", ret_cfg.get("fusion_top_k", 10)),
            "rerank_top_k": mode_cfg.get("rerank_top_k", ret_cfg.get("rerank_top_k", 5)),
            "reranker_enabled": mode_cfg.get("reranker_enabled", self.config.get("reranker", {}).get("enabled", True)),
            "max_tokens": mode_cfg.get("max_tokens", self.config.get("ollama", {}).get("max_tokens", 1024)),
        }

    def set_mode(self, mode: str):
        """
        Set the pipeline mode.

        Args:
            mode: "fast", "balanced", or "thorough"
        """
        valid = {"fast", "balanced", "thorough"}
        if mode not in valid:
            raise ValueError(f"Invalid mode '{mode}'. Choose from: {valid}")
        self._mode = mode
        logger.info(f"Pipeline mode set to: {mode}")

    def is_ready(self) -> bool:
        """Return True if the pipeline has an index loaded and LLM is reachable."""
        return self.index_builder.is_loaded() and self.llm_engine.health_check()

    # ── Core Ask ──────────────────────────────────────────────────────────────

    def ask(self, question: str, stream: bool = False) -> Dict[str, Any]:
        """
        Full RAG pipeline: question → retrieve → rerank → generate → cite.

        Steps:
          1. Condense follow-up question if there's chat history
          2. Hybrid retrieval (semantic + BM25)
          3. Cross-encoder reranking
          4. Build context window
          5. Build messages for LLM
          6. Generate answer (blocking)
          7. Parse + verify citations
          8. Update conversation history

        Args:
            question: User's question
            stream:   If True, use streaming generation (returns generator in result)

        Returns:
            Dict with: question, condensed_question, answer, citations,
                       sources (source_map), citation_verification, latency
        """
        if not question or not question.strip():
            return {"error": "Empty question", "answer": "Please enter a question."}

        if not self.index_builder.is_loaded():
            return {
                "error": "No index",
                "answer": (
                    "No documents have been indexed yet. "
                    "Run 'python run.py ingest' to index your documents first."
                ),
            }

        timings = {}
        total_start = time.time()

        # ── Step 1: Condense follow-up question ───────────────────────────────
        condense_question = question
        if self.conversation.has_history():
            t = time.time()
            condense_question = self.conversation.get_condensed_question(
                question, self.llm_engine, self.prompt_builder
            )
            timings["condense_ms"] = int((time.time() - t) * 1000)

        # ── Step 2: Retrieve ──────────────────────────────────────────────────
        t = time.time()
        mode_cfg = self._get_mode_config()
        results = self.retriever.hybrid_search(
            condense_question,
            semantic_top_k=mode_cfg.get("semantic_top_k", 20),
            bm25_top_k=mode_cfg.get("bm25_top_k", 20),
            fusion_top_k=mode_cfg.get("fusion_top_k", 10),
        )
        timings["retrieval_ms"] = int((time.time() - t) * 1000)

        if not results:
            return {
                "question": question,
                "condensed_question": condense_question,
                "answer": "I couldn't find any relevant information in the indexed documents.",
                "citations": "",
                "sources": {},
                "latency": {"total_ms": int((time.time() - total_start) * 1000)},
            }

        # ── Step 3: Rerank ────────────────────────────────────────────────────
        t = time.time()
        rerank_k = mode_cfg.get("rerank_top_k", 5)
        if mode_cfg.get("reranker_enabled", True):
            results = self.reranker.rerank(condense_question, results, top_k=rerank_k)
        else:
            results = results[:rerank_k]
        timings["rerank_ms"] = int((time.time() - t) * 1000)

        # ── Step 4: Build context ─────────────────────────────────────────────
        t = time.time()
        context_str, source_map = self.context_builder.build_context(
            condense_question, results,
            max_tokens=mode_cfg.get("max_tokens", 2048)
        )
        timings["context_ms"] = int((time.time() - t) * 1000)

        # ── Step 5 & 6: Generate answer ───────────────────────────────────────
        t = time.time()
        history = self.conversation.get_history()
        messages = self.prompt_builder.build_messages(condense_question, context_str, history)
        answer = self.llm_engine.chat(
            messages,
            max_tokens=mode_cfg.get("max_tokens", 1024)
        )
        timings["generation_ms"] = int((time.time() - t) * 1000)

        # ── Step 7: Citations ─────────────────────────────────────────────────
        cited_nums = self.citation_tracker.parse_citations(answer)
        citation_verification = self.citation_tracker.verify_citations(answer, source_map)
        footnotes = self.citation_tracker.format_footnotes(source_map, cited_nums)

        # ── Step 8: Update conversation ───────────────────────────────────────
        self.conversation.add_turn("user", question)
        self.conversation.add_turn("assistant", answer, metadata={
            "citations": footnotes,
            "sources": source_map,
            "latency": timings,
        })

        timings["total_ms"] = int((time.time() - total_start) * 1000)
        logger.info(
            f"Pipeline complete: retrieval={timings['retrieval_ms']}ms, "
            f"rerank={timings['rerank_ms']}ms, "
            f"generation={timings['generation_ms']}ms, "
            f"total={timings['total_ms']}ms"
        )

        return {
            "question": question,
            "condensed_question": condense_question,
            "answer": answer,
            "citations": footnotes,
            "sources": source_map,
            "retrieved_chunks": len(results),
            "citation_verification": citation_verification,
            "latency": timings,
        }

    def ask_stream(self, question: str) -> Generator[Dict[str, Any], None, None]:
        """
        Streaming version of ask(). Yields token dicts during generation,
        then a final "done" dict with full metadata.

        Args:
            question: User's question

        Yields:
            {"type": "token", "content": "word"} during generation
            {"type": "done", "metadata": {...}} at the end
        """
        if not self.index_builder.is_loaded():
            yield {"type": "error", "content": "No index loaded. Run 'python run.py ingest' first."}
            return

        timings = {}
        total_start = time.time()

        # Condense
        condense_question = question
        if self.conversation.has_history():
            condense_question = self.conversation.get_condensed_question(
                question, self.llm_engine, self.prompt_builder
            )

        # Retrieve + rerank + context
        mode_cfg = self._get_mode_config()
        results = self.retriever.hybrid_search(condense_question)
        timings["retrieval_ms"] = int((time.time() - total_start) * 1000)

        if not results:
            yield {"type": "error", "content": "No relevant documents found."}
            return

        results = self.reranker.rerank(condense_question, results, top_k=mode_cfg.get("rerank_top_k", 5))
        context_str, source_map = self.context_builder.build_context(condense_question, results)
        history = self.conversation.get_history()
        messages = self.prompt_builder.build_messages(condense_question, context_str, history)

        # Stream generation
        t = time.time()
        full_answer = ""
        for token in self.llm_engine.chat_stream(messages):
            full_answer += token
            yield {"type": "token", "content": token}
        timings["generation_ms"] = int((time.time() - t) * 1000)
        timings["total_ms"] = int((time.time() - total_start) * 1000)

        # Post-process citations
        cited_nums = self.citation_tracker.parse_citations(full_answer)
        footnotes = self.citation_tracker.format_footnotes(source_map, cited_nums)

        # Update history
        self.conversation.add_turn("user", question)
        self.conversation.add_turn("assistant", full_answer, metadata={
            "citations": footnotes,
            "latency": timings,
        })

        yield {
            "type": "done",
            "metadata": {
                "question": question,
                "condensed_question": condense_question,
                "citations": footnotes,
                "sources": source_map,
                "latency": timings,
            },
        }

    def clear_conversation(self):
        """Reset conversation history."""
        self.conversation.clear()

    def get_index_stats(self) -> Dict[str, Any]:
        """Return statistics about the current index."""
        return self.index_builder.get_stats()
