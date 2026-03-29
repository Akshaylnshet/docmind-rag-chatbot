"""
RAG Evaluation Metrics — Evaluation Module
Measures faithfulness, relevance, citation accuracy, and context quality.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluates a RAGPipeline across multiple quality dimensions:
      - Faithfulness: Are answers grounded in the retrieved context?
      - Relevance: Does the answer address the question?
      - Citation Accuracy: Are [Source N] citations correct?
      - Context Relevance: Is the retrieved context relevant to the question?
    """

    def __init__(self, pipeline=None):
        """
        Initialize the evaluator.

        Args:
            pipeline: RAGPipeline instance (used for its embedder)
        """
        self.pipeline = pipeline
        self.embedder = pipeline.embedder if pipeline else None

    # ── Individual Metrics ────────────────────────────────────────────────────

    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        """
        Estimate what fraction of the answer is supported by the context.
        Method: for each answer sentence, compute max keyword overlap with context.

        Args:
            answer:  LLM-generated answer text
            context: Full context string used to generate the answer

        Returns:
            Faithfulness score 0.0–1.0
        """
        import re
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.split()) > 4]
        if not sentences:
            return 1.0

        context_lower = context.lower()
        scores = []

        for sentence in sentences:
            words = set(
                w.lower().strip(".,!?;:()")
                for w in sentence.split()
                if len(w) > 3
            )
            if not words:
                continue
            found = sum(1 for w in words if w in context_lower)
            scores.append(found / len(words))

        return round(float(np.mean(scores)) if scores else 1.0, 4)

    def evaluate_relevance(self, question: str, answer: str) -> float:
        """
        Compute cosine similarity between question and answer embeddings.
        Proxy for whether the answer addresses the question.

        Args:
            question: User's question
            answer:   LLM-generated answer

        Returns:
            Relevance score 0.0–1.0
        """
        if not self.embedder:
            logger.warning("No embedder available for relevance scoring — returning 0.5")
            return 0.5

        try:
            q_emb = self.embedder.embed_query(question)
            a_emb = self.embedder.embed_query(answer[:500])  # truncate long answers
            score = float(np.dot(q_emb, a_emb))
            return round(max(0.0, min(1.0, score)), 4)
        except Exception as e:
            logger.warning(f"Relevance scoring failed: {e}")
            return 0.5

    def evaluate_citation_accuracy(self, answer: str, source_map: Dict[int, Dict]) -> float:
        """
        Verify citations using the CitationTracker.

        Args:
            answer:     LLM-generated answer
            source_map: Source map from ContextBuilder

        Returns:
            Citation accuracy 0.0–1.0
        """
        if not self.pipeline:
            return 0.5
        result = self.pipeline.citation_tracker.verify_citations(answer, source_map)
        return result.get("accuracy", 1.0)

    def evaluate_context_relevance(
        self,
        question: str,
        retrieved_chunks: List[str],
    ) -> float:
        """
        Compute average cosine similarity between question and each retrieved chunk.

        Args:
            question:         User's question
            retrieved_chunks: List of retrieved chunk texts

        Returns:
            Context relevance score 0.0–1.0
        """
        if not self.embedder or not retrieved_chunks:
            return 0.5

        try:
            q_emb = self.embedder.embed_query(question)
            chunk_texts = [c[:300] for c in retrieved_chunks]
            chunk_embs = self.embedder.embed_texts(chunk_texts, use_cache=False, show_progress=False)
            scores = [float(np.dot(q_emb, ce)) for ce in chunk_embs]
            return round(float(np.mean(scores)) if scores else 0.5, 4)
        except Exception as e:
            logger.warning(f"Context relevance scoring failed: {e}")
            return 0.5

    # ── Full Evaluation Run ───────────────────────────────────────────────────

    def run_evaluation(
        self,
        pipeline,
        test_questions: List[Dict[str, Any]],
        output_path: Optional[str] = "data/eval_results.json",
    ) -> Dict[str, Any]:
        """
        Run the full evaluation suite over all test questions.

        Args:
            pipeline:       RAGPipeline instance to evaluate
            test_questions: List of test question dicts from test_questions.py
            output_path:    Where to save results JSON (None to skip saving)

        Returns:
            Dict with overall metrics and per-question details
        """
        if not pipeline.is_ready():
            logger.error("Pipeline not ready (no index or Ollama not running).")
            return {}

        per_question_results = []
        latencies = []

        total = len(test_questions)
        logger.info(f"Running evaluation on {total} questions...")

        for i, q_data in enumerate(test_questions, 1):
            question = q_data["question"]
            answerable = q_data.get("answerable", True)
            logger.info(f"[{i}/{total}] Evaluating: {question[:60]}")

            try:
                t0 = time.time()
                result = pipeline.ask(question, stream=False)
                latency_ms = int((time.time() - t0) * 1000)
                latencies.append(latency_ms)

                answer = result.get("answer", "")
                source_map = result.get("sources", {})
                retrieved_texts = [
                    v.get("text", "") for v in source_map.values()
                ] if source_map else []

                # Build context string from source map for faithfulness eval
                context_str = "\n".join(retrieved_texts)

                faithfulness = self.evaluate_faithfulness(answer, context_str)
                relevance = self.evaluate_relevance(question, answer)
                citation_acc = self.evaluate_citation_accuracy(answer, source_map)
                ctx_relevance = self.evaluate_context_relevance(question, retrieved_texts)

                # For unanswerable questions, check if model correctly declined
                answered_correctly = True
                if not answerable:
                    decline_phrases = [
                        "don't have", "not in", "no information", "cannot find",
                        "not enough information", "outside the scope"
                    ]
                    correctly_declined = any(p in answer.lower() for p in decline_phrases)
                    answered_correctly = correctly_declined

                per_question_results.append({
                    "question": question,
                    "category": q_data.get("category", "unknown"),
                    "difficulty": q_data.get("difficulty", "unknown"),
                    "answerable": answerable,
                    "answered_correctly": answered_correctly,
                    "faithfulness": faithfulness,
                    "relevance": relevance,
                    "citation_accuracy": citation_acc,
                    "context_relevance": ctx_relevance,
                    "latency_ms": latency_ms,
                    "answer_preview": answer[:200],
                    "sources_used": len(source_map),
                })

            except Exception as e:
                logger.error(f"Evaluation failed for '{question}': {e}")
                latencies.append(60000)
                per_question_results.append({
                    "question": question,
                    "error": str(e),
                    "faithfulness": 0, "relevance": 0,
                    "citation_accuracy": 0, "context_relevance": 0,
                    "latency_ms": 60000,
                })

        # Aggregate metrics
        valid = [r for r in per_question_results if "error" not in r]

        def avg(key):
            vals = [r[key] for r in valid if key in r]
            return round(float(np.mean(vals)) if vals else 0.0, 4)

        latency_arr = np.array(latencies) if latencies else np.array([0])
        results = {
            "overall_faithfulness":       avg("faithfulness"),
            "overall_relevance":          avg("relevance"),
            "overall_citation_accuracy":  avg("citation_accuracy"),
            "overall_context_relevance":  avg("context_relevance"),
            "total_questions":            total,
            "completed":                  len(valid),
            "latency_stats": {
                "avg":  int(np.mean(latency_arr)),
                "min":  int(np.min(latency_arr)),
                "max":  int(np.max(latency_arr)),
                "p50":  int(np.percentile(latency_arr, 50)),
                "p95":  int(np.percentile(latency_arr, 95)),
            },
            "per_question": per_question_results,
        }

        # Print summary table
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"  Faithfulness       : {results['overall_faithfulness']:.2%}")
        print(f"  Answer Relevance   : {results['overall_relevance']:.2%}")
        print(f"  Citation Accuracy  : {results['overall_citation_accuracy']:.2%}")
        print(f"  Context Relevance  : {results['overall_context_relevance']:.2%}")
        print(f"  Avg Latency        : {results['latency_stats']['avg']}ms")
        print(f"  P95 Latency        : {results['latency_stats']['p95']}ms")
        print("=" * 60)

        # Save results
        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Evaluation results saved to {output_path}")

        return results
