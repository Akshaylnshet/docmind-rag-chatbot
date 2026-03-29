#!/usr/bin/env python3
"""
RAG Chatbot — CLI Entry Point
Usage:
    python run.py ingest           # Process documents into vector index
    python run.py query "question" # Ask a single question
    python run.py evaluate         # Run evaluation suite
    python run.py demo             # Launch Streamlit UI
    python run.py api              # Launch FastAPI backend (recommended)
"""

import argparse
import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def setup_logging(level: str = "INFO"):
    """Configure logging for the application."""
    import yaml
    config_path = Path("config/config.yaml")
    log_level = level
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        log_level = config.get("logging", {}).get("level", level)
        log_format = config.get("logging", {}).get("format", log_format)

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=log_format,
        handlers=[logging.StreamHandler()]
    )


def run_ingest(args):
    """Ingest all documents from knowledge_base/ into FAISS vector index."""
    import yaml
    logger = logging.getLogger("run.ingest")

    config_path = args.config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    kb_dir = Path(config["paths"]["knowledge_base_dir"])
    vs_dir = Path(config["paths"]["vector_store_dir"])
    vs_dir.mkdir(parents=True, exist_ok=True)

    if not kb_dir.exists() or not any(kb_dir.iterdir()):
        logger.error(f"Knowledge base directory is empty: {kb_dir}")
        logger.error("Add PDF, DOCX, or TXT files to data/knowledge_base/ first.")
        logger.info("Tip: run 'python scripts/download_sample_docs.py' to get sample documents.")
        sys.exit(1)

    total_start = time.time()
    logger.info("=" * 60)
    logger.info("RAG Chatbot — Document Ingestion Pipeline")
    logger.info("=" * 60)

    # Step 1: Load documents
    logger.info("Step 1/4: Loading documents...")
    t = time.time()
    from src.ingestion.document_loader import DocumentLoader
    loader = DocumentLoader()
    documents = loader.load_directory(str(kb_dir))
    logger.info(f"  Loaded {len(documents)} documents in {time.time()-t:.1f}s")

    if not documents:
        logger.error("No documents loaded. Check file formats (PDF, DOCX, TXT, MD, HTML).")
        sys.exit(1)

    # Step 2: Chunk documents
    logger.info("Step 2/4: Chunking documents...")
    t = time.time()
    from src.ingestion.chunker import TextChunker
    chunker = TextChunker(config=config)
    strategy = config["chunking"]["strategy"]
    chunks = chunker.chunk_documents(documents, strategy=strategy)
    logger.info(f"  Created {len(chunks)} chunks in {time.time()-t:.1f}s")

    # Step 3: Generate embeddings
    logger.info("Step 3/4: Generating embeddings...")
    t = time.time()
    from src.ingestion.embedder import EmbeddingEngine
    embedder = EmbeddingEngine(config=config)
    texts = [c.content for c in chunks]
    embeddings = embedder.embed_texts(texts)
    logger.info(f"  Embedded {len(embeddings)} chunks in {time.time()-t:.1f}s")

    # Step 4: Build and save FAISS index
    logger.info("Step 4/4: Building FAISS index...")
    t = time.time()
    from src.ingestion.index_builder import FAISSIndexBuilder
    builder = FAISSIndexBuilder(config=config)
    builder.build_index(embeddings, chunks)
    builder.save(str(vs_dir))
    logger.info(f"  Index built and saved in {time.time()-t:.1f}s")

    total_time = time.time() - total_start
    stats = builder.get_stats()
    logger.info("=" * 60)
    logger.info("Ingestion Complete!")
    logger.info(f"  Total time    : {total_time:.1f}s")
    logger.info(f"  Total chunks  : {stats['total_chunks']}")
    logger.info(f"  Documents     : {stats['unique_documents']}")
    logger.info(f"  Index size    : {stats['index_size_mb']:.1f} MB")
    logger.info(f"  Avg chunk len : {stats['avg_chunk_length']:.0f} chars")
    logger.info("=" * 60)
    logger.info("Next step: run 'make api' or 'python run.py api'")


def run_query(args):
    """Ask a single question via CLI."""
    logger = logging.getLogger("run.query")
    question = args.question

    if not question:
        logger.error("Please provide a question: python run.py query 'your question'")
        sys.exit(1)

    logger.info(f"Loading RAG pipeline...")
    from src.pipeline.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline(config_path=args.config)

    logger.info(f"Question: {question}")
    logger.info("-" * 60)

    result = pipeline.ask(question, stream=False)

    print("\n" + "=" * 60)
    print(f"QUESTION: {result['question']}")
    if result.get("condensed_question") and result["condensed_question"] != result["question"]:
        print(f"(Interpreted as: {result['condensed_question']})")
    print("=" * 60)
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\n{result['citations']}")
    latency = result.get("latency", {})
    print(f"\n[Retrieval: {latency.get('retrieval_ms', 0)}ms | Generation: {latency.get('generation_ms', 0)}ms | Total: {latency.get('total_ms', 0)}ms]")


def run_evaluate(args):
    """Run the evaluation suite."""
    logger = logging.getLogger("run.evaluate")
    logger.info("Loading RAG pipeline for evaluation...")

    from src.pipeline.rag_pipeline import RAGPipeline
    from src.evaluation.eval_metrics import RAGEvaluator
    from src.evaluation.test_questions import TEST_QUESTIONS

    pipeline = RAGPipeline(config_path=args.config)
    evaluator = RAGEvaluator(pipeline=pipeline)

    logger.info(f"Running evaluation on {len(TEST_QUESTIONS)} test questions...")
    results = evaluator.run_evaluation(pipeline, TEST_QUESTIONS)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Faithfulness       : {results['overall_faithfulness']:.2%}")
    print(f"  Answer Relevance   : {results['overall_relevance']:.2%}")
    print(f"  Citation Accuracy  : {results['overall_citation_accuracy']:.2%}")
    print(f"  Context Relevance  : {results['overall_context_relevance']:.2%}")
    latency = results.get("latency_stats", {})
    print(f"  Avg Latency        : {latency.get('avg', 0):.0f}ms")
    print(f"  P95 Latency        : {latency.get('p95', 0):.0f}ms")
    print("=" * 60)


def run_demo(args):
    """Download sample docs and launch Streamlit."""
    logger = logging.getLogger("run.demo")
    logger.info("Setting up demo...")

    import subprocess
    subprocess.run([sys.executable, "scripts/download_sample_docs.py"], check=True)

    logger.info("Ingesting sample documents...")
    run_ingest(args)

    logger.info("Launching FastAPI UI...")
    subprocess.run([sys.executable, "run.py", "api"])


def run_api(args):
    """Launch FastAPI backend with streaming chat UI."""
    import subprocess
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8000)
    reload = getattr(args, "reload", False)

    print(f"\n🚀 Starting RAG Chatbot API on http://{host}:{port}")
    print(f"   Chat UI → http://{host}:{port}/")
    print(f"   API docs → http://{host}:{port}/docs\n")

    cmd = [
        sys.executable, "-m", "uvicorn",
        "app.api:app",
        "--host", host,
        "--port", str(port),
    ]
    if reload:
        cmd.append("--reload")

    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(
        description="RAG Chatbot — Retrieval-Augmented Generation with Citations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py ingest                          # Index all docs in data/knowledge_base/
  python run.py query "What is LangChain?"      # Ask a single question
  python run.py evaluate                        # Run evaluation suite
  python run.py demo                            # Full demo setup + launch UI
        """
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Ingest mode
    ingest_parser = subparsers.add_parser("ingest", help="Index documents from knowledge_base/")

    # Query mode
    query_parser = subparsers.add_parser("query", help="Ask a single question")
    query_parser.add_argument("question", nargs="?", help="The question to ask")

    # Evaluate mode
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation suite")

    # Demo mode
    demo_parser = subparsers.add_parser("demo", help="Download sample docs + ingest + launch UI")

    # API mode
    api_parser = subparsers.add_parser("api", help="Launch FastAPI backend with streaming chat UI")
    api_parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    api_parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    api_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.mode == "ingest":
        run_ingest(args)
    elif args.mode == "query":
        run_query(args)
    elif args.mode == "evaluate":
        run_evaluate(args)
    elif args.mode == "demo":
        run_demo(args)
    elif args.mode == "api":
        run_api(args)


if __name__ == "__main__":
    main()
