"""
pytest Unit Tests — RAG Chatbot
Tests covering ingestion, retrieval, generation, and pipeline components.
Run with: pytest tests/ -v
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.document_loader import Document, DocumentLoader
from src.ingestion.chunker import TextChunker
from src.ingestion.index_builder import FAISSIndexBuilder
from src.retrieval.context_builder import ContextBuilder
from src.generation.prompt_builder import PromptBuilder
from src.generation.citation_tracker import CitationTracker
from src.pipeline.conversation import ConversationManager


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_text():
    return (
        "Machine learning is a subset of artificial intelligence. "
        "It allows systems to learn from data and improve over time. "
        "Deep learning uses multi-layer neural networks for complex tasks. "
        "Natural language processing enables computers to understand human language. "
        "Transformers have revolutionized NLP with self-attention mechanisms."
    )


@pytest.fixture(scope="session")
def sample_documents(sample_text):
    return [
        Document(
            content=sample_text,
            metadata={"source": "test.txt", "page": 1, "format": "txt"},
        ),
        Document(
            content="FAISS is a library for efficient similarity search. "
                    "It enables fast nearest-neighbor lookup in high-dimensional spaces.",
            metadata={"source": "faiss.txt", "page": 1, "format": "txt"},
        ),
    ]


@pytest.fixture(scope="session")
def chunker():
    return TextChunker(config={
        "chunking": {"chunk_size": 200, "chunk_overlap": 30, "min_chunk_size": 20}
    })


@pytest.fixture(scope="session")
def chunks(chunker, sample_documents):
    return chunker.chunk_documents(sample_documents)


@pytest.fixture(scope="session")
def embedder():
    """Load the embedding model once per test session."""
    from src.ingestion.embedder import EmbeddingEngine
    return EmbeddingEngine(config={
        "embedding": {"model": "all-MiniLM-L6-v2", "dimension": 384, "batch_size": 32, "device": "cpu", "normalize": True}
    })


@pytest.fixture(scope="session")
def embeddings(embedder, chunks):
    texts = [c.content for c in chunks]
    return embedder.embed_texts(texts, use_cache=False, show_progress=False)


@pytest.fixture(scope="session")
def index_builder(embeddings, chunks):
    builder = FAISSIndexBuilder()
    builder.build_index(embeddings, chunks)
    return builder


# ── Document Loader Tests ─────────────────────────────────────────────────────

def test_document_loader_txt(tmp_path):
    """Load a text file and verify content is preserved."""
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Hello world. This is a test document.", encoding="utf-8")

    loader = DocumentLoader()
    docs = loader.load_txt(str(txt_file))

    assert len(docs) == 1
    assert "Hello world" in docs[0].content
    assert docs[0].metadata["format"] == "txt"
    assert docs[0].metadata["source"] == "test.txt"


def test_document_loader_pdf(tmp_path):
    """Create a minimal PDF and verify loader returns documents."""
    try:
        import PyPDF2
        from reportlab.pdfgen import canvas

        pdf_path = tmp_path / "test.pdf"
        c = canvas.Canvas(str(pdf_path))
        c.drawString(100, 750, "This is a test PDF document.")
        c.save()

        loader = DocumentLoader()
        docs = loader.load_pdf(str(pdf_path))
        assert isinstance(docs, list)
    except ImportError:
        pytest.skip("reportlab not installed — skipping PDF creation test")


def test_document_loader_directory(tmp_path):
    """Load a directory and verify multiple files are loaded."""
    (tmp_path / "doc1.txt").write_text("First document content here.", encoding="utf-8")
    (tmp_path / "doc2.txt").write_text("Second document content here.", encoding="utf-8")
    (tmp_path / "ignored.xyz").write_text("Not a supported format.", encoding="utf-8")

    loader = DocumentLoader()
    docs = loader.load_directory(str(tmp_path))

    assert len(docs) == 2
    sources = {d.metadata["source"] for d in docs}
    assert "doc1.txt" in sources
    assert "doc2.txt" in sources


def test_document_loader_deduplication(tmp_path):
    """Verify duplicate files are skipped."""
    content = "Duplicate content that should only be loaded once."
    (tmp_path / "original.txt").write_text(content, encoding="utf-8")
    (tmp_path / "copy.txt").write_text(content, encoding="utf-8")  # identical content

    loader = DocumentLoader()
    docs = loader.load_directory(str(tmp_path))
    assert len(docs) == 1  # only one loaded due to hash deduplication


# ── Chunker Tests ─────────────────────────────────────────────────────────────

def test_chunker_size(chunker, sample_documents):
    """All chunks must be within the max chunk size."""
    chunks = chunker.chunk_documents(sample_documents, strategy="recursive")
    max_size = chunker.chunk_size
    for c in chunks:
        assert len(c.content) <= max_size + 50, (
            f"Chunk exceeds max size: {len(c.content)} > {max_size}"
        )


def test_chunker_metadata(chunks):
    """All chunks must have required metadata fields."""
    required_fields = {"source", "chunk_id", "chunk_index"}
    for c in chunks:
        missing = required_fields - set(c.metadata.keys())
        assert not missing, f"Chunk missing metadata fields: {missing}"


def test_chunker_non_empty(chunks):
    """No chunk should be empty."""
    for c in chunks:
        assert c.content.strip(), "Found empty chunk"


def test_chunker_semantic_strategy(chunker, sample_documents):
    """Semantic split should produce non-empty chunks."""
    chunks = chunker.chunk_documents(sample_documents, strategy="semantic")
    assert len(chunks) > 0
    for c in chunks:
        assert len(c.content.strip()) >= chunker.min_chunk_size


# ── Embedder Tests ────────────────────────────────────────────────────────────

def test_embedder_dimensions(embedder):
    """Embeddings must have shape (N, 384)."""
    texts = ["Hello world", "Machine learning is great", "Test text"]
    embs = embedder.embed_texts(texts, use_cache=False, show_progress=False)
    assert embs.shape == (3, 384), f"Expected (3, 384), got {embs.shape}"


def test_embedder_normalization(embedder):
    """L2-normalized embeddings must have norm ≈ 1.0."""
    texts = ["Normalized embedding test", "Another sentence here"]
    embs = embedder.embed_texts(texts, use_cache=False, show_progress=False)
    norms = np.linalg.norm(embs, axis=1)
    for norm in norms:
        assert abs(norm - 1.0) < 0.01, f"Embedding norm not ≈ 1.0: {norm}"


def test_embedder_query(embedder):
    """Query embedding must have shape (384,)."""
    emb = embedder.embed_query("What is machine learning?")
    assert emb.shape == (384,), f"Expected (384,), got {emb.shape}"
    norm = np.linalg.norm(emb)
    assert abs(norm - 1.0) < 0.01


# ── FAISS Index Tests ─────────────────────────────────────────────────────────

def test_index_build_and_search(index_builder, embedder):
    """Build a small index and verify search returns sensible results."""
    assert index_builder.is_loaded()
    stats = index_builder.get_stats()
    assert stats["total_chunks"] > 0

    query_emb = embedder.embed_query("neural networks deep learning")
    results = index_builder.search(query_emb, top_k=3)

    assert len(results) > 0
    assert "text" in results[0]
    assert "score" in results[0]
    assert results[0]["score"] >= results[-1]["score"]  # sorted descending


def test_index_save_and_load(index_builder, embedder, tmp_path):
    """Save index to disk and reload, verify results are identical."""
    index_builder.save(str(tmp_path))

    new_builder = FAISSIndexBuilder()
    new_builder.load(str(tmp_path))

    q_emb = embedder.embed_query("similarity search")
    original = index_builder.search(q_emb, top_k=2)
    reloaded = new_builder.search(q_emb, top_k=2)

    assert len(original) == len(reloaded)
    assert original[0]["text"] == reloaded[0]["text"]


# ── Context Builder Tests ─────────────────────────────────────────────────────

def test_context_builder_format():
    """Context string must contain numbered [Source N] labels."""
    builder = ContextBuilder()
    results = [
        {"text": "Machine learning uses data.", "chunk_id": "c1", "metadata": {"source": "ml.pdf", "page": 1}, "score": 0.9},
        {"text": "Deep learning uses neural networks.", "chunk_id": "c2", "metadata": {"source": "dl.pdf", "page": 2}, "score": 0.8},
    ]
    context, source_map = builder.build_context("What is ML?", results)

    assert "[Source 1" in context
    assert "[Source 2" in context
    assert 1 in source_map
    assert 2 in source_map
    assert source_map[1]["source"] == "ml.pdf"


def test_context_builder_deduplication():
    """Near-duplicate chunks must be removed."""
    builder = ContextBuilder(config={"retrieval": {"dedup_threshold": 0.8}})
    text = "Machine learning is a subset of artificial intelligence and data science."
    results = [
        {"text": text, "chunk_id": "c1", "metadata": {"source": "a.txt", "page": 1}, "score": 0.9},
        {"text": text, "chunk_id": "c2", "metadata": {"source": "b.txt", "page": 1}, "score": 0.85},
    ]
    context, source_map = builder.build_context("ML?", results)
    assert len(source_map) == 1  # duplicate removed


# ── Prompt Builder Tests ──────────────────────────────────────────────────────

def test_prompt_builder_format():
    """RAG prompt must contain context and question."""
    builder = PromptBuilder()
    prompt = builder.build_rag_prompt("What is ML?", "Context: Machine learning...")
    assert "What is ML?" in prompt
    assert "Context" in prompt


def test_prompt_builder_messages():
    """build_messages must return list with system + user messages."""
    builder = PromptBuilder()
    msgs = builder.build_messages("What is NLP?", "NLP is about language processing.")
    assert len(msgs) >= 2
    roles = [m["role"] for m in msgs]
    assert "system" in roles
    assert "user" in roles


# ── Citation Tracker Tests ────────────────────────────────────────────────────

def test_citation_parser():
    """Citation parser must extract all [Source N] references."""
    tracker = CitationTracker()
    text = "First point [Source 1]. Second point [Source 2]. Third [source 3]."
    cited = tracker.parse_citations(text)
    assert set(cited) == {1, 2, 3}


def test_citation_parser_no_citations():
    """Parser must return empty list when no citations present."""
    tracker = CitationTracker()
    cited = tracker.parse_citations("No citations in this text at all.")
    assert cited == []


def test_citation_format_footnotes():
    """Footnotes must include source name and page number."""
    tracker = CitationTracker()
    source_map = {
        1: {"source": "ml.pdf", "page": 5, "text": "ML text...", "score": 0.9},
        2: {"source": "nlp.pdf", "page": 3, "text": "NLP text...", "score": 0.8},
    }
    footnotes = tracker.format_footnotes(source_map, [1, 2])
    assert "ml.pdf" in footnotes
    assert "nlp.pdf" in footnotes
    assert "Page 5" in footnotes


# ── Conversation Manager Tests ────────────────────────────────────────────────

def test_conversation_memory():
    """Conversation must store and retrieve turns correctly."""
    mgr = ConversationManager(max_history=5)
    mgr.add_turn("user", "Hello!")
    mgr.add_turn("assistant", "Hi there!")
    mgr.add_turn("user", "How are you?")

    history = mgr.get_history()
    assert len(history) == 3
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[0]["content"] == "Hello!"


def test_conversation_max_history():
    """Conversation must not exceed max_history * 2 messages."""
    mgr = ConversationManager(max_history=2)
    for i in range(10):
        mgr.add_turn("user", f"Question {i}")
        mgr.add_turn("assistant", f"Answer {i}")

    assert len(mgr.get_history()) <= 4  # 2 pairs × 2 messages


def test_conversation_clear():
    """Clear must reset history to empty."""
    mgr = ConversationManager()
    mgr.add_turn("user", "test")
    mgr.clear()
    assert not mgr.has_history()


def test_conversation_save_load(tmp_path):
    """Save and reload a conversation, verify content matches."""
    mgr = ConversationManager()
    mgr.add_turn("user", "What is RAG?")
    mgr.add_turn("assistant", "RAG is Retrieval-Augmented Generation.")

    save_path = str(tmp_path / "convo.json")
    mgr.save(save_path)

    mgr2 = ConversationManager()
    mgr2.load(save_path)

    assert mgr2.turn_count() == 2
    assert mgr2.get_history()[0]["content"] == "What is RAG?"
