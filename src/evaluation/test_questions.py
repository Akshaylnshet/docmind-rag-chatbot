"""
Test Questions — Evaluation Module
20 test Q&A pairs for evaluating the RAG pipeline.
Covers simple lookups, multi-part questions, cross-document queries,
unanswerable questions, and follow-up conversation tests.
"""

from typing import List, Dict, Any

# Test questions template — adapt keywords based on your indexed documents
# Format: {question, expected_topics, difficulty, answerable, category}
TEST_QUESTIONS: List[Dict[str, Any]] = [

    # ── Simple Factual Lookups (5) ────────────────────────────────────────────
    {
        "question": "What is machine learning?",
        "expected_topics": ["machine learning", "artificial intelligence", "data", "algorithms"],
        "difficulty": "easy",
        "answerable": True,
        "category": "factual_lookup",
    },
    {
        "question": "What is natural language processing?",
        "expected_topics": ["NLP", "language", "text", "computers"],
        "difficulty": "easy",
        "answerable": True,
        "category": "factual_lookup",
    },
    {
        "question": "What are word embeddings?",
        "expected_topics": ["embedding", "vector", "word", "representation"],
        "difficulty": "easy",
        "answerable": True,
        "category": "factual_lookup",
    },
    {
        "question": "What is a neural network?",
        "expected_topics": ["neural", "network", "layers", "neurons"],
        "difficulty": "easy",
        "answerable": True,
        "category": "factual_lookup",
    },
    {
        "question": "What does BERT stand for and what is it used for?",
        "expected_topics": ["BERT", "bidirectional", "transformer", "pre-training"],
        "difficulty": "easy",
        "answerable": True,
        "category": "factual_lookup",
    },

    # ── Multi-part / Comparative Questions (5) ────────────────────────────────
    {
        "question": "What are the differences between supervised and unsupervised learning?",
        "expected_topics": ["supervised", "unsupervised", "labels", "clustering"],
        "difficulty": "medium",
        "answerable": True,
        "category": "multi_part",
    },
    {
        "question": "How do extractive and abstractive summarization differ?",
        "expected_topics": ["extractive", "abstractive", "summarization", "sentences"],
        "difficulty": "medium",
        "answerable": True,
        "category": "multi_part",
    },
    {
        "question": "What are the advantages and disadvantages of using transformers compared to RNNs?",
        "expected_topics": ["transformer", "RNN", "attention", "sequential"],
        "difficulty": "medium",
        "answerable": True,
        "category": "multi_part",
    },
    {
        "question": "What metrics are used to evaluate NLP models and what do they measure?",
        "expected_topics": ["accuracy", "F1", "precision", "recall", "evaluation"],
        "difficulty": "medium",
        "answerable": True,
        "category": "multi_part",
    },
    {
        "question": "Compare Word2Vec and BERT in terms of how they represent words.",
        "expected_topics": ["Word2Vec", "BERT", "static", "contextual", "embeddings"],
        "difficulty": "medium",
        "answerable": True,
        "category": "multi_part",
    },

    # ── Cross-document Questions (3) ──────────────────────────────────────────
    {
        "question": "How do machine learning concepts apply to natural language processing tasks?",
        "expected_topics": ["machine learning", "NLP", "classification", "neural networks"],
        "difficulty": "hard",
        "answerable": True,
        "category": "cross_document",
    },
    {
        "question": "What Python libraries and tools are commonly used for machine learning and NLP?",
        "expected_topics": ["Python", "library", "framework", "scikit-learn", "PyTorch"],
        "difficulty": "medium",
        "answerable": True,
        "category": "cross_document",
    },
    {
        "question": "How is deep learning used in both computer vision and NLP?",
        "expected_topics": ["deep learning", "CNN", "transformer", "vision", "language"],
        "difficulty": "hard",
        "answerable": True,
        "category": "cross_document",
    },

    # ── Unanswerable Questions (4) ────────────────────────────────────────────
    {
        "question": "What is the stock price of Google today?",
        "expected_topics": [],
        "difficulty": "easy",
        "answerable": False,
        "category": "unanswerable",
    },
    {
        "question": "Who won the FIFA World Cup in 2026?",
        "expected_topics": [],
        "difficulty": "easy",
        "answerable": False,
        "category": "unanswerable",
    },
    {
        "question": "What is Akshay's favourite programming language?",
        "expected_topics": [],
        "difficulty": "easy",
        "answerable": False,
        "category": "unanswerable",
    },
    {
        "question": "What is the recipe for making chocolate cake?",
        "expected_topics": [],
        "difficulty": "easy",
        "answerable": False,
        "category": "unanswerable",
    },

    # ── Follow-up / Conversation Memory (3) ──────────────────────────────────
    {
        "question": "Tell me more about the attention mechanism in transformers.",
        "expected_topics": ["attention", "transformer", "query", "key", "value"],
        "difficulty": "medium",
        "answerable": True,
        "category": "follow_up",
        "requires_context": "How does the Transformer architecture work?",
    },
    {
        "question": "What are some practical applications of what you just described?",
        "expected_topics": ["application", "task", "classification", "translation"],
        "difficulty": "hard",
        "answerable": True,
        "category": "follow_up",
        "requires_context": "What is machine learning?",
    },
    {
        "question": "Can you give a more detailed explanation of the last concept?",
        "expected_topics": [],
        "difficulty": "hard",
        "answerable": True,
        "category": "follow_up",
        "requires_context": "What are word embeddings?",
    },
]
