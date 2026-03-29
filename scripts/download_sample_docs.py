#!/usr/bin/env python3
"""
Download sample documents for the RAG Chatbot demo.
Downloads freely available PDFs from public sources.
"""

import os
import sys
import time
import hashlib
import logging
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_sample_docs")

SAMPLE_DOCS_DIR = Path("data/sample_docs")
KNOWLEDGE_BASE_DIR = Path("data/knowledge_base")

# Freely available documents for demo purposes
SAMPLE_DOCUMENTS = [
    {
        "name": "attention_is_all_you_need.pdf",
        "url": "https://arxiv.org/pdf/1706.03762",
        "description": "Attention Is All You Need — Transformer architecture paper (arXiv)",
        "fallback_text": True,
    },
    {
        "name": "bert_paper.pdf",
        "url": "https://arxiv.org/pdf/1810.04805",
        "description": "BERT: Pre-training of Deep Bidirectional Transformers (arXiv)",
        "fallback_text": True,
    },
    {
        "name": "rag_paper.pdf",
        "url": "https://arxiv.org/pdf/2005.11401",
        "description": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv)",
        "fallback_text": True,
    },
]

# Fallback: create synthetic text documents if downloads fail
FALLBACK_DOCUMENTS = [
    {
        "name": "ml_concepts_guide.txt",
        "content": """# Machine Learning Concepts Guide

## What is Machine Learning?
Machine learning (ML) is a subset of artificial intelligence (AI) that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.

## Types of Machine Learning

### Supervised Learning
Supervised learning is the machine learning task of learning a function that maps an input to an output based on example input-output pairs. Examples include:
- Linear Regression: Predicts continuous values
- Logistic Regression: Predicts categorical values (classification)
- Decision Trees: Tree-like model of decisions
- Neural Networks: Inspired by biological neural networks
- Support Vector Machines (SVM): Find optimal decision boundary

### Unsupervised Learning
Unsupervised learning is a type of machine learning that looks for previously undetected patterns in a data set with no pre-existing labels. Examples include:
- K-Means Clustering: Groups data into K clusters
- Principal Component Analysis (PCA): Dimensionality reduction
- Autoencoders: Learn efficient data representations

### Reinforcement Learning
Reinforcement learning is an area of machine learning where an agent learns to behave in an environment by performing actions and seeing the results. Key concepts:
- Agent: The learner/decision maker
- Environment: What the agent interacts with
- Reward: Feedback signal from the environment
- Policy: Strategy that the agent employs

## Deep Learning
Deep learning is part of a broader family of machine learning methods based on artificial neural networks. Deep learning uses multiple layers to progressively extract higher-level features from the raw input.

### Convolutional Neural Networks (CNN)
CNNs are a class of deep neural networks, most commonly applied to analyzing visual imagery. They use convolution operations to detect patterns.

### Recurrent Neural Networks (RNN)
RNNs are a class of neural networks that allow previous outputs to be used as inputs while having hidden states. They are good for sequential data.

### Transformers
The Transformer is a deep learning model that adopts the mechanism of self-attention, differentially weighting the significance of each part of the input data. First introduced in "Attention Is All You Need" (2017), transformers have revolutionized NLP.

## Key Metrics
- Accuracy: Ratio of correct predictions to total predictions
- Precision: True positives / (True positives + False positives)
- Recall: True positives / (True positives + False negatives)
- F1 Score: Harmonic mean of precision and recall
- AUC-ROC: Area Under the Receiver Operating Characteristic Curve

## Overfitting and Underfitting
- Overfitting: Model performs well on training data but poorly on unseen data
- Underfitting: Model is too simple to capture the underlying patterns
- Regularization: Techniques to prevent overfitting (L1, L2, Dropout)

## Common Frameworks
- TensorFlow: Open-source ML framework by Google
- PyTorch: Open-source ML framework by Meta
- Scikit-learn: Simple and efficient tools for data mining and analysis
- Keras: High-level neural networks API
""",
    },
    {
        "name": "nlp_handbook.txt",
        "content": """# Natural Language Processing Handbook

## Introduction to NLP
Natural Language Processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language. The goal of NLP is to enable computers to understand, interpret, and generate human language.

## Core NLP Tasks

### Text Classification
Text classification is the process of assigning predefined categories to text documents. Applications include:
- Sentiment Analysis: Determining the emotional tone of text
- Spam Detection: Identifying unwanted emails
- Topic Categorization: Assigning documents to topics

### Named Entity Recognition (NER)
NER identifies and classifies named entities in text into predefined categories such as persons, organizations, locations, dates, and more.

### Machine Translation
Machine translation is the use of software to translate text or speech from one language to another. Modern approaches use neural machine translation (NMT) with encoder-decoder architectures.

### Question Answering
Question answering systems provide answers to questions posed in natural language. There are two main types:
- Extractive QA: Extracts the answer directly from the context
- Generative QA: Generates the answer from scratch (like RAG systems)

### Text Summarization
Text summarization creates a shorter version of a document while preserving key information:
- Extractive: Selects important sentences from the original text
- Abstractive: Generates new sentences that capture the essence

## Word Representations

### Bag of Words (BoW)
Bag of Words is a representation that describes the occurrence of words in a document. It disregards grammar and word order.

### TF-IDF
Term Frequency-Inverse Document Frequency is a numerical statistic that reflects the importance of a word in a document relative to a corpus.

### Word Embeddings
Word embeddings are dense vector representations of words:
- Word2Vec: Predicts context words from target word (or vice versa)
- GloVe: Global Vectors for Word Representation
- FastText: Extension of Word2Vec with subword information

### Contextual Embeddings
Unlike static embeddings, contextual embeddings change based on context:
- ELMo: Embeddings from Language Models
- BERT: Bidirectional Encoder Representations from Transformers
- GPT: Generative Pre-trained Transformer

## The Transformer Architecture
The Transformer, introduced in 2017, uses self-attention mechanisms:
1. Input Embedding: Convert tokens to vectors
2. Positional Encoding: Add position information
3. Multi-Head Attention: Attend to different parts of the sequence
4. Feed-Forward Network: Process each position independently
5. Layer Normalization: Stabilize training
6. Output: Generate predictions

## BERT and Fine-tuning
BERT (Bidirectional Encoder Representations from Transformers) is pre-trained on:
- Masked Language Modeling (MLM): Predict masked tokens
- Next Sentence Prediction (NSP): Predict if sentences are consecutive

Fine-tuning BERT for downstream tasks involves:
1. Adding task-specific output layers
2. Training on labeled task data
3. Using a small learning rate to preserve pre-trained knowledge

## Large Language Models (LLMs)
LLMs are trained on vast amounts of text data:
- GPT-3/4: Autoregressive models by OpenAI
- LLaMA: Open source models by Meta
- Mistral: Efficient open-source models
- Claude: Constitutional AI models by Anthropic

## Retrieval-Augmented Generation (RAG)
RAG combines retrieval with generation:
1. Index documents in a vector store
2. Retrieve relevant passages for each query
3. Generate answers grounded in retrieved context
4. Cite sources for verifiability

Benefits of RAG:
- Reduces hallucinations by grounding answers in real documents
- Enables use of up-to-date information without retraining
- Provides source attribution and citations
- Works with any LLM backend
""",
    },
    {
        "name": "python_quick_reference.txt",
        "content": """# Python Quick Reference Guide

## Python Basics

### Data Types
Python has several built-in data types:
- int: Integer numbers (e.g., 42, -7, 0)
- float: Floating point numbers (e.g., 3.14, -2.5)
- str: Text strings (e.g., "hello", 'world')
- bool: Boolean values (True or False)
- list: Ordered, mutable sequences [1, 2, 3]
- tuple: Ordered, immutable sequences (1, 2, 3)
- dict: Key-value pairs {"key": "value"}
- set: Unordered collections of unique items {1, 2, 3}

### Control Flow
```python
# If statements
if condition:
    do_something()
elif other_condition:
    do_other_thing()
else:
    do_default()

# For loops
for item in iterable:
    process(item)

# While loops
while condition:
    do_something()
```

### Functions
Functions are defined using the `def` keyword:
```python
def function_name(param1, param2, default_param=None):
    \"\"\"Docstring explaining what the function does.\"\"\"
    result = param1 + param2
    return result
```

### List Comprehensions
A concise way to create lists:
```python
squares = [x**2 for x in range(10)]
evens = [x for x in range(20) if x % 2 == 0]
```

### Decorators
Decorators modify the behavior of functions:
```python
@decorator
def my_function():
    pass
```

## Object-Oriented Programming

### Classes
```python
class Animal:
    def __init__(self, name: str, species: str):
        self.name = name
        self.species = species

    def speak(self) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"Animal(name={self.name}, species={self.species})"

class Dog(Animal):
    def __init__(self, name: str):
        super().__init__(name, "Canis lupus familiaris")

    def speak(self) -> str:
        return f"{self.name} says: Woof!"
```

### Dataclasses
Python 3.7+ provides the `@dataclass` decorator:
```python
from dataclasses import dataclass, field
from typing import List

@dataclass
class Document:
    content: str
    metadata: dict = field(default_factory=dict)
    source: str = ""
    page: int = 0
```

## File Operations
```python
# Reading files
with open("file.txt", "r", encoding="utf-8") as f:
    content = f.read()

# Writing files
with open("output.txt", "w", encoding="utf-8") as f:
    f.write("Hello, World!")
```

## Error Handling
```python
try:
    result = risky_operation()
except ValueError as e:
    print(f"Value error: {e}")
except (TypeError, KeyError) as e:
    print(f"Type or key error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
    raise  # Re-raise if you can't handle it
finally:
    cleanup()  # Always runs
```

## Async Programming
Python supports asynchronous programming with async/await:
```python
import asyncio

async def fetch_data(url: str) -> str:
    # Simulated async operation
    await asyncio.sleep(1)
    return f"Data from {url}"

async def main():
    results = await asyncio.gather(
        fetch_data("http://example.com/1"),
        fetch_data("http://example.com/2"),
    )
    return results
```

## Type Hints
Python 3.5+ supports type annotations:
```python
from typing import List, Dict, Optional, Tuple, Union

def process(
    items: List[str],
    config: Dict[str, int],
    max_items: Optional[int] = None
) -> Tuple[List[str], int]:
    ...
```

## Common Libraries
- pathlib: Object-oriented file system paths
- os: Operating system interface
- sys: System-specific parameters and functions
- json: JSON encoding and decoding
- logging: Flexible event logging
- argparse: Command-line argument parsing
- re: Regular expressions
- collections: Specialized container datatypes
- itertools: Functions creating iterators for efficient looping
- functools: Higher-order functions and operations on callable objects
""",
    },
]


def download_file(url: str, dest_path: Path, timeout: int = 30) -> bool:
    """Download a file from URL to destination path."""
    try:
        import requests
        logger.info(f"  Downloading: {url}")
        response = requests.get(url, timeout=timeout, stream=True, headers={
            "User-Agent": "Mozilla/5.0 (RAG Chatbot Demo Downloader)"
        })
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)

        logger.info(f"  Saved: {dest_path.name} ({downloaded / 1024:.1f} KB)")
        return True

    except Exception as e:
        logger.warning(f"  Download failed: {e}")
        return False


def create_fallback_documents(dest_dir: Path):
    """Create synthetic text documents as fallback when downloads fail."""
    logger.info("Creating fallback text documents...")
    for doc in FALLBACK_DOCUMENTS:
        path = dest_dir / doc["name"]
        if not path.exists():
            path.write_text(doc["content"], encoding="utf-8")
            logger.info(f"  Created: {doc['name']}")
        else:
            logger.info(f"  Already exists: {doc['name']}")


def main():
    """Download sample documents for the RAG chatbot demo."""
    SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("RAG Chatbot — Sample Document Downloader")
    logger.info("=" * 60)

    downloaded_count = 0
    failed_downloads = []

    for doc in SAMPLE_DOCUMENTS:
        dest_path = SAMPLE_DOCS_DIR / doc["name"]

        if dest_path.exists():
            logger.info(f"  Already exists: {doc['name']} — skipping")
            downloaded_count += 1
            continue

        logger.info(f"Downloading: {doc['description']}")
        success = download_file(doc["url"], dest_path)

        if success:
            downloaded_count += 1
            # Also copy to knowledge_base for ingestion
            kb_dest = KNOWLEDGE_BASE_DIR / doc["name"]
            if not kb_dest.exists():
                import shutil
                shutil.copy(dest_path, kb_dest)
                logger.info(f"  Copied to knowledge_base/")
        else:
            failed_downloads.append(doc["name"])

    # Create fallback text documents if some downloads failed
    if failed_downloads or downloaded_count == 0:
        logger.info("\nCreating fallback text documents (used when PDFs can't be downloaded)...")
        create_fallback_documents(SAMPLE_DOCS_DIR)
        # Copy to knowledge base
        for doc in FALLBACK_DOCUMENTS:
            src = SAMPLE_DOCS_DIR / doc["name"]
            dest = KNOWLEDGE_BASE_DIR / doc["name"]
            if src.exists() and not dest.exists():
                import shutil
                shutil.copy(src, dest)

    logger.info("\n" + "=" * 60)
    kb_files = list(KNOWLEDGE_BASE_DIR.iterdir())
    logger.info(f"Knowledge base now contains {len(kb_files)} document(s):")
    for f in kb_files:
        size_kb = f.stat().st_size / 1024
        logger.info(f"  - {f.name} ({size_kb:.1f} KB)")
    logger.info("=" * 60)
    logger.info("Next step: run 'python run.py ingest' to index these documents.")


if __name__ == "__main__":
    main()
