# DocMind — AI Document Assistant

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-silver)
![LLM](https://img.shields.io/badge/LLM-Ollama%20Mistral-orange)
![License](https://img.shields.io/badge/License-MIT-purple)

A production-ready RAG (Retrieval-Augmented Generation) chatbot that answers questions grounded in **your** documents with verifiable source citations. Runs **100% locally** — no cloud, no API keys, no data ever leaves your machine.

Works on **macOS** (Apple Silicon & Intel), **Windows 10/11**, and **Linux**. The UI is a real-time streaming chat app served by a **FastAPI backend** with Server-Sent Events, giving instant token-by-token responses.

---

## Features

- **Multi-format ingestion** — PDF, DOCX, TXT, HTML, Markdown
- **Hybrid retrieval** — Semantic search (FAISS) + keyword search (BM25) fused with Reciprocal Rank Fusion
- **Cross-encoder reranking** — Precision boost with `ms-marco-MiniLM-L-6-v2`
- **Local LLM via Ollama** — Mistral-7B, Llama3, Phi3, or any pulled model
- **Streaming responses** — Tokens stream to the browser via SSE the moment Ollama starts generating
- **Automatic citations** — Every claim links to `[Source N]` with page numbers and relevance scores
- **Multi-turn conversation** — Follow-up questions with full chat memory
- **Built-in evaluation** — Faithfulness, relevance, and citation accuracy metrics
- **Apple Silicon optimised** — < 5s end-to-end on M3 Air, no GPU needed
- **100% private** — All processing on-device, offline after initial model download

---

## Architecture

```
User Question (browser)
        │
        ▼  HTTP POST /chat (SSE stream)
┌─────────────────────┐
│   FastAPI Backend   │  ← pipeline loaded once at startup
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Query Processor   │  condense follow-ups using chat history
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌─────────────────┐
│   HybridRetriever   │────▶│  FAISS Index    │  cosine similarity (IP)
│                     │────▶│  BM25 Index     │  keyword frequency
└────────┬────────────┘     └─────────────────┘
         │  Reciprocal Rank Fusion
         ▼
┌─────────────────────┐
│  Cross-Encoder      │  rerank top-10 → keep top-5
│  Reranker           │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Context Builder    │  format [Source N] blocks, enforce token budget
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌─────────────────┐
│  Prompt Builder     │────▶│  Ollama LLM     │  streaming generation
└────────┬────────────┘     └─────────────────┘
         │  token-by-token via SSE
         ▼
┌─────────────────────┐
│  Citation Tracker   │  parse [Source N], verify, build footnotes
└────────┬────────────┘
         │
         ▼
  Cited Answer + Sources → Browser UI
```

---

## Quick Start

### Prerequisites

- **Python 3.11+** — [python.org](https://www.python.org/downloads/)
- **Ollama** — [ollama.com/download](https://ollama.com/download) (available for macOS, Windows, Linux)
- ~6–8 GB RAM (for Mistral-7B inference)

### Setup — macOS / Linux

```bash
# 1. Install Ollama and pull a model
ollama pull mistral        # 4.1 GB

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Drop your documents into the knowledge base
cp your-files/*.pdf data/knowledge_base/

# 5. Index the documents
python run.py ingest

# 6. Launch the chatbot
python run.py api
# → open http://127.0.0.1:8000
```

### Setup — Windows

```powershell
# 1. Install Ollama from https://ollama.com/download/windows
# Then in PowerShell:
ollama pull mistral

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add documents
copy your-files\*.pdf data\knowledge_base\

# 5. Index documents
python run.py ingest

# 6. Launch the chatbot
python run.py api
# → open http://127.0.0.1:8000
```

Or with make (macOS/Linux):
```bash
make setup     # create venv + install + check Ollama
make ingest    # index documents
make api       # launch FastAPI UI
```

### Demo (no documents needed)

```bash
make demo
# Downloads sample ML/NLP papers → indexes → launches UI
```

---

## Project Structure

```
rag-chatbot/
├── app/
│   ├── api.py                   # FastAPI backend — SSE streaming, ingest, health
│   └── static/
│       └── index.html           # Single-page chat UI (vanilla JS, no framework)
├── config/
│   └── config.yaml              # All settings: model, chunk size, retrieval params
├── data/
│   ├── knowledge_base/          # Drop your PDF/DOCX/TXT files here
│   └── vector_store/            # FAISS index saved here after ingestion
├── src/
│   ├── ingestion/
│   │   ├── document_loader.py   # PDF, DOCX, TXT, HTML, Markdown loading
│   │   ├── chunker.py           # Recursive & semantic text chunking
│   │   ├── embedder.py          # Sentence-transformers embeddings (CPU, cached)
│   │   └── index_builder.py     # FAISS index: build, search, update, save/load
│   ├── retrieval/
│   │   ├── retriever.py         # Hybrid FAISS+BM25 with RRF fusion
│   │   ├── reranker.py          # Cross-encoder reranking (ms-marco-MiniLM)
│   │   └── context_builder.py   # Token budgeting + source block formatting
│   ├── generation/
│   │   ├── llm_engine.py        # Ollama API — blocking + streaming chat
│   │   ├── prompt_builder.py    # RAG prompt templates with citation rules
│   │   └── citation_tracker.py  # Parse [Source N], verify, format footnotes
│   ├── pipeline/
│   │   ├── rag_pipeline.py      # End-to-end orchestration (ask / ask_stream)
│   │   └── conversation.py      # Multi-turn chat memory (last N turns)
│   └── evaluation/
│       ├── eval_metrics.py      # Faithfulness, relevance, citation accuracy
│       └── test_questions.py    # Test Q&A pairs for evaluation
├── scripts/
│   └── download_sample_docs.py  # Download free sample PDFs for demo
├── tests/
│   └── test_pipeline.py         # pytest unit tests
├── requirements.txt             # Pinned, CPU-only, Apple Silicon compatible
├── Makefile                     # make setup / ingest / api / test / demo
└── run.py                       # CLI: ingest | query | api | evaluate | demo
```

---

## API Reference

The FastAPI backend exposes these endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/`           | Serve the chat UI |
| `POST` | `/chat`       | Stream chat response (SSE) |
| `POST` | `/ingest`     | Upload + index documents |
| `GET`  | `/health`     | Ollama status + index status |
| `GET`  | `/stats`      | Index statistics |
| `GET`  | `/models`     | List available Ollama models |
| `POST` | `/model/{name}` | Switch active model |
| `POST` | `/clear`      | Clear conversation history |
| `GET`  | `/docs`       | Auto-generated API docs (Swagger) |

### Chat request body

```json
{
  "question": "What is the main contribution of this paper?",
  "mode": "balanced",
  "temperature": 0.3,
  "show_sources": true
}
```

### SSE event types

```
data: {"type": "token",  "content": "word"}     ← streamed during generation
data: {"type": "done",   "metadata": {...}}      ← final metadata (sources, latency)
data: {"type": "error",  "content": "message"}  ← on failure
data: [DONE]                                     ← stream end sentinel
```

---

## Configuration

All settings live in `config/config.yaml`:

| Setting | Default | Description |
|---------|---------|-------------|
| `ollama.model` | `mistral` | Ollama model to use |
| `ollama.temperature` | `0.3` | Lower = more factual answers |
| `ollama.max_tokens` | `1024` | Max tokens per response |
| `embedding.model` | `all-MiniLM-L6-v2` | 80 MB embedding model (CPU) |
| `embedding.dimension` | `384` | Embedding vector size |
| `chunking.chunk_size` | `500` | Characters per chunk |
| `chunking.chunk_overlap` | `100` | Overlap between adjacent chunks |
| `retrieval.semantic_top_k` | `20` | FAISS candidates |
| `retrieval.bm25_top_k` | `20` | BM25 candidates |
| `retrieval.fusion_top_k` | `10` | After RRF fusion |
| `retrieval.rerank_top_k` | `5` | Final sources sent to LLM |
| `reranker.enabled` | `true` | Toggle cross-encoder reranking |
| `conversation.max_history` | `10` | Turns kept in memory |

### Pipeline modes (selectable in UI)

| Mode | Description |
|------|-------------|
| `fast` | Fewer candidates, no reranking — fastest responses |
| `balanced` | Default — good quality/speed tradeoff |
| `thorough` | More candidates, full reranking — best accuracy |

---

## Available Commands

```bash
# Make targets
make setup     # Create venv, install deps, verify Ollama
make ingest    # Index documents in data/knowledge_base/
make api       # Launch FastAPI + chat UI at http://127.0.0.1:8000
make test      # Run pytest unit tests
make eval      # Run evaluation suite
make demo      # Download sample docs + ingest + launch
make clean     # Remove vector store and cache files

# CLI (inside venv)
python run.py ingest
python run.py query "What is attention mechanism?"
python run.py api --host 0.0.0.0 --port 8080
python run.py api --reload          # dev mode with auto-reload
python run.py evaluate
python run.py demo
```

---

## Performance

| Operation | macOS M3 Air | Windows (Ryzen 5 / i5) | Linux (comparable CPU) |
|-----------|-------------|----------------------|----------------------|
| Index 100 pages | ~30s | ~35–45s | ~30–40s |
| Embed query | ~50ms | ~60–80ms | ~50–70ms |
| Hybrid retrieval | ~100ms | ~120ms | ~100ms |
| Reranking (10 chunks) | ~500ms | ~600–800ms | ~500–700ms |
| LLM generation (Mistral) | ~2–4s | ~3–6s | ~2–5s |
| **Total end-to-end** | **~3–5s** | **~4–7s** | **~3–6s** |

> Times vary based on CPU, RAM, and thermal conditions. A dedicated GPU is not required on any platform.

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| LLM backend | [Ollama](https://ollama.com) + Mistral-7B |
| Orchestration | [LangChain](https://langchain.com) 0.2 |
| Vector store | [FAISS-cpu](https://github.com/facebookresearch/faiss) |
| Embeddings | [Sentence Transformers](https://sbert.net) — all-MiniLM-L6-v2 |
| Keyword search | [rank-bm25](https://github.com/dorianbrown/rank_bm25) |
| Reranker | [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) |
| API server | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) |
| Streaming | Server-Sent Events (SSE) via [sse-starlette](https://github.com/sysid/sse-starlette) |
| Frontend | Vanilla HTML/CSS/JS — no framework |

---

## License

MIT — free to use, modify, and distribute.
