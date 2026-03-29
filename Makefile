# RAG Chatbot Makefile
# Usage: make <target>

VENV := venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest

.PHONY: all setup ingest api test clean demo help check-ollama

# Default target
all: help

## help: Show this help message
help:
	@echo "RAG Chatbot — Available Commands:"
	@echo ""
	@echo "  make setup    — Create venv, install all dependencies, verify Ollama"
	@echo "  make ingest   — Process documents in data/knowledge_base/ into vector index"
	@echo "  make api      — Launch FastAPI backend with streaming chat UI"
	@echo "  make test     — Run pytest unit tests"
	@echo "  make demo     — Download sample docs + ingest + launch app"
	@echo "  make clean    — Remove vector store and cached files"
	@echo "  make eval     — Run evaluation suite on test questions"
	@echo ""

## setup: Create virtual environment and install all dependencies
setup: $(VENV)/bin/activate check-ollama
	@echo "✅ Setup complete! Run 'make ingest' to index your documents."

$(VENV)/bin/activate: requirements.txt
	@echo "📦 Creating virtual environment..."
	python3 -m venv $(VENV)
	@echo "📥 Installing dependencies (this may take a few minutes)..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@touch $(VENV)/bin/activate
	@echo "✅ Virtual environment ready."

## check-ollama: Verify Ollama is installed and running
check-ollama:
	@echo "🔍 Checking Ollama..."
	@if command -v ollama >/dev/null 2>&1; then \
		echo "✅ Ollama is installed."; \
	else \
		echo "❌ Ollama not found. Install from: https://ollama.com/download/mac"; \
		exit 1; \
	fi
	@if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then \
		echo "✅ Ollama is running."; \
	else \
		echo "⚠️  Ollama is not running. Start with: open -a Ollama (or run 'ollama serve')"; \
	fi
	@if ollama list 2>/dev/null | grep -q mistral; then \
		echo "✅ Mistral model is available."; \
	else \
		echo "⚠️  Mistral not found. Pull with: ollama pull mistral"; \
	fi

## ingest: Process all documents in knowledge_base/ into a searchable vector index
ingest: $(VENV)/bin/activate
	@echo "📄 Starting document ingestion..."
	$(PYTHON) run.py ingest
	@echo "✅ Ingestion complete!"

## api: Launch FastAPI backend with streaming chat UI (recommended)
api: $(VENV)/bin/activate
	@echo "🚀 Launching RAG Chatbot FastAPI backend..."
	@echo "   Chat UI → http://127.0.0.1:8000/"
	@echo "   API docs → http://127.0.0.1:8000/docs"
	$(PYTHON) run.py api

## test: Run all pytest unit tests
test: $(VENV)/bin/activate
	@echo "🧪 Running tests..."
	$(PYTEST) tests/ -v --tb=short
	@echo "✅ Tests complete!"

## eval: Run evaluation suite
eval: $(VENV)/bin/activate
	@echo "📊 Running evaluation..."
	$(PYTHON) run.py evaluate
	@echo "✅ Evaluation complete!"

## demo: Download sample docs, ingest them, and launch the API
demo: $(VENV)/bin/activate
	@echo "🎬 Running demo setup..."
	$(PYTHON) scripts/download_sample_docs.py
	$(PYTHON) run.py ingest
	@echo "🚀 Launching demo..."
	$(PYTHON) run.py api

## clean: Remove vector store and cached embedding files
clean:
	@echo "🧹 Cleaning up..."
	rm -rf data/vector_store/*
	rm -rf data/embedding_cache/*
	rm -rf __pycache__ src/**/__pycache__ app/__pycache__
	rm -rf .pytest_cache
	find . -name "*.pyc" -delete
	@echo "✅ Clean complete."

## clean-all: Full clean including venv
clean-all: clean
	rm -rf $(VENV)
	@echo "✅ Full clean complete (venv removed)."
