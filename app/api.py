"""
RAG Chatbot — FastAPI Backend
Serves the chat API with Server-Sent Events streaming, document ingestion,
and index management. The RAG pipeline is loaded once at startup.
"""

import asyncio
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── App Init ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="Local RAG chatbot with citation tracking, running on Ollama + FAISS",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ──────────────────────────────────────────────────────────────
_pipeline = None
_config = None


def _load_config() -> dict:
    config_path = Path("config/config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded yet. Try again shortly.")
    return _pipeline


# ── Startup: Load Pipeline Once ───────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    global _pipeline, _config
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    _config = _load_config()
    logger.info("Loading RAG pipeline (this takes ~5-10s the first time)...")

    loop = asyncio.get_event_loop()
    _pipeline = await loop.run_in_executor(None, _init_pipeline)
    logger.info("RAG pipeline ready.")


def _init_pipeline():
    from src.pipeline.rag_pipeline import RAGPipeline
    return RAGPipeline(config_path="config/config.yaml")


# ── Request / Response Models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    mode: str = "balanced"          # fast | balanced | thorough
    temperature: float = 0.3
    show_sources: bool = True


class ClearRequest(BaseModel):
    pass


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    pipeline = get_pipeline()
    try:
        import requests as req
        ollama_ok = req.get("http://localhost:11434/api/tags", timeout=2).status_code == 200
    except Exception:
        ollama_ok = False
    return {
        "status": "ok",
        "ollama": ollama_ok,
        "index_loaded": pipeline.index_builder.is_loaded(),
        "model": pipeline.llm_engine.model_name,
    }


# ── Index Stats ───────────────────────────────────────────────────────────────
@app.get("/stats")
async def stats():
    pipeline = get_pipeline()
    return pipeline.get_index_stats()


# ── Clear Conversation ────────────────────────────────────────────────────────
@app.post("/clear")
async def clear_conversation():
    pipeline = get_pipeline()
    pipeline.clear_conversation()
    return {"status": "conversation cleared"}


# ── Chat: Streaming SSE ───────────────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Stream chat response as Server-Sent Events.
    Events:
      data: {"type": "token",  "content": "word"}
      data: {"type": "done",   "metadata": {...}}
      data: {"type": "error",  "content": "msg"}
    """
    pipeline = get_pipeline()
    pipeline.set_mode(req.mode)
    pipeline.llm_engine.temperature = req.temperature

    async def event_stream():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def run_pipeline():
            try:
                for chunk in pipeline.ask_stream(req.question):
                    asyncio.run_coroutine_threadsafe(queue.put(chunk), loop)
            except Exception as e:
                asyncio.run_coroutine_threadsafe(
                    queue.put({"type": "error", "content": str(e)}), loop
                )
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(None), loop)  # sentinel

        # Run blocking pipeline in thread pool
        loop.run_in_executor(None, run_pipeline)

        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Document Ingestion ────────────────────────────────────────────────────────
@app.post("/ingest")
async def ingest_documents(files: list[UploadFile] = File(...)):
    """Upload documents and re-index. Returns chunk/doc counts."""
    pipeline = get_pipeline()
    config = _load_config()

    kb_dir = Path("data/knowledge_base")
    kb_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for uf in files:
        dest = kb_dir / uf.filename
        content = await uf.read()
        with open(dest, "wb") as f:
            f.write(content)
        saved_paths.append(str(dest))

    if not saved_paths:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    # Run ingestion in thread pool (blocking)
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run_ingestion, pipeline, config, kb_dir)
    return result


def _run_ingestion(pipeline, config, kb_dir: Path) -> dict:
    from src.ingestion.document_loader import DocumentLoader
    from src.ingestion.chunker import TextChunker
    from src.ingestion.embedder import EmbeddingEngine
    from src.ingestion.index_builder import FAISSIndexBuilder
    from src.retrieval.retriever import HybridRetriever

    t0 = time.time()

    loader = DocumentLoader()
    docs = loader.load_directory(str(kb_dir))

    chunker = TextChunker(config=config)
    chunks = chunker.chunk_documents(docs)

    embedder = EmbeddingEngine(config=config)
    embeddings = embedder.embed_texts([c.content for c in chunks])

    builder = FAISSIndexBuilder(config=config)
    builder.build_index(embeddings, chunks)

    vs_dir = config["paths"]["vector_store_dir"]
    Path(vs_dir).mkdir(parents=True, exist_ok=True)
    builder.save(vs_dir)

    # Hot-reload the pipeline's index + retriever
    pipeline.index_builder.load(vs_dir)
    pipeline.retriever = HybridRetriever(
        index_builder=pipeline.index_builder,
        embedder=pipeline.embedder,
        chunks=pipeline.index_builder._chunks,
        config=config,
    )

    elapsed = round(time.time() - t0, 1)
    return {
        "status": "ok",
        "documents": len(docs),
        "chunks": len(chunks),
        "elapsed_s": elapsed,
    }


# ── Available Models ──────────────────────────────────────────────────────────
@app.get("/models")
async def list_models():
    try:
        import requests as req
        r = req.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        return {"models": models}
    except Exception:
        return {"models": ["mistral"]}


@app.post("/model/{name}")
async def set_model(name: str):
    pipeline = get_pipeline()
    pipeline.llm_engine.model_name = name
    return {"status": "ok", "model": name}


# ── Static Files + SPA ────────────────────────────────────────────────────────
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def serve_ui():
        return FileResponse(str(static_dir / "index.html"))
