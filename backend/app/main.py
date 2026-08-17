"""FastAPI app: voice-enabled RAG over MSMARCO-XI.

Endpoints:
  GET  /health                - liveness + index status
  POST /api/query              - text-only query (skips STT), for testing/benchmarking
  POST /api/voice-query        - multipart audio upload -> STT -> RAG pipeline
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.errors import PipelineError
from app.generation import OllamaGenerator
from app.harness import RagHarness
from app.retrieval import Retriever
from app.schemas import ChunkingStrategy, ErrorResponse, QueryResponse, TextQueryRequest
from app.stt import SarvamSTT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = get_settings()

app = FastAPI(title="HH Goa 2026 — Voice RAG", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict = {}


@app.on_event("startup")
def _startup() -> None:
    logger.info("Loading retriever (embedding model + FAISS indices)...")
    retriever = Retriever(settings.embedding_model_name, settings.index_dir)
    stt_client = SarvamSTT(
        api_key=settings.sarvam_api_key,
        base_url=settings.sarvam_stt_url,
        model=settings.sarvam_model,
        language_code=settings.sarvam_language_code,
        timeout_seconds=settings.sarvam_timeout_seconds,
        max_retries=settings.sarvam_max_retries,
    )
    generator = OllamaGenerator(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        max_retries=settings.ollama_max_retries,
        num_predict=settings.ollama_num_predict,
        num_ctx=settings.ollama_num_ctx,
    )
    harness = RagHarness(
        retriever=retriever,
        stt_client=stt_client,
        generator=generator,
        off_topic_threshold=settings.off_topic_similarity_threshold,
        groundedness_threshold=settings.groundedness_overlap_threshold,
    )
    _state["retriever"] = retriever
    _state["harness"] = harness
    logger.info(
        "Startup complete. Available chunking strategies with a built index: %s",
        retriever.available_strategies() or "NONE — run scripts/ingest.py",
    )


@app.exception_handler(PipelineError)
def handle_pipeline_error(request, exc: PipelineError):  # noqa: ANN001
    status_code = 502 if exc.stage in {"stt", "generation"} else 500
    if exc.code == "index_not_loaded":
        status_code = 503
    if exc.code in {"stt_auth_failed"}:
        status_code = 401
    logger.error("PipelineError[%s/%s]: %s", exc.stage, exc.code, exc.message)
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(error=exc.code, stage=exc.stage, detail=exc.message).model_dump(),
    )


@app.get("/health")
def health() -> dict:
    retriever: Retriever | None = _state.get("retriever")
    return {
        "status": "ok",
        "available_chunking_strategies": retriever.available_strategies() if retriever else [],
        "ollama_model": settings.ollama_model,
        "sarvam_key_configured": bool(settings.sarvam_api_key),
    }


@app.post("/api/query", response_model=QueryResponse)
def text_query(payload: TextQueryRequest) -> QueryResponse:
    harness: RagHarness = _state["harness"]
    return harness.run_text_query(
        query=payload.query, strategy=payload.chunking_strategy, top_k=payload.top_k
    )


@app.post("/api/voice-query", response_model=QueryResponse)
async def voice_query(
    file: UploadFile = File(...),
    chunking_strategy: ChunkingStrategy = Form(default=settings.default_chunking_strategy),
    top_k: int = Form(default=settings.retrieval_top_k),
) -> QueryResponse:
    harness: RagHarness = _state["harness"]
    audio_bytes = await file.read()
    return harness.run_voice_query(
        audio_bytes=audio_bytes,
        filename=file.filename or "audio.webm",
        strategy=chunking_strategy,
        top_k=top_k,
    )
