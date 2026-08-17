"""Pydantic request/response schemas shared across the API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, computed_field

ChunkingStrategy = Literal["fixed", "semantic"]


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class TextQueryRequest(BaseModel):
    """Text-only query, bypasses STT. Used for testing and the benchmark script."""

    query: str = Field(..., min_length=1, max_length=2000)
    chunking_strategy: ChunkingStrategy = "semantic"
    top_k: int = Field(default=5, ge=1, le=20)


# Voice queries arrive as multipart/form-data (audio file + form fields) and
# are parsed directly in the endpoint signature via FastAPI's File/Form, so
# there is no JSON body schema for them — see main.py::voice_query.


# ---------------------------------------------------------------------------
# Shared pipeline objects
# ---------------------------------------------------------------------------

class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float


class LatencyBreakdown(BaseModel):
    stt_ms: Optional[float] = None
    embedding_ms: Optional[float] = None
    retrieval_ms: Optional[float] = None
    generation_ms: Optional[float] = None
    guardrails_ms: Optional[float] = None
    total_ms: float

    @computed_field  # type: ignore[misc]
    @property
    def retrieval_stage_ms(self) -> Optional[float]:
        """query embedding + FAISS search combined.

        This is the ONLY figure that should be compared against the task's
        "200ms" requirement — see README for why STT and generation are
        reported separately instead of being folded into that budget.
        """
        if self.embedding_ms is None and self.retrieval_ms is None:
            return None
        return round((self.embedding_ms or 0.0) + (self.retrieval_ms or 0.0), 2)


class GuardrailResult(BaseModel):
    off_topic: bool
    grounded: bool
    top_similarity: float
    groundedness_overlap: Optional[float] = None
    passed: bool
    reason: Optional[str] = None


class QueryResponse(BaseModel):
    query: str
    transcribed: bool
    answer: Optional[str] = None
    declined: bool
    decline_reason: Optional[str] = None
    chunking_strategy: ChunkingStrategy
    retrieved_chunks: list[RetrievedChunk]
    guardrails: GuardrailResult
    latency: LatencyBreakdown


class ErrorResponse(BaseModel):
    error: str
    stage: str
    detail: str
