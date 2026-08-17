"""Structured exceptions for each pipeline stage.

Each carries a `stage` name and a machine-readable `code` so main.py can turn
it into a consistent JSON error response instead of a bare 500 with a
swallowed traceback.
"""
from __future__ import annotations


class PipelineError(Exception):
    stage: str = "unknown"
    code: str = "pipeline_error"

    def __init__(self, message: str, *, cause: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.cause = cause


class STTError(PipelineError):
    stage = "stt"
    code = "stt_failed"


class STTAuthError(STTError):
    code = "stt_auth_failed"


class RetrievalError(PipelineError):
    stage = "retrieval"
    code = "retrieval_failed"


class IndexNotLoadedError(RetrievalError):
    code = "index_not_loaded"


class GenerationError(PipelineError):
    stage = "generation"
    code = "generation_failed"


class GenerationUnavailableError(GenerationError):
    code = "ollama_unreachable"
