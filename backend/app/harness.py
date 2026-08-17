"""Pipeline orchestration: STT (optional) -> embed -> retrieve -> guardrail
pre-check -> generate -> guardrail post-check, with stage timing and
structured error recovery.

Error handling policy (deliberately not a single bare try/except):
- STT failure and retrieval failure are unrecoverable for this request —
  they propagate as typed PipelineError subclasses (see errors.py) for
  main.py to turn into structured HTTP error responses.
- Generation failure is recoverable: we still have retrieved chunks and full
  latency data, so we return a normal QueryResponse with `declined=True` and
  the failure explained in `decline_reason`, instead of a 500.
"""
from __future__ import annotations

import logging

from app.errors import GenerationError, RetrievalError, STTError
from app.generation import OllamaGenerator
from app.guardrails import evaluate_post_generation, evaluate_pre_generation
from app.latency import LatencyTracker
from app.retrieval import Retriever
from app.schemas import ChunkingStrategy, QueryResponse
from app.stt import SarvamSTT

logger = logging.getLogger(__name__)


class RagHarness:
    def __init__(
        self,
        retriever: Retriever,
        stt_client: SarvamSTT,
        generator: OllamaGenerator,
        off_topic_threshold: float,
        groundedness_threshold: float,
    ):
        self.retriever = retriever
        self.stt_client = stt_client
        self.generator = generator
        self.off_topic_threshold = off_topic_threshold
        self.groundedness_threshold = groundedness_threshold

    def run_text_query(self, query: str, strategy: ChunkingStrategy, top_k: int) -> QueryResponse:
        tracker = LatencyTracker()
        return self._run(query=query, transcribed=False, strategy=strategy, top_k=top_k, tracker=tracker)

    def run_voice_query(
        self, audio_bytes: bytes, filename: str, strategy: ChunkingStrategy, top_k: int
    ) -> QueryResponse:
        tracker = LatencyTracker()
        try:
            with tracker.stage("stt"):
                stt_result = self.stt_client.transcribe(audio_bytes, filename=filename)
        except STTError:
            logger.exception("STT stage failed")
            raise  # unrecoverable — no query text to work with at all

        query = stt_result["transcript"]
        return self._run(query=query, transcribed=True, strategy=strategy, top_k=top_k, tracker=tracker)

    def _run(
        self,
        query: str,
        transcribed: bool,
        strategy: ChunkingStrategy,
        top_k: int,
        tracker: LatencyTracker,
    ) -> QueryResponse:
        try:
            with tracker.stage("embedding"):
                query_vector = self.retriever.embed_query(query)
            with tracker.stage("retrieval"):
                chunks = self.retriever.search(query_vector, strategy=strategy, top_k=top_k)
        except RetrievalError:
            logger.exception("Retrieval stage failed")
            raise  # unrecoverable — nothing to ground an answer in

        top_similarity = chunks[0].score if chunks else 0.0
        with tracker.stage("guardrails"):
            pre_guardrail = evaluate_pre_generation(top_similarity, self.off_topic_threshold)

        if not pre_guardrail.passed:
            return QueryResponse(
                query=query,
                transcribed=transcribed,
                answer=None,
                declined=True,
                decline_reason=pre_guardrail.reason,
                chunking_strategy=strategy,
                retrieved_chunks=chunks,
                guardrails=pre_guardrail,
                latency=tracker.finish(),
            )

        try:
            with tracker.stage("generation"):
                answer = self.generator.generate(query, chunks)
        except GenerationError as exc:
            logger.exception("Generation stage failed; degrading gracefully")
            return QueryResponse(
                query=query,
                transcribed=transcribed,
                answer=None,
                declined=True,
                decline_reason=f"Generation unavailable: {exc.message}",
                chunking_strategy=strategy,
                retrieved_chunks=chunks,
                guardrails=pre_guardrail,
                latency=tracker.finish(),
            )

        with tracker.stage("guardrails"):
            post_guardrail = evaluate_post_generation(
                pre_guardrail, answer, chunks, self.groundedness_threshold
            )

        return QueryResponse(
            query=query,
            transcribed=transcribed,
            answer=answer if post_guardrail.passed else None,
            declined=not post_guardrail.passed,
            decline_reason=post_guardrail.reason,
            chunking_strategy=strategy,
            retrieved_chunks=chunks,
            guardrails=post_guardrail,
            latency=tracker.finish(),
        )
