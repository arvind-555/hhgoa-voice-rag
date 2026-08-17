"""Local Ollama generation client (http://localhost:11434), RAG-prompted
against retrieved chunks. Retries with backoff on connection failures
(Ollama not started / model unloading) since those are transient.
"""
from __future__ import annotations

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.errors import GenerationError, GenerationUnavailableError
from app.schemas import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a concise assistant that answers ONLY using the provided context. "
    "If the context does not contain the answer, say you don't have enough "
    "information instead of guessing. Do not invent facts not present in the context."
)


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_block = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        f"Answer (grounded strictly in the context above):"
    )


class OllamaGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        num_predict: int,
        num_ctx: int | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.num_predict = num_predict
        # Smaller context = smaller KV cache = more likely to fit fully on a
        # VRAM-constrained GPU. Left unset (Ollama's per-model default)
        # unless explicitly configured — see OLLAMA_NUM_CTX in config.py.
        self.num_ctx = num_ctx

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        prompt = build_prompt(query, chunks)

        @retry(
            reraise=True,
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        )
        def _call() -> httpx.Response:
            options = {"num_predict": self.num_predict, "temperature": 0.2}
            if self.num_ctx is not None:
                options["num_ctx"] = self.num_ctx
            with httpx.Client(timeout=self.timeout_seconds) as client:
                return client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": options,
                    },
                )

        try:
            response = _call()
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise GenerationUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Is `ollama serve` running "
                f"and is `{self.model}` pulled? ({exc})",
                cause=exc,
            ) from exc

        if response.status_code == 404:
            raise GenerationError(
                f"Ollama model {self.model!r} not found. Run `ollama pull {self.model}`."
            )
        if response.status_code >= 400:
            raise GenerationError(f"Ollama error (HTTP {response.status_code}): {response.text[:300]}")

        payload = response.json()
        answer = payload.get("response", "").strip()
        if not answer:
            raise GenerationError("Ollama returned an empty response.")
        return answer
