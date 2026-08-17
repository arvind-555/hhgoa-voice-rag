"""Sarvam Saaras speech-to-text REST wrapper.

POST multipart/form-data to https://api.sarvam.ai/speech-to-text with an
`api-subscription-key` header. Synchronous endpoint, files under 30s.
Retries with exponential backoff on transient failures (timeouts, connection
errors, 429, 5xx) but fails fast on 4xx client errors (bad audio, bad key)
since retrying those can't succeed.
"""
from __future__ import annotations

import logging

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.errors import STTAuthError, STTError

logger = logging.getLogger(__name__)


class RetryableSTTError(STTError):
    """Transient failure worth retrying (timeout / connection / 429 / 5xx)."""


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code == 401 or response.status_code == 403:
        raise STTAuthError(
            f"Sarvam STT rejected the API key (HTTP {response.status_code}). "
            f"Check SARVAM_API_KEY in .env."
        )
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableSTTError(
            f"Sarvam STT transient error (HTTP {response.status_code}): {response.text[:300]}"
        )
    if response.status_code >= 400:
        raise STTError(
            f"Sarvam STT rejected the request (HTTP {response.status_code}): {response.text[:300]}"
        )


class SarvamSTT:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        language_code: str,
        timeout_seconds: float,
        max_retries: int,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.language_code = language_code
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.webm") -> dict:
        """Returns {"transcript": str, "language_code": str}. Raises STTError
        subclasses on failure — never returns a silently-empty transcript."""
        if not self.api_key:
            raise STTAuthError("SARVAM_API_KEY is not set. Add it to backend/.env.")

        @retry(
            reraise=True,
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type((RetryableSTTError, httpx.TimeoutException, httpx.ConnectError)),
        )
        def _call() -> httpx.Response:
            files = {"file": (filename, audio_bytes, "application/octet-stream")}
            data = {"model": self.model, "language_code": self.language_code}
            headers = {"api-subscription-key": self.api_key}
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self.base_url, headers=headers, files=files, data=data)
            _raise_for_status(response)
            return response

        try:
            response = _call()
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise STTError(f"Sarvam STT unreachable: {exc}", cause=exc) from exc

        payload = response.json()
        transcript = payload.get("transcript", "").strip()
        if not transcript:
            raise STTError("Sarvam STT returned an empty transcript.")
        return {
            "transcript": transcript,
            "language_code": payload.get("language_code"),
        }
