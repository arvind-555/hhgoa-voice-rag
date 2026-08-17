"""Two swappable chunking strategies over plain text.

1. FixedSizeChunker  - fixed token-count windows with overlap.
2. SemanticChunker    - sentence-boundary aware: splits on sentence
   boundaries first, then greedily packs whole sentences into chunks up to
   a target token budget, never cutting a sentence in half.

Both expose the same `Chunker.chunk(text, doc_id) -> list[Chunk]` interface
so retrieval.py and scripts/compare_chunking.py can swap between them.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

# Simple whitespace tokenizer used only to size chunks consistently, not a
# real subword tokenizer — good enough for chunk-length budgeting and avoids
# pulling in a tokenizer dependency just for this.
_WORD_RE = re.compile(r"\S+")

# Sentence boundary heuristic: split after ., !, ? followed by whitespace and
# a capital/quote/digit, but not after common abbreviations. Good enough for
# hackathon-grade semantic chunking without an NLP dependency.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e",
    "u.s", "u.k", "no", "st", "approx", "fig",
}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'‘“])")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    raw_parts = _SENTENCE_SPLIT_RE.split(text)
    sentences: list[str] = []
    buffer = ""
    for part in raw_parts:
        candidate = (buffer + " " + part).strip() if buffer else part
        last_word = re.split(r"[\s]", candidate.strip())[-1].rstrip(".!?").lower()
        if last_word in _ABBREVIATIONS:
            buffer = candidate
            continue
        sentences.append(candidate)
        buffer = ""
    if buffer:
        sentences.append(buffer)
    return [s.strip() for s in sentences if s.strip()]


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    strategy: str
    position: int  # index of this chunk within its source document


class Chunker(ABC):
    name: str

    @abstractmethod
    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        raise NotImplementedError


class FixedSizeChunker(Chunker):
    """Fixed-size windows of `chunk_size` words with `overlap` words shared
    between consecutive chunks."""

    name = "fixed"

    def __init__(self, chunk_size: int = 120, overlap: int = 20):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        words = _WORD_RE.findall(text)
        if not words:
            return []
        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        position = 0
        start = 0
        while start < len(words):
            window = words[start : start + self.chunk_size]
            chunk_text = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::fixed::{position}",
                    doc_id=doc_id,
                    text=chunk_text,
                    strategy=self.name,
                    position=position,
                )
            )
            position += 1
            start += step
        return chunks


class SemanticChunker(Chunker):
    """Sentence-boundary-aware chunking: never splits mid-sentence. Packs
    consecutive sentences into a chunk until adding the next sentence would
    exceed `max_words`, then starts a new chunk. `sentence_overlap` controls
    how many trailing sentences are carried into the next chunk for
    continuity."""

    name = "semantic"

    def __init__(self, max_words: int = 120, sentence_overlap: int = 1):
        self.max_words = max_words
        self.sentence_overlap = sentence_overlap

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        sentences = split_sentences(text)
        if not sentences:
            return []

        chunks: list[Chunk] = []
        position = 0
        current: list[str] = []
        current_words = 0

        def flush() -> None:
            nonlocal position
            if not current:
                return
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::semantic::{position}",
                    doc_id=doc_id,
                    text=" ".join(current),
                    strategy=self.name,
                    position=position,
                )
            )
            position += 1

        # A single forward pass over sentences — guaranteed O(len(sentences))
        # chunks, unlike a retry/continue loop, which can spin forever when a
        # lone sentence exceeds max_words on its own (see git history: an
        # earlier version OOM'd on pathological punctuation-sparse passages
        # because the carried-over overlap kept re-forming identically and
        # never stopped overflowing).
        for sentence in sentences:
            s_words = word_count(sentence)
            if current and current_words + s_words > self.max_words:
                flush()
                overlap_sentences = current[-self.sentence_overlap :] if self.sentence_overlap else []
                current = list(overlap_sentences)
                current_words = word_count(" ".join(current))
                # Even the carried-over overlap alone doesn't leave room for
                # this sentence — drop the overlap rather than loop; a single
                # sentence must never be blocked from making progress.
                if current and current_words + s_words > self.max_words:
                    current = []
                    current_words = 0
            current.append(sentence)
            current_words += s_words

        flush()
        return chunks


def get_chunker(strategy: str, **kwargs) -> Chunker:
    if strategy == "fixed":
        return FixedSizeChunker(**kwargs)
    if strategy == "semantic":
        return SemanticChunker(**kwargs)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")
