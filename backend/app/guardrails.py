"""Rule-based guardrails — no second LLM call, just similarity thresholds
and lexical overlap.

1. Off-topic detection: if the top retrieval similarity score is below
   `off_topic_similarity_threshold`, the corpus likely has no relevant
   content for this query, so we decline before ever calling the LLM.
2. Groundedness check: after generation, verify the answer's content words
   substantially overlap with the retrieved context. Low overlap suggests
   the model drifted from the context (hallucination risk), so the answer
   is withheld rather than returned unchecked.
"""
from __future__ import annotations

import re

from app.schemas import GuardrailResult, RetrievedChunk

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "and", "or", "but", "not",
    "this", "that", "these", "those", "it", "its", "as", "by", "from", "so",
    "if", "then", "than", "there", "here", "you", "your", "i", "we", "they",
    "he", "she", "do", "does", "did", "have", "has", "had", "will", "would",
    "can", "could", "should", "may", "might", "about", "into", "up", "out",
}


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) > 2 and w.lower() not in _STOPWORDS}


def check_off_topic(top_similarity: float, threshold: float) -> bool:
    return top_similarity < threshold


def check_groundedness(answer: str, chunks: list[RetrievedChunk], threshold: float) -> tuple[bool, float]:
    """Returns (is_grounded, overlap_ratio). overlap_ratio is the fraction of
    the answer's content words that also appear somewhere in the retrieved
    context — a cheap stand-in for a claim-verification model."""
    answer_words = _content_words(answer)
    if not answer_words:
        return False, 0.0
    context_words: set[str] = set()
    for chunk in chunks:
        context_words |= _content_words(chunk.text)
    if not context_words:
        return False, 0.0
    overlap = len(answer_words & context_words) / len(answer_words)
    return overlap >= threshold, overlap


def evaluate_pre_generation(
    top_similarity: float,
    off_topic_threshold: float,
) -> GuardrailResult:
    """First guardrail pass, run BEFORE calling the LLM. If this fails we
    skip generation entirely and save the latency/cost."""
    off_topic = check_off_topic(top_similarity, off_topic_threshold)
    return GuardrailResult(
        off_topic=off_topic,
        grounded=False,  # not evaluated yet — generation hasn't run
        top_similarity=top_similarity,
        groundedness_overlap=None,
        passed=not off_topic,
        reason="top retrieval similarity below off-topic threshold" if off_topic else None,
    )


def evaluate_post_generation(
    pre: GuardrailResult,
    answer: str,
    chunks: list[RetrievedChunk],
    groundedness_threshold: float,
) -> GuardrailResult:
    """Second guardrail pass, run AFTER generation, folding in the
    groundedness check."""
    grounded, overlap = check_groundedness(answer, chunks, groundedness_threshold)
    passed = pre.passed and grounded
    reason = None
    if not pre.passed:
        reason = pre.reason
    elif not grounded:
        reason = "generated answer has insufficient lexical overlap with retrieved context"
    return GuardrailResult(
        off_topic=pre.off_topic,
        grounded=grounded,
        top_similarity=pre.top_similarity,
        groundedness_overlap=overlap,
        passed=passed,
        reason=reason,
    )
