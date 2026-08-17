"""Compare top-1 retrieval similarity scores for known on-topic queries
(pulled from the dataset's own sample_queries.jsonl) vs a fixed set of
clearly off-topic queries, to sanity-check (and help tune)
OFF_TOPIC_SIMILARITY_THRESHOLD in backend/app/config.py.

Usage:
    python scripts/analyze_guardrail_threshold.py --strategy semantic
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.retrieval import StrategyIndex, embed_texts, get_embedder  # noqa: E402

DATA_DIR = BACKEND_DIR / "data"

# Deliberately diverse, none of it should overlap with MSMARCO passage
# content (general trivia/recipes/tech/geography/procedural knowledge).
OFF_TOPIC_QUERIES = [
    "What is the best topping combination for a pepperoni pizza?",
    "How do I change a flat tire on my car?",
    "What's the weather like in Reykjavik in December?",
    "Recommend a good workout routine for building arm strength.",
    "What is the capital of New Zealand?",
    "How do I reset my Wi-Fi router?",
    "What's a good name for a pet golden retriever?",
    "Explain how to fold a paper airplane.",
    "What are the rules of cricket LBW dismissal?",
    "How long does it take to boil an egg?",
    "What's the difference between a violin and a viola?",
    "Give me a recipe for chocolate chip cookies.",
]


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "min": round(min(values), 3),
        "p25": round(percentile(values, 25), 3),
        "median": round(percentile(values, 50), 3),
        "p75": round(percentile(values, 75), 3),
        "max": round(max(values), 3),
        "mean": round(statistics.mean(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def ascii_hist(values: list[float], bins: int = 10, width: int = 40) -> str:
    lo, hi = 0.0, 1.0
    bucket_size = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(int((v - lo) / bucket_size), bins - 1)
        counts[idx] += 1
    max_count = max(counts) or 1
    lines = []
    for i, c in enumerate(counts):
        lo_b = lo + i * bucket_size
        hi_b = lo_b + bucket_size
        bar = "#" * round((c / max_count) * width)
        lines.append(f"  {lo_b:.2f}-{hi_b:.2f} | {bar} ({c})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default="semantic", choices=["fixed", "semantic"])
    parser.add_argument("--max-on-topic", type=int, default=100)
    args = parser.parse_args()

    settings = get_settings()
    index_dir = Path(settings.index_dir)
    index = StrategyIndex.load(args.strategy, index_dir)
    embedder = get_embedder(settings.embedding_model_name)

    sample_path = DATA_DIR / "sample_queries.jsonl"
    if not sample_path.exists():
        raise SystemExit(f"{sample_path} not found — run scripts/ingest.py first.")
    on_topic_queries = []
    with sample_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                on_topic_queries.append(json.loads(line)["query"])
    on_topic_queries = on_topic_queries[: args.max_on_topic]

    def top1_scores(queries: list[str]) -> list[float]:
        scores = []
        for q in queries:
            vector = embed_texts(embedder, [q])[0]
            results = index.search(vector, top_k=1)
            scores.append(results[0].score if results else 0.0)
        return scores

    print(f"Index: {args.strategy!r} ({index.index.ntotal} chunks)")
    print(f"On-topic queries: {len(on_topic_queries)} (from sample_queries.jsonl)")
    print(f"Off-topic queries: {len(OFF_TOPIC_QUERIES)} (hardcoded, diverse, out-of-corpus)\n")

    on_topic_scores = top1_scores(on_topic_queries)
    off_topic_scores = top1_scores(OFF_TOPIC_QUERIES)

    on_stats = stats(on_topic_scores)
    off_stats = stats(off_topic_scores)

    print("=== Top-1 similarity score distribution ===")
    header = f"{'':10} {'n':>4} {'min':>7} {'p25':>7} {'median':>7} {'p75':>7} {'max':>7} {'mean':>7} {'stdev':>7}"
    print(header)
    for label, s in [("on-topic", on_stats), ("off-topic", off_stats)]:
        print(
            f"{label:10} {s['n']:>4} {s['min']:>7} {s['p25']:>7} {s['median']:>7} "
            f"{s['p75']:>7} {s['max']:>7} {s['mean']:>7} {s['stdev']:>7}"
        )

    print("\nOn-topic histogram (0.0-1.0):")
    print(ascii_hist(on_topic_scores))
    print("\nOff-topic histogram (0.0-1.0):")
    print(ascii_hist(off_topic_scores))

    overlap = off_stats["max"] > on_stats["min"]
    current_threshold = settings.off_topic_similarity_threshold
    print(f"\nCurrent OFF_TOPIC_SIMILARITY_THRESHOLD = {current_threshold}")
    if overlap:
        print(
            f"WARNING: off-topic max ({off_stats['max']}) > on-topic min ({on_stats['min']}) "
            f"— the two distributions overlap, no single threshold perfectly separates them."
        )
    else:
        midpoint = round((off_stats["max"] + on_stats["min"]) / 2, 3)
        print(
            f"Distributions are cleanly separated. off-topic max={off_stats['max']}, "
            f"on-topic min={on_stats['min']} — a threshold around {midpoint} would perfectly separate "
            f"this sample (current threshold {current_threshold} "
            f"{'is inside this safe range' if off_stats['max'] < current_threshold < on_stats['min'] else 'is OUTSIDE this safe range — consider adjusting'})."
        )

    out_path = DATA_DIR / "guardrail_threshold_analysis.json"
    out_path.write_text(
        json.dumps(
            {
                "strategy": args.strategy,
                "on_topic": {"stats": on_stats, "scores": on_topic_scores, "queries": on_topic_queries},
                "off_topic": {"stats": off_stats, "scores": off_topic_scores, "queries": OFF_TOPIC_QUERIES},
                "current_threshold": current_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
