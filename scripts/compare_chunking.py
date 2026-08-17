"""Compare the fixed-size vs. semantic chunking strategies on:
  - chunk count
  - average chunk length (words)
  - retrieval accuracy (Hit@k) on the sample queries pulled by ingest.py,
    using the dataset's own is_selected relevance judgments as ground truth

Run scripts/ingest.py first to build both indices and sample_queries.jsonl.

Usage:
    python scripts/compare_chunking.py --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.chunking import word_count  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.retrieval import StrategyIndex, embed_texts, get_embedder  # noqa: E402

DATA_DIR = BACKEND_DIR / "data"


def load_sample_queries() -> list[dict]:
    path = DATA_DIR / "sample_queries.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found — run scripts/ingest.py first.")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_strategy(strategy: str, index_dir: Path, embedder, queries: list[dict], top_k: int) -> dict:
    index = StrategyIndex.load(strategy, index_dir)

    chunk_lengths = [word_count(c.text) for c in index.chunks]
    avg_length = sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0.0

    hits = 0
    evaluated = 0
    for q in queries:
        relevant = set(q["relevant_doc_ids"])
        if not relevant:
            continue
        evaluated += 1
        vector = embed_texts(embedder, [q["query"]])[0]
        results = index.search(vector, top_k)
        retrieved_doc_ids = {r.doc_id for r in results}
        if retrieved_doc_ids & relevant:
            hits += 1

    hit_rate = hits / evaluated if evaluated else 0.0
    return {
        "strategy": strategy,
        "chunk_count": len(index.chunks),
        "avg_chunk_length_words": round(avg_length, 1),
        "queries_evaluated": evaluated,
        "hit_at_k": round(hit_rate, 3),
        "top_k": top_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategies", nargs="+", default=["fixed", "semantic"])
    args = parser.parse_args()

    settings = get_settings()
    index_dir = Path(settings.index_dir)
    embedder = get_embedder(settings.embedding_model_name)
    queries = load_sample_queries()
    print(f"Loaded {len(queries)} sample queries with relevance judgments.\n")

    results = []
    for strategy in args.strategies:
        try:
            results.append(evaluate_strategy(strategy, index_dir, embedder, queries, args.top_k))
        except Exception as exc:  # noqa: BLE001 - report and continue to the next strategy
            print(f"Skipping strategy={strategy!r}: {exc}")

    header = f"{'strategy':<10} {'chunks':>8} {'avg_len(words)':>16} {'queries':>9} {'hit@' + str(args.top_k):>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['strategy']:<10} {r['chunk_count']:>8} {r['avg_chunk_length_words']:>16} "
            f"{r['queries_evaluated']:>9} {r['hit_at_k']:>8}"
        )

    out_path = DATA_DIR / "chunking_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
