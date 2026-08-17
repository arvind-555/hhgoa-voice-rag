"""Run repeated test queries against the running backend and report
P50/P70/P100 latency per pipeline stage.

Two modes:
  --mode text   (default) hits POST /api/query with text queries, so STT
                is skipped entirely — use this to characterize the
                retrieval/generation stages in isolation.
  --mode voice  hits POST /api/voice-query with .wav/.mp3/etc files from
                --audio-dir, so STT latency is included too. Use this for
                the real end-to-end numbers once you have recorded samples.

The 200ms latency requirement in the task brief is interpreted as applying
ONLY to `retrieval_stage_ms` (query embedding + FAISS search) — see
README.md for the full rationale. STT and generation latency are reported
as clearly separate figures, never folded into that number.

Usage:
    python scripts/benchmark.py --mode text --repeats 5
    python scripts/benchmark.py --mode voice --audio-dir ./test_audio --repeats 3
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
DATA_DIR = BACKEND_DIR / "data"

DEFAULT_QUERIES = [
    "What is the capital city mentioned in the passage?",
    "How does the process work?",
    "What are the main causes described?",
    "Who is responsible for this according to the context?",
    "What is the recommended solution?",
]

STAGES = ["stt_ms", "embedding_ms", "retrieval_ms", "retrieval_stage_ms", "generation_ms", "guardrails_ms", "total_ms"]


def load_text_queries(num_queries: int = 20) -> list[str]:
    sample_path = DATA_DIR / "sample_queries.jsonl"
    if sample_path.exists():
        queries = []
        with sample_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    queries.append(json.loads(line)["query"])
        if queries:
            return queries[:num_queries]
    return DEFAULT_QUERIES[:num_queries]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def run_text_mode(base_url: str, strategy: str, top_k: int, repeats: int, num_queries: int) -> list[dict]:
    queries = load_text_queries(num_queries)
    records = []
    with httpx.Client(timeout=120.0) as client:
        for query in queries:
            for i in range(repeats):
                t0 = time.perf_counter()
                resp = client.post(
                    f"{base_url}/api/query",
                    json={"query": query, "chunking_strategy": strategy, "top_k": top_k},
                )
                wall_ms = (time.perf_counter() - t0) * 1000
                if resp.status_code != 200:
                    print(f"  [warn] query={query!r} run={i} -> HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                body = resp.json()
                latency = body["latency"]
                latency["wall_clock_ms"] = round(wall_ms, 2)
                latency["query"] = query
                latency["declined"] = body["declined"]
                latency["decline_reason"] = body["decline_reason"]
                latency["answer"] = body["answer"]
                records.append(latency)
                print(f"  {query[:50]!r:52} run={i} total={latency['total_ms']:.1f}ms retrieval_stage={latency.get('retrieval_stage_ms')}ms declined={body['declined']}")
    return records


def run_voice_mode(base_url: str, audio_dir: str, strategy: str, top_k: int, repeats: int) -> list[dict]:
    audio_files = sorted(Path(audio_dir).glob("*"))
    audio_files = [p for p in audio_files if p.is_file()]
    if not audio_files:
        raise SystemExit(f"No audio files found in {audio_dir}")

    records = []
    with httpx.Client(timeout=120.0) as client:
        for path in audio_files:
            for i in range(repeats):
                t0 = time.perf_counter()
                with path.open("rb") as f:
                    resp = client.post(
                        f"{base_url}/api/voice-query",
                        files={"file": (path.name, f, "application/octet-stream")},
                        data={"chunking_strategy": strategy, "top_k": str(top_k)},
                    )
                wall_ms = (time.perf_counter() - t0) * 1000
                if resp.status_code != 200:
                    print(f"  [warn] file={path.name} run={i} -> HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                body = resp.json()
                latency = body["latency"]
                latency["wall_clock_ms"] = round(wall_ms, 2)
                latency["query"] = path.name
                latency["transcript"] = body["query"]
                latency["declined"] = body["declined"]
                latency["decline_reason"] = body["decline_reason"]
                latency["answer"] = body["answer"]
                records.append(latency)
                print(
                    f"  {path.name:30} run={i} total={latency['total_ms']:.1f}ms stt={latency.get('stt_ms')}ms "
                    f"declined={body['declined']} transcript={body['query']!r}"
                )
    return records


def summarize(records: list[dict]) -> dict:
    summary = {}
    for stage in STAGES:
        values = [r[stage] for r in records if r.get(stage) is not None]
        if not values:
            continue
        summary[stage] = {
            "p50": round(percentile(values, 50), 2),
            "p70": round(percentile(values, 70), 2),
            "p100": round(percentile(values, 100), 2),
            "mean": round(statistics.mean(values), 2),
            "n": len(values),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["text", "voice"], default="text")
    parser.add_argument("--audio-dir", default="./test_audio")
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default="semantic")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--num-queries", type=int, default=20, help="text mode only: cap on distinct queries (each run `--repeats` times)"
    )
    args = parser.parse_args()

    print(f"Benchmarking {args.base_url} in {args.mode!r} mode, strategy={args.strategy!r}, repeats={args.repeats}\n")

    if args.mode == "text":
        records = run_text_mode(args.base_url, args.strategy, args.top_k, args.repeats, args.num_queries)
    else:
        records = run_voice_mode(args.base_url, args.audio_dir, args.strategy, args.top_k, args.repeats)

    if not records:
        raise SystemExit("No successful requests recorded — check the backend is running and indexed.")

    summary = summarize(records)

    print("\n=== Latency summary (ms) ===")
    print(f"{'stage':<20} {'P50':>10} {'P70':>10} {'P100':>10} {'mean':>10} {'n':>5}")
    for stage, s in summary.items():
        print(f"{stage:<20} {s['p50']:>10} {s['p70']:>10} {s['p100']:>10} {s['mean']:>10} {s['n']:>5}")

    print(
        "\nNOTE: the task's '<200ms' requirement applies ONLY to 'retrieval_stage_ms' "
        "(query embedding + FAISS search) per the assumption documented in README.md. "
        "'stt_ms' and 'generation_ms' are separate, real-world figures — not part of that budget."
    )

    out_path = DATA_DIR / f"benchmark_results_{args.mode}.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"records": records, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
