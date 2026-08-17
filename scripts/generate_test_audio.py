"""Generate a handful of test_audio/*.wav files via offline TTS (pyttsx3 /
Windows SAPI5), for smoke-testing the voice pipeline without needing a
microphone or spending STT credits on ad-hoc manual recording.

Not part of the production pipeline — a dev-only helper. Requires
`pip install pyttsx3` (Windows: also uses the built-in SAPI5 voices, no
extra install needed there).

Usage:
    python scripts/generate_test_audio.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
OUT_DIR = ROOT / "test_audio"

# One clearly off-topic question — nothing in the MSMARCO passage corpus
# should be relevant to this, so it should trip the off-topic guardrail.
OFF_TOPIC_QUESTION = "What is the best topping combination for a pepperoni pizza?"


def load_on_topic_questions(n: int = 2) -> list[str]:
    sample_path = BACKEND_DIR / "data" / "sample_queries.jsonl"
    if not sample_path.exists():
        raise SystemExit(f"{sample_path} not found — run scripts/ingest.py first.")
    questions = []
    with sample_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)["query"]
            if q and q.strip() and len(q.split()) <= 25:
                questions.append(q.strip())
            if len(questions) >= n:
                break
    if len(questions) < n:
        raise SystemExit(f"Only found {len(questions)} usable on-topic questions in {sample_path}.")
    return questions


def main() -> None:
    import pyttsx3

    on_topic = load_on_topic_questions(2)
    items = [(f"on_topic_{i + 1}", q) for i, q in enumerate(on_topic)]
    items.append(("off_topic_1", OFF_TOPIC_QUESTION))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)

    for name, text in items:
        out_path = OUT_DIR / f"{name}.wav"
        print(f"Synthesizing {out_path.name}: {text!r}")
        engine.save_to_file(text, str(out_path))
    engine.runAndWait()

    print(f"\nWrote {len(items)} files to {OUT_DIR}")
    for name, text in items:
        print(f"  {name}.wav -> {text!r}")


if __name__ == "__main__":
    main()
