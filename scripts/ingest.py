"""Build FAISS indices (one per chunking strategy) from a sample of the
ai4bharat/MSMARCO-XI dataset.

Loading note: the dataset ships as one giant single-row-group parquet file
PER LANGUAGE (e.g. train/hintrain.parquet is ~3.7GB / 778k rows in ONE
parquet row group). `datasets.load_dataset(..., streaming=True)` tries to
materialize that entire row group as one Arrow batch and reliably OOMs even
on a machine with plenty of RAM free (confirmed: ArrowMemoryError on a
1.3GB realloc). So instead of the `datasets` library, this script downloads
one language's *validation* parquet file directly (~450-490MB, still one
row group but small enough to decode in full) via `huggingface_hub`, then
reads only the columns we need with pyarrow and takes the first `--limit`
rows locally. The download is cached by huggingface_hub, so repeat runs
with a different --limit don't re-download.

Usage:
    python scripts/ingest.py --lang hi --limit 300 --strategies fixed semantic

Outputs, under backend/data/:
    index/<strategy>.faiss        - FAISS IndexFlatIP
    index/<strategy>.jsonl        - parallel chunk metadata
    sample_queries.jsonl          - queries + which doc_ids are relevant
                                     (from the dataset's own is_selected flags),
                                     used by scripts/compare_chunking.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.chunking import get_chunker  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.retrieval import StrategyIndex, embed_texts, get_embedder  # noqa: E402

DATA_DIR = BACKEND_DIR / "data"

REPO_ID = "ai4bharat/MSMARCO-XI"

# MSMARCO-XI language config -> parquet filename prefix (see the repo's
# train/*.parquet and validation/*.parquet file listing).
LANG_PREFIX = {
    "as": "asm", "bn": "ben", "gu": "guj", "hi": "hin", "kn": "kan",
    "ml": "mal", "mr": "mar", "ne": "nep", "or": "ori", "pa": "pan",
    "sa": "san", "ta": "tam", "te": "tel", "ur": "urd",
}

NEEDED_COLUMNS = ["query_id", "Eng_Query", "query", "passages"]


def download_split_rows(lang: str, split: str, limit: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    prefix = LANG_PREFIX.get(lang, lang)
    suffix = "train" if split == "train" else "val"
    filename = f"{split}/{prefix}{suffix}.parquet"

    print(f"Downloading {filename} from {REPO_ID} (cached after first run)...")
    local_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=filename)
    print(f"Downloaded to {local_path}")

    pf = pq.ParquetFile(local_path)
    print(f"Reading first {limit} of {pf.metadata.num_rows} rows (columns={NEEDED_COLUMNS})...")
    batch = next(pf.iter_batches(batch_size=limit, columns=NEEDED_COLUMNS))
    return batch.to_pylist()


def extract_documents(row: dict, use_english: bool) -> list[tuple[str, str]]:
    """Returns list of (doc_id, text) for the passages in one dataset row.
    With use_english=False (default), prefers Translated_passages and falls
    back to English_passages if the translated field is missing/empty for
    this row. With use_english=True, always uses English_passages — this
    keeps the corpus aligned with the English-centric MiniLM embedding
    model and makes voice smoke-testing with an English TTS/STT round trip
    coherent (translated-language audio would need a matching TTS voice)."""
    passages = row.get("passages") or {}
    translated = passages.get("Translated_passages") or []
    english = passages.get("English_passages") or []
    query_id = row.get("query_id", row.get("Eng_Query", "row"))

    if use_english:
        texts = english
    else:
        texts = translated if any(t and t.strip() for t in translated) else english
    docs = []
    for i, text in enumerate(texts):
        if not text or not text.strip():
            continue
        docs.append((f"{query_id}::p{i}", text.strip()))
    return docs


def selected_doc_ids(row: dict) -> list[str]:
    passages = row.get("passages") or {}
    is_selected = passages.get("is_selected") or []
    query_id = row.get("query_id", row.get("Eng_Query", "row"))
    return [f"{query_id}::p{i}" for i, sel in enumerate(is_selected) if int(sel) == 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="hi", help="MSMARCO-XI language config, e.g. hi, ta, bn")
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation"],
        help="validation files are ~450-490MB; train files are ~3.7GB and OOM on load, avoid unless necessary",
    )
    parser.add_argument("--limit", type=int, default=300, help="number of dataset rows to pull")
    parser.add_argument("--strategies", nargs="+", default=["fixed", "semantic"])
    parser.add_argument("--fixed-chunk-size", type=int, default=120)
    parser.add_argument("--fixed-overlap", type=int, default=20)
    parser.add_argument("--semantic-max-words", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--use-english",
        action="store_true",
        help="Force English_passages/Eng_Query instead of the translated fields "
        "(recommended for voice smoke-testing with an English STT/TTS round trip).",
    )
    args = parser.parse_args()

    settings = get_settings()

    rows = download_split_rows(args.lang, args.split, args.limit)
    print(f"Pulled {len(rows)} rows.")

    documents: list[tuple[str, str]] = []
    sample_queries: list[dict] = []
    seen_doc_ids: set[str] = set()

    for row in rows:
        docs = extract_documents(row, args.use_english)
        for doc_id, text in docs:
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            documents.append((doc_id, text))

        query = row.get("Eng_Query") if args.use_english else (row.get("query") or row.get("Eng_Query"))
        rel_ids = selected_doc_ids(row)
        if query and rel_ids:
            sample_queries.append({"query": query, "relevant_doc_ids": rel_ids})

    print(f"Extracted {len(documents)} unique passages, {len(sample_queries)} sample queries.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "sample_queries.jsonl").open("w", encoding="utf-8") as f:
        for sq in sample_queries:
            f.write(json.dumps(sq, ensure_ascii=False) + "\n")

    embedder = get_embedder(settings.embedding_model_name)
    dim = embedder.get_sentence_embedding_dimension()

    index_dir = Path(settings.index_dir)

    for strategy in args.strategies:
        print(f"\n=== Building '{strategy}' index ===")
        if strategy == "fixed":
            chunker = get_chunker("fixed", chunk_size=args.fixed_chunk_size, overlap=args.fixed_overlap)
        else:
            chunker = get_chunker("semantic", max_words=args.semantic_max_words)

        all_chunks = []
        for doc_id, text in documents:
            all_chunks.extend(chunker.chunk(text, doc_id))
        print(f"{len(all_chunks)} chunks from {len(documents)} documents.")

        if not all_chunks:
            print(f"No chunks produced for strategy={strategy!r}, skipping.")
            continue

        strategy_index = StrategyIndex(strategy=strategy, dim=dim)
        for start in range(0, len(all_chunks), args.batch_size):
            batch = all_chunks[start : start + args.batch_size]
            vectors = embed_texts(embedder, [c.text for c in batch])
            strategy_index.add(vectors, batch)
            print(f"  embedded {min(start + args.batch_size, len(all_chunks))}/{len(all_chunks)}", end="\r")

        strategy_index.save(index_dir)
        print(f"\nSaved index/{strategy}.faiss + index/{strategy}.jsonl ({len(all_chunks)} chunks).")

    print("\nDone. Start the backend with: uvicorn app.main:app --reload (from backend/)")


if __name__ == "__main__":
    main()
