"""Local embeddings (sentence-transformers) + FAISS flat index retrieval.

One FAISS index + chunk-metadata file is kept per chunking strategy
(`data/index/<strategy>.faiss`, `data/index/<strategy>.jsonl`) so the two
strategies stay fully swappable and comparable — see scripts/ingest.py and
scripts/compare_chunking.py.

Embedding and FAISS search are exposed as separate methods (not fused into
one `search()` call) so the caller (harness.py) can time them as distinct
latency stages, per the project's stage-by-stage instrumentation requirement.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.chunking import Chunk
from app.errors import IndexNotLoadedError
from app.schemas import RetrievedChunk

_model_lock = threading.Lock()
_model_cache: dict[str, SentenceTransformer] = {}


def get_embedder(model_name: str) -> SentenceTransformer:
    """Process-wide cached model load — loading is slow (~seconds), so we
    only want to pay that cost once per process, not per request."""
    with _model_lock:
        if model_name not in _model_cache:
            _model_cache[model_name] = SentenceTransformer(model_name)
        return _model_cache[model_name]


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so inner product == cosine similarity
        show_progress_bar=False,
    )
    return vectors.astype("float32")


class StrategyIndex:
    """FAISS flat inner-product index + parallel chunk metadata for one
    chunking strategy."""

    def __init__(self, strategy: str, dim: int):
        self.strategy = strategy
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("vectors/chunks length mismatch")
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if self.index.ntotal == 0:
            return []
        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector.reshape(1, -1), top_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=float(score),
                )
            )
        return results

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / f"{self.strategy}.faiss"))
        meta_path = index_dir / f"{self.strategy}.jsonl"
        with meta_path.open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(
                    json.dumps(
                        {
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "text": chunk.text,
                            "strategy": chunk.strategy,
                            "position": chunk.position,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    @classmethod
    def load(cls, strategy: str, index_dir: Path) -> "StrategyIndex":
        index_path = index_dir / f"{strategy}.faiss"
        meta_path = index_dir / f"{strategy}.jsonl"
        if not index_path.exists() or not meta_path.exists():
            raise IndexNotLoadedError(
                f"No built index found for strategy={strategy!r} in {index_dir}. "
                f"Run scripts/ingest.py first."
            )
        index = faiss.read_index(str(index_path))
        chunks: list[Chunk] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                chunks.append(
                    Chunk(
                        chunk_id=data["chunk_id"],
                        doc_id=data["doc_id"],
                        text=data["text"],
                        strategy=data["strategy"],
                        position=data["position"],
                    )
                )
        obj = cls(strategy=strategy, dim=index.d)
        obj.index = index
        obj.chunks = chunks
        return obj


class Retriever:
    """Loads all available strategy indices once and serves searches
    against whichever strategy a request asks for."""

    def __init__(self, embedding_model_name: str, index_dir: str):
        self.embedder = get_embedder(embedding_model_name)
        self.index_dir = Path(index_dir)
        self._indices: dict[str, StrategyIndex] = {}

    def available_strategies(self) -> list[str]:
        if not self.index_dir.exists():
            return []
        return sorted(p.stem for p in self.index_dir.glob("*.faiss"))

    def _get_index(self, strategy: str) -> StrategyIndex:
        if strategy not in self._indices:
            self._indices[strategy] = StrategyIndex.load(strategy, self.index_dir)
        return self._indices[strategy]

    def embed_query(self, query: str) -> np.ndarray:
        return embed_texts(self.embedder, [query])[0]

    def search(self, query_vector: np.ndarray, strategy: str, top_k: int) -> list[RetrievedChunk]:
        index = self._get_index(strategy)
        return index.search(query_vector, top_k)
