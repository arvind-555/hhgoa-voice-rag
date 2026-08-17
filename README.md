# Voice RAG — HH Goa 2026 (Task 2)

Voice-enabled RAG pipeline: **Sarvam STT → local chunking/retrieval over
MSMARCO-XI → local Ollama generation → grounded, guardrailed answer**, with
stage-by-stage latency instrumentation.

Solo hackathon build. Retrieval and generation run entirely locally
(sentence-transformers + FAISS + Ollama) — the only network call in the
whole pipeline is speech-to-text via the Sarvam API.

## The 200ms latency assumption — read this first

The task brief says "full process under 200ms". Taken literally end-to-end
(STT round-trip over the network + local LLM generation) this is not
physically achievable — a hosted STT call alone typically costs several
hundred ms, and an 8B-parameter local LLM generating even a short answer on
a laptop CPU/GPU takes well over a second.

**This project assumes the 200ms budget applies to the retrieval stage
only: query embedding + FAISS search.** That's the one part of the pipeline
that's actually plausible to hold to that number, and it's the part most
directly under the RAG system's own control (as opposed to a third-party
STT API or a locally-installed LLM's decoding speed).

Concretely, `latency.retrieval_stage_ms` (= `embedding_ms + retrieval_ms`)
in every API response is the figure that should be compared against 200ms.
`stt_ms` and `generation_ms` are always reported **separately and clearly
labeled** in the same response — never folded into that number or hidden.
`scripts/benchmark.py` prints and persists P50/P70/P100 for every stage
individually, plus the combined `retrieval_stage_ms`, so real numbers (not
a cherry-picked best case) back this up.

## Architecture

```
                     ┌────────────────────────────────────────────────────┐
                     │                     FastAPI backend                 │
Mic (browser) ─blob─▶│  stt.py ──▶ retrieval.py ──▶ guardrails.py (pre)    │
                     │  (Sarvam)   (embed+FAISS)     off-topic check       │
                     │                  │                    │            │
                     │                  ▼                    ▼            │
                     │           retrieved chunks    generation.py        │
                     │                  │             (Ollama, local)     │
                     │                  └──────────────────▶│             │
                     │                                       ▼            │
                     │                          guardrails.py (post)      │
                     │                          groundedness check        │
                     └────────────────────────────────────────────────────┘
                                          │
                                          ▼
                                  Next.js frontend
                     (record → upload → answer + latency + guardrails)
```

`harness.py` is the orchestrator: it wraps each stage in `latency.py`'s
`LatencyTracker`, and applies structured, per-stage error handling (see
`errors.py`) instead of one bare try/except — STT/retrieval failures are
unrecoverable and propagate as typed errors; generation failures degrade
gracefully to a "declined" response that still includes retrieved chunks
and full latency data.

## Folder structure

```
backend/
  app/
    main.py         FastAPI app, endpoints, startup wiring, error handlers
    schemas.py       Pydantic request/response models
    stt.py           Sarvam Saaras STT client (retry + backoff)
    chunking.py      FixedSizeChunker + SemanticChunker (swappable)
    retrieval.py     sentence-transformers embedder + per-strategy FAISS index
    generation.py    Ollama client (retry + backoff) + RAG prompt template
    guardrails.py     off-topic (similarity threshold) + groundedness (overlap) checks
    harness.py       pipeline orchestration + structured error recovery
    latency.py       stage timing instrumentation
    config.py        Settings (env-driven)
    errors.py        typed PipelineError hierarchy
  data/              FAISS indices + chunk metadata (generated, gitignored)
scripts/
  ingest.py          builds FAISS indices from a sample of MSMARCO-XI
  compare_chunking.py  chunk count / avg length / retrieval accuracy per strategy
  benchmark.py       P50/P70/P100 latency across real test queries
frontend/            Next.js app — mic recorder, text fallback, results view
.env.example         copy to backend/.env
```

## Prerequisites

- Python 3.10+
- Node 18+
- [Ollama](https://ollama.com) installed and running, with the model pulled:
  ```
  ollama pull llama3.1:8b
  ```
- A Sarvam API key (free credits) — https://www.sarvam.ai

## Backend setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt

copy ..\.env.example .env       # Windows
# cp ../.env.example .env       # macOS/Linux
# then edit backend/.env and set SARVAM_API_KEY
```

Build the retrieval index (one-time; pulls a sample of MSMARCO-XI and
embeds it — takes a few minutes on CPU):

```bash
cd ..
python scripts/ingest.py --lang hi --limit 300 --strategies fixed semantic
```

Run the API:

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Check `GET http://localhost:8000/health` — it reports which chunking
strategies have a built index.

## Frontend setup

```bash
cd frontend
npm install
copy .env.local.example .env.local   # Windows; or cp on macOS/Linux
npm run dev
```

Open http://localhost:3000. Record a question with the mic, or type one in
the text fallback (bypasses STT — useful for testing retrieval/generation
in isolation). The page shows the answer (or decline reason), guardrail
results, retrieved chunks, and the full per-stage latency table.

## Chunking comparison

```bash
python scripts/compare_chunking.py --top-k 5
```

Reports, per strategy: chunk count, average chunk length (words), and
Hit@k retrieval accuracy against the sample queries pulled during ingest
(using the dataset's own `is_selected` relevance judgments as ground
truth). Writes `backend/data/chunking_comparison.json`.

## Benchmark

```bash
# Text-only (skips STT — isolates retrieval + generation latency)
python scripts/benchmark.py --mode text --repeats 5

# End-to-end including STT, once you have recorded sample audio files
python scripts/benchmark.py --mode voice --audio-dir ./test_audio --repeats 3
```

Prints and saves P50/P70/P100 per stage to `backend/data/benchmark_results_<mode>.json`.

## Guardrails

Both are rule-based — no second LLM call:

1. **Off-topic detection** — if the top FAISS similarity score is below
   `OFF_TOPIC_SIMILARITY_THRESHOLD` (default 0.30), the query is declined
   before generation ever runs (saves the Ollama call entirely).
2. **Groundedness check** — after generation, the fraction of the answer's
   content words that also appear in the retrieved context is computed. If
   it's below `GROUNDEDNESS_OVERLAP_THRESHOLD` (default 0.20), the answer
   is withheld and `declined=true` with a reason, even though generation
   succeeded.

## Error handling & retries

- Sarvam STT and Ollama generation calls are wrapped in `tenacity` retry
  with exponential backoff (transient errors: timeouts, connection errors,
  429/5xx). Client errors (bad audio, bad API key, model not found) fail
  fast without retrying.
- Errors are typed (`STTError`, `RetrievalError`, `GenerationError`, ... in
  `errors.py`), each carrying a `stage` and machine-readable `code`, mapped
  to structured JSON error responses (not bare 500s) by a FastAPI exception
  handler in `main.py`.
- A generation failure doesn't 500 the whole request — the harness returns
  a normal response with `declined=true`, the retrieved chunks, and full
  latency data, since retrieval already succeeded and that's still useful.

## Deployment (deferred)

- **Frontend:** Vercel — set `NEXT_PUBLIC_API_BASE_URL` to the deployed
  backend URL.
- **Backend:** Railway or Render, paid tier (avoids cold starts, since
  Ollama + sentence-transformers need to stay warm in memory). Ollama must
  either run as a sidecar on the same host or be reachable at
  `OLLAMA_BASE_URL` — not yet wired up; local-only for now.
