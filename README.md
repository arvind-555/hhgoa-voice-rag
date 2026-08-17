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
  ollama pull llama3.2:3b
  ```
  (Optionally also `ollama pull llama3.1:8b` for the fallback option — see
  "Model choice" below.)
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

## Model choice: llama3.2:3b (default) vs llama3.1:8b (fallback)

Dev hardware for this build is a laptop with a 4GB-VRAM GTX 1650. That
matters for local generation speed:

- **llama3.1:8b** needs ~4.9GB just for weights, which doesn't fit in the
  ~3.2GB actually free on this GPU (Windows/display already claims some).
  Ollama auto-splits the model — confirmed via `ollama ps` and the server
  log (`load_tensors: offloaded 13/33 layers to GPU`) — leaving it at a
  **58%/42% CPU/GPU** split. This is Ollama doing the best it can, not a
  driver or config bug; no amount of context-window tuning closes a 1.7GB
  shortfall in raw weight size.
- **llama3.2:3b** needs only ~2GB, and at `OLLAMA_NUM_CTX=2048` it fits
  **entirely** on GPU — confirmed **100% GPU**, 29/29 layers offloaded, via
  the same two checks. Generation latency is roughly **2x faster** as a
  result (see benchmark numbers below).

Answer quality/groundedness was spot-checked head-to-head on several
on-topic queries (same retrieved context, both models) before switching the
default — both produced correct, grounded answers; 3b's phrasing runs
slightly more verbose but not materially worse.

**To fall back to llama3.1:8b:** set `OLLAMA_MODEL=llama3.1:8b` in
`backend/.env` and leave `OLLAMA_NUM_CTX` unset (raising or clearing it
doesn't help 8b fit fully on GPU regardless — there's no VRAM benefit to
constraining its context, only a capability trade-off). The code path is
identical either way; nothing else changes.

## Benchmark

```bash
# Text-only (skips STT — isolates retrieval + generation latency)
python scripts/benchmark.py --mode text --repeats 5

# End-to-end including STT, once you have recorded sample audio files
python scripts/benchmark.py --mode voice --audio-dir ./test_audio --repeats 5
```

Prints and saves P50/P70/P100 per stage to `backend/data/benchmark_results_<mode>.json`.

**Final numbers for submission** (llama3.2:3b, 100% GPU, semantic chunking
strategy, 2000-row corpus / 20,165 chunks, 15 real voice samples — 3 test
files × 5 repeats, real Sarvam STT calls):

| Stage | P50 | P70 | P100 | mean |
|---|---|---|---|---|
| STT (Sarvam) | 690ms | 809ms | 1824ms | 846ms |
| **Retrieval stage** (embed + FAISS) | **11.0ms** | **13.5ms** | 825ms* | 66ms |
| Generation (Ollama, llama3.2:3b, 100% GPU) | 3280ms | 3347ms | 9961ms* | 3942ms |
| Total end-to-end | 4012ms | 4447ms | 12215ms* | 4854ms |

\* All three P100 values come from the *same single request* — the first
call of the run, which paid a one-time cold-start cost (the freshly-rebuilt
semantic FAISS index had to be lazy-loaded from disk for its first-ever
search in this process, concurrently with Ollama re-warming the model).
The other 14/15 requests were fast and consistent — **P50/P70 are the
steady-state numbers**; P100 here reflects real cold-start behavior, not
noise, and is worth knowing for a live demo (consider a warm-up request
before recording).

**Retrieval stage vs. the 200ms budget: P50 11.0ms — ~18x under budget.**
Full raw data: `backend/data/benchmark_results_voice.json`.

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
