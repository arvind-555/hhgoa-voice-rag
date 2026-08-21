// Types mirror backend/app/schemas.py — keep in sync manually (no shared
// codegen for a hackathon-scale project).

export type ChunkingStrategy = "fixed" | "semantic";

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  text: string;
  score: number;
}

export interface LatencyBreakdown {
  stt_ms: number | null;
  embedding_ms: number | null;
  retrieval_ms: number | null;
  generation_ms: number | null;
  guardrails_ms: number | null;
  total_ms: number;
  retrieval_stage_ms: number | null; // embedding + FAISS search — the only figure comparable to the task's "200ms" requirement
}

export interface GuardrailResult {
  off_topic: boolean;
  grounded: boolean;
  top_similarity: number;
  groundedness_overlap: number | null;
  passed: boolean;
  reason: string | null;
}

export interface QueryResponse {
  query: string;
  transcribed: boolean;
  answer: string | null;
  declined: boolean;
  decline_reason: string | null;
  chunking_strategy: ChunkingStrategy;
  retrieved_chunks: RetrievedChunk[];
  guardrails: GuardrailResult;
  latency: LatencyBreakdown;
}

export interface ApiError {
  error: string;
  stage: string;
  detail: string;
}

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

// Bypasses ngrok's free-tier interstitial warning page, which otherwise
// intercepts the first request per browser and returns HTML instead of
// JSON when the backend is exposed via an ngrok tunnel. Harmless no-op
// against a plain localhost backend or any other host.
const NGROK_SKIP_HEADER = { "ngrok-skip-browser-warning": "true" };

async function handleResponse(res: Response): Promise<QueryResponse> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as ApiError;
      detail = body.detail || detail;
    } catch {
      // response body wasn't JSON — fall back to statusText
    }
    throw new Error(`Request failed (HTTP ${res.status}): ${detail}`);
  }
  return (await res.json()) as QueryResponse;
}

export async function queryText(
  query: string,
  chunkingStrategy: ChunkingStrategy,
  topK: number
): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE_URL}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...NGROK_SKIP_HEADER },
    body: JSON.stringify({ query, chunking_strategy: chunkingStrategy, top_k: topK }),
  });
  return handleResponse(res);
}

export async function queryVoice(
  audioBlob: Blob,
  chunkingStrategy: ChunkingStrategy,
  topK: number
): Promise<QueryResponse> {
  const form = new FormData();
  form.append("file", audioBlob, "recording.webm");
  form.append("chunking_strategy", chunkingStrategy);
  form.append("top_k", String(topK));

  const res = await fetch(`${API_BASE_URL}/api/voice-query`, {
    method: "POST",
    headers: NGROK_SKIP_HEADER,
    body: form,
  });
  return handleResponse(res);
}
