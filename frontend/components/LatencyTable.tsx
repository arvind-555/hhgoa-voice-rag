import type { LatencyBreakdown } from "@/lib/api";

const RETRIEVAL_BUDGET_MS = 200;

export default function LatencyTable({ latency }: { latency: LatencyBreakdown }) {
  const rows: [string, number | null][] = [
    ["STT (Sarvam)", latency.stt_ms],
    ["Embedding", latency.embedding_ms],
    ["FAISS search", latency.retrieval_ms],
    ["Retrieval stage total (embedding + search)", latency.retrieval_stage_ms],
    ["Generation (Ollama)", latency.generation_ms],
    ["Guardrails", latency.guardrails_ms],
    ["Total (end-to-end)", latency.total_ms],
  ];

  return (
    <div className="card">
      <p className="label">Latency (ms)</p>
      <table>
        <tbody>
          {rows.map(([name, value]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{value === null || value === undefined ? "—" : value.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {latency.retrieval_stage_ms !== null && (
        <p className={`budget-note ${latency.retrieval_stage_ms <= RETRIEVAL_BUDGET_MS ? "ok" : "over"}`}>
          Retrieval stage vs. {RETRIEVAL_BUDGET_MS}ms budget:{" "}
          {latency.retrieval_stage_ms <= RETRIEVAL_BUDGET_MS ? "within budget" : "over budget"} (see README for why
          only this stage is held to 200ms)
        </p>
      )}
    </div>
  );
}
