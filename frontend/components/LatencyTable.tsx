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

  const withinBudget = latency.retrieval_stage_ms !== null && latency.retrieval_stage_ms <= RETRIEVAL_BUDGET_MS;

  return (
    <div className="latency-card">
      <p className="label">Latency</p>

      <div className="stat-strip">
        <div className="stat-tile">
          <span className="stat-value">{latency.total_ms.toFixed(0)}</span>
          <span className="stat-unit">ms</span>
          <span className="stat-caption">total end-to-end</span>
        </div>
        {latency.retrieval_stage_ms !== null && (
          <div className="stat-tile">
            <span className="stat-value">{latency.retrieval_stage_ms.toFixed(0)}</span>
            <span className="stat-unit">ms</span>
            <span className="stat-caption">
              retrieval stage
              <span className={`budget-pill ${withinBudget ? "ok" : "over"}`}>
                {withinBudget ? "within 200ms" : "over 200ms"}
              </span>
            </span>
          </div>
        )}
      </div>

      <details className="latency-detail">
        <summary>Full breakdown</summary>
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
        <p className="budget-note">Only the retrieval stage is held to the task's 200ms budget — see README for why.</p>
      </details>
    </div>
  );
}
