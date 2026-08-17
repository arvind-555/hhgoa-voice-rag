import type { QueryResponse } from "@/lib/api";

export default function AnswerCard({ result }: { result: QueryResponse }) {
  return (
    <div className="card">
      <p className="label">Query {result.transcribed ? "(transcribed from voice)" : "(text)"}</p>
      <p className="query-text">{result.query}</p>

      {result.declined ? (
        <div className="declined">
          <p className="label">Declined</p>
          <p>{result.decline_reason}</p>
        </div>
      ) : (
        <div className="answer">
          <p className="label">Answer</p>
          <p>{result.answer}</p>
        </div>
      )}

      <div className="guardrails">
        <p className="label">Guardrails</p>
        <ul>
          <li>off_topic: {String(result.guardrails.off_topic)}</li>
          <li>grounded: {String(result.guardrails.grounded)}</li>
          <li>top_similarity: {result.guardrails.top_similarity.toFixed(3)}</li>
          {result.guardrails.groundedness_overlap !== null && (
            <li>groundedness_overlap: {result.guardrails.groundedness_overlap.toFixed(3)}</li>
          )}
        </ul>
      </div>

      <details>
        <summary>Retrieved chunks ({result.retrieved_chunks.length}), strategy={result.chunking_strategy}</summary>
        <ol>
          {result.retrieved_chunks.map((c) => (
            <li key={c.chunk_id}>
              <strong>{c.score.toFixed(3)}</strong> — {c.text}
            </li>
          ))}
        </ol>
      </details>
    </div>
  );
}
