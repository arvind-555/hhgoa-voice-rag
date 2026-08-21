import type { QueryResponse } from "@/lib/api";

export default function AnswerCard({ result }: { result: QueryResponse }) {
  const { guardrails } = result;
  const guardrailsPassed = !guardrails.off_topic && guardrails.grounded;

  return (
    <article className="answer-card">
      <p className="label">
        <span
          className={`guardrail-dot ${guardrailsPassed ? "guardrail-dot-ok" : "guardrail-dot-warn"}`}
          aria-hidden="true"
        />
        Query {result.transcribed ? "· transcribed from voice" : "· typed"}
      </p>
      <p className="query-text">{result.query}</p>

      {result.declined ? (
        <div className="answer-block declined">
          <p className="label">Declined</p>
          <p className="answer-text">{result.decline_reason}</p>
        </div>
      ) : (
        <div className="answer-block">
          <p className="label">Answer</p>
          <p className="answer-text">{result.answer}</p>
        </div>
      )}

      <div className="guardrail-chips">
        <span className={`chip ${guardrails.off_topic ? "chip-warn" : "chip-ok"}`}>
          {guardrails.off_topic ? "Off-topic" : "On-topic"}
        </span>
        <span className={`chip ${guardrails.grounded ? "chip-ok" : "chip-warn"}`}>
          {guardrails.grounded ? "Grounded" : "Ungrounded"}
        </span>
        <span className="chip chip-neutral">
          similarity <span className="chip-value">{guardrails.top_similarity.toFixed(3)}</span>
        </span>
        {guardrails.groundedness_overlap !== null && (
          <span className="chip chip-neutral">
            overlap <span className="chip-value">{guardrails.groundedness_overlap.toFixed(3)}</span>
          </span>
        )}
      </div>

      <details className="chunks-detail">
        <summary>
          Retrieved chunks <span className="chip-value">{result.retrieved_chunks.length}</span>
          <span className="strategy-tag">{result.chunking_strategy}</span>
        </summary>
        <ol className="chunk-list">
          {result.retrieved_chunks.map((c, i) => (
            <li key={c.chunk_id} className="chunk-row">
              <span className="chunk-rank">{i + 1}</span>
              <span className="chunk-score">{c.score.toFixed(3)}</span>
              <span className="chunk-text">{c.text}</span>
            </li>
          ))}
        </ol>
      </details>
    </article>
  );
}
