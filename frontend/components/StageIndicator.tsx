export type Stage = "idle" | "recording" | "transcribing" | "retrieving" | "generating" | "done";

const STAGE_COPY: Partial<Record<Stage, string>> = {
  recording: "Listening…",
  transcribing: "Transcribing your question…",
  retrieving: "Searching knowledge base…",
  generating: "Generating answer…",
};

function StageIcon({ stage }: { stage: Stage }) {
  if (stage === "recording" || stage === "transcribing") {
    return (
      <span className="stage-waveform" aria-hidden="true">
        <span />
        <span />
        <span />
        <span />
        <span />
      </span>
    );
  }
  if (stage === "retrieving") {
    return (
      <svg className="stage-scan-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <circle cx="10.5" cy="10.5" r="6.5" stroke="currentColor" strokeWidth="1.8" />
        <path d="M20 20l-4.35-4.35" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  }
  return (
    <span className="stage-typing-dots" aria-hidden="true">
      <span />
      <span />
      <span />
    </span>
  );
}

export default function StageIndicator({ stage }: { stage: Stage }) {
  const label = STAGE_COPY[stage];
  if (!label) return null;

  return (
    <div className={`stage-indicator stage-${stage}`} role="status" aria-live="polite">
      <StageIcon stage={stage} />
      <span className="stage-label">{label}</span>
    </div>
  );
}
