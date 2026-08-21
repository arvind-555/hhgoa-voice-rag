import type { Stage } from "./StageIndicator";

export type Flow = "voice" | "text";

const VOICE_STEPS: { stage: Stage; label: string }[] = [
  { stage: "recording", label: "Recording" },
  { stage: "transcribing", label: "Transcribing" },
  { stage: "retrieving", label: "Retrieving" },
  { stage: "generating", label: "Generating" },
  { stage: "done", label: "Done" },
];

const TEXT_STEPS: { stage: Stage; label: string }[] = [
  { stage: "retrieving", label: "Retrieving" },
  { stage: "generating", label: "Generating" },
  { stage: "done", label: "Done" },
];

export default function StageChecklist({ stage, flow }: { stage: Stage; flow: Flow | null }) {
  if (stage === "idle" || !flow) return null;

  const steps = flow === "voice" ? VOICE_STEPS : TEXT_STEPS;
  const currentIndex = steps.findIndex((s) => s.stage === stage);
  const completeIndex = stage === "done" ? steps.length - 1 : currentIndex - 1;

  return (
    <ul className="stage-checklist">
      {steps.map((step, i) => {
        const complete = i <= completeIndex;
        const active = i === currentIndex && !complete;
        return (
          <li
            key={step.stage}
            className={`stage-checklist-item ${complete ? "complete" : ""} ${active ? "active" : ""}`}
          >
            <span className="stage-checklist-mark" aria-hidden="true">
              {complete ? "✓" : ""}
            </span>
            <span className="stage-checklist-label">{step.label}</span>
          </li>
        );
      })}
    </ul>
  );
}
