"use client";

import { useRef, useState } from "react";
import Recorder from "@/components/Recorder";
import AnswerCard from "@/components/AnswerCard";
import LatencyTable from "@/components/LatencyTable";
import StageIndicator, { type Stage } from "@/components/StageIndicator";
import StageChecklist, { type Flow } from "@/components/StageChecklist";
import { queryText, queryVoice, type ChunkingStrategy, type QueryResponse } from "@/lib/api";
import { playCompletionChime } from "@/lib/sound";

export default function Home() {
  const [strategy, setStrategy] = useState<ChunkingStrategy>("semantic");
  const [topK, setTopK] = useState(5);
  const [textInput, setTextInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [resultVersion, setResultVersion] = useState(0);
  const [stage, setStage] = useState<Stage>("idle");
  const [flow, setFlow] = useState<Flow | null>(null);
  const stageTimers = useRef<ReturnType<typeof setTimeout>[]>([]);

  // Neither backend endpoint streams progress (single blocking fetch), so
  // "transcribing"/"retrieving" are shown for short fixed estimates that
  // mirror the pipeline's real order, not real sub-timings. "generating"
  // is real — it just means the fetch is still in flight. Any pending
  // timer is cancelled the moment the real response lands.
  function clearStageTimers() {
    stageTimers.current.forEach(clearTimeout);
    stageTimers.current = [];
  }

  async function handleVoice(blob: Blob) {
    setLoading(true);
    setError(null);
    setStage("transcribing");
    stageTimers.current.push(setTimeout(() => setStage("retrieving"), 900));
    stageTimers.current.push(setTimeout(() => setStage("generating"), 1200));
    try {
      const res = await queryVoice(blob, strategy, topK);
      clearStageTimers();
      setStage("done");
      setResult(res);
      setResultVersion((v) => v + 1);
      playCompletionChime();
    } catch (err) {
      clearStageTimers();
      setStage("idle");
      setError(err instanceof Error ? err.message : "Voice query failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleTextSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!textInput.trim()) return;
    setLoading(true);
    setError(null);
    setStage("retrieving");
    setFlow("text");
    stageTimers.current.push(setTimeout(() => setStage("generating"), 400));
    try {
      const res = await queryText(textInput.trim(), strategy, topK);
      clearStageTimers();
      setStage("done");
      setResult(res);
      setResultVersion((v) => v + 1);
      playCompletionChime();
    } catch (err) {
      clearStageTimers();
      setStage("idle");
      setError(err instanceof Error ? err.message : "Text query failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">Voice RAG</span>
        </div>
        <h1>Ask anything, out loud.</h1>
        <p className="subtitle">Sarvam STT → local retrieval (MSMARCO-XI) → local Ollama generation</p>
      </header>

      <section className="composer">
        <div className="controls">
          <label>
            Chunking strategy
            <select value={strategy} onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}>
              <option value="semantic">semantic (sentence-boundary)</option>
              <option value="fixed">fixed (size + overlap)</option>
            </select>
          </label>
          <label>
            top_k
            <input
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
            />
          </label>
        </div>

        <Recorder
          onRecordingComplete={handleVoice}
          onRecordingStateChange={(recording) => {
            if (recording) setFlow("voice");
            setStage(recording ? "recording" : "idle");
          }}
          disabled={loading}
        />

        <form onSubmit={handleTextSubmit} className="text-form">
          <input
            type="text"
            placeholder="…or type a question instead of recording"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            disabled={loading}
          />
          <button type="submit" disabled={loading || !textInput.trim()}>
            Ask
          </button>
        </form>

        <StageIndicator stage={stage} />
        <StageChecklist stage={stage} flow={flow} />
        {error && <p className="error-text">{error}</p>}
      </section>

      {result && (
        <section className="results results-in" key={resultVersion}>
          <AnswerCard result={result} />
          <LatencyTable latency={result.latency} />
        </section>
      )}
    </main>
  );
}
