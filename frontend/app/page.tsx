"use client";

import { useState } from "react";
import Recorder from "@/components/Recorder";
import AnswerCard from "@/components/AnswerCard";
import LatencyTable from "@/components/LatencyTable";
import { queryText, queryVoice, type ChunkingStrategy, type QueryResponse } from "@/lib/api";

export default function Home() {
  const [strategy, setStrategy] = useState<ChunkingStrategy>("semantic");
  const [topK, setTopK] = useState(5);
  const [textInput, setTextInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);

  async function handleVoice(blob: Blob) {
    setLoading(true);
    setError(null);
    try {
      const res = await queryVoice(blob, strategy, topK);
      setResult(res);
    } catch (err) {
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
    try {
      const res = await queryText(textInput.trim(), strategy, topK);
      setResult(res);
    } catch (err) {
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

        <Recorder onRecordingComplete={handleVoice} disabled={loading} />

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

        {loading && <p className="status">Running pipeline…</p>}
        {error && <p className="error-text">{error}</p>}
      </section>

      {result && (
        <section className="results">
          <AnswerCard result={result} />
          <LatencyTable latency={result.latency} />
        </section>
      )}
    </main>
  );
}
