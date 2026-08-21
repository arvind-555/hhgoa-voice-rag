// Best-effort completion chime — two short sine tones via Web Audio API.
// No external asset, and every failure mode (no AudioContext, blocked
// autoplay, closed context, etc.) is swallowed so this can never throw or
// delay the UI it's called from.
export function playCompletionChime(): void {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    const now = ctx.currentTime;

    const playTone = (freq: number, start: number, duration: number) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0, now + start);
      gain.gain.linearRampToValueAtTime(0.15, now + start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + start + duration);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + start);
      osc.stop(now + start + duration + 0.05);
    };

    playTone(880, 0, 0.18);
    playTone(1318.5, 0.1, 0.25);

    setTimeout(() => {
      try {
        ctx.close();
      } catch {
        // ignore — best effort cleanup only
      }
    }, 600);
  } catch {
    // Sound is a nice-to-have; never let it affect the query flow.
  }
}
