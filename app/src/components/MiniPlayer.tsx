import React, { useEffect, useMemo, useRef, useState } from "react";
import { convertFileSrc } from "@tauri-apps/api/core";

export interface SegmentMeta {
  segment_index: number;
  utterance_index?: number;
  speaker_tag: string;
  text: string;
  start_ms: number;
  end_ms: number;
  duration_ms?: number;
  failed?: boolean;
  fail_reason?: string | null;
}

interface MiniPlayerProps {
  jobId: string;
  wavPath: string;
  trackVersion: number;
  durationMs: number;
  segments: SegmentMeta[];
  peaks: number[];
  onExport: (format: "wav" | "mp3") => void;
  onExportUtterances: (utteranceIndex?: number) => void;
  onExportPipeline: () => void;
  canExport: boolean;
  canExportUtterances: boolean;
  exporting: boolean;
}

const SPEAKER_PALETTE = [
  "56, 189, 248",  // sky
  "52, 211, 153",  // emerald
  "167, 139, 250", // violet
  "251, 191, 36",  // amber
  "244, 114, 182", // pink
  "251, 146, 60",  // orange
];

function getSpeakerRgb(tag: string, allTags: string[]): string {
  const idx = allTags.indexOf(tag);
  return SPEAKER_PALETTE[(idx >= 0 ? idx : 0) % SPEAKER_PALETTE.length];
}

function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}

function syncCanvasHiDPI(canvas: HTMLCanvasElement) {
  const cssW = canvas.clientWidth;
  const cssH = canvas.clientHeight;
  if (cssW <= 0 || cssH <= 0) return null;
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const targetW = Math.max(1, Math.round(cssW * dpr));
  const targetH = Math.max(1, Math.round(cssH * dpr));
  if (canvas.width !== targetW) canvas.width = targetW;
  if (canvas.height !== targetH) canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

export const MiniPlayer: React.FC<MiniPlayerProps> = ({
  wavPath,
  trackVersion,
  durationMs,
  segments,
  peaks,
  onExport,
  onExportUtterances,
  onExportPipeline,
  canExport,
  canExportUtterances,
  exporting,
}) => {
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaSourceAttachedRef = useRef(false);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const gainNodeRef = useRef<GainNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const playSeqRef = useRef(0);
  const pauseTimerRef = useRef<number | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentSec, setCurrentSec] = useState(0);
  const [mediaDurationSec, setMediaDurationSec] = useState<number | null>(null);

  const audioSrc = useMemo(() => {
    const baseUrl = convertFileSrc(wavPath);
    return `${baseUrl}${baseUrl.includes("?") ? "&" : "?"}v=${trackVersion}`;
  }, [wavPath, trackVersion]);

  const totalSec = useMemo(() => {
    if (mediaDurationSec !== null && Number.isFinite(mediaDurationSec) && mediaDurationSec > 0) {
      return mediaDurationSec;
    }
    return durationMs / 1000;
  }, [durationMs, mediaDurationSec]);

  const failedCount = useMemo(
    () => segments.filter((s) => Boolean(s.failed)).length,
    [segments]
  );

  const stopRaf = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  };

  const clearPauseTimer = () => {
    if (pauseTimerRef.current !== null) {
      window.clearTimeout(pauseTimerRef.current);
      pauseTimerRef.current = null;
    }
  };

  const setAudioMuted = (muted: boolean) => {
    const el = audioElRef.current;
    if (el) {
      el.muted = muted;
    }
    const gain = gainNodeRef.current;
    const ctx = audioCtxRef.current;
    if (gain && ctx) {
      gain.gain.cancelScheduledValues(ctx.currentTime);
      gain.gain.setValueAtTime(muted ? 0 : 1, ctx.currentTime);
    }
  };

  const ensureAnalyserConnected = () => {
    const el = audioElRef.current;
    if (!el || mediaSourceAttachedRef.current) return;
    try {
      const ctx = audioCtxRef.current ?? new AudioContext();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaElementSource(el);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      const gain = ctx.createGain();
      gain.gain.value = 1;
      src.connect(analyser);
      analyser.connect(gain);
      gain.connect(ctx.destination);
      analyserRef.current = analyser;
      gainNodeRef.current = gain;
      mediaSourceAttachedRef.current = true;
    } catch {
      // Fall back to direct <audio> playback without FFT analyser if WebAudio source attach is unavailable.
    }
  };

  const drawFftFrame = () => {
    const el = audioElRef.current;
    const fftCanvas = fftCanvasRef.current;
    const analyser = analyserRef.current;
    if (fftCanvas && analyser) {
      const fctx = fftCanvas.getContext("2d");
      if (fctx) {
        const bins = new Uint8Array(analyser.frequencyBinCount);
        analyser.getByteFrequencyData(bins);
        const w = fftCanvas.width;
        const h = fftCanvas.height;
        fctx.clearRect(0, 0, w, h);
        const barCount = 28;
        const barW = w / barCount;
        for (let i = 0; i < barCount; i++) {
          const val = bins[i] / 255;
          const bh = Math.max(2, val * h);
          fctx.fillStyle = val > 0.7 ? "#38bdf8" : "#0ea5e9";
          fctx.fillRect(i * barW + 1, h - bh, Math.max(2, barW - 2), bh);
        }
      }
    }

    if (el && !el.paused && !el.ended) {
      setCurrentSec(el.currentTime);
      rafRef.current = requestAnimationFrame(drawFftFrame);
    }
  };

  useEffect(() => {
    const el = audioElRef.current;
    if (!el) return;
    el.pause();
    stopRaf();
    setIsPlaying(false);
    setCurrentSec(0);
    setMediaDurationSec(null);
    el.load();
  }, [audioSrc]);

  useEffect(() => {
    return () => {
      stopRaf();
      if (audioElRef.current) {
        audioElRef.current.pause();
      }
    };
  }, []);

  const [waveSize, setWaveSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const activeChipRef = useRef<HTMLButtonElement | null>(null);

  const speakerTags = useMemo(() => {
    const seen: string[] = [];
    for (const s of segments) {
      if (!seen.includes(s.speaker_tag)) seen.push(s.speaker_tag);
    }
    return seen;
  }, [segments]);

  const activeSegmentIndex = useMemo(() => {
    if (!isPlaying && currentSec <= 0) return null;
    const ms = currentSec * 1000;
    const hit = segments.find((s) => ms >= s.start_ms && ms <= s.end_ms);
    return hit ? hit.segment_index : null;
  }, [isPlaying, currentSec, segments]);

  useEffect(() => {
    if (!isPlaying || activeSegmentIndex === null) return;
    activeChipRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [isPlaying, activeSegmentIndex]);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const updateSize = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      setWaveSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas) return;
    const synced = syncCanvasHiDPI(canvas);
    if (!synced) return;
    const { ctx, w, h } = synced;
    ctx.clearRect(0, 0, w, h);

    // 1. Speaker regions (Wavesurfer / Descript style) behind waveform bars
    if (totalSec > 0 && segments.length > 0) {
      for (const seg of segments) {
        const sx = Math.round((seg.start_ms / 1000 / totalSec) * w);
        const ex = Math.max(sx + 2, Math.round((seg.end_ms / 1000 / totalSec) * w));
        const rw = ex - sx;
        const isActive = activeSegmentIndex === seg.segment_index;
        const rgb = seg.failed ? "239, 68, 68" : getSpeakerRgb(seg.speaker_tag, speakerTags);

        // Soft region fill
        ctx.fillStyle = `rgba(${rgb}, ${isActive ? 0.16 : 0.06})`;
        ctx.fillRect(sx, 0, rw, h);

        // Top accent bar marking exact speech interval [start_ms, end_ms]
        ctx.fillStyle = `rgba(${rgb}, ${isActive ? 0.95 : 0.55})`;
        ctx.fillRect(sx, 0, rw, isActive ? 3 : 2);

        // Subtle left boundary line at segment start
        ctx.strokeStyle = `rgba(${rgb}, ${isActive ? 0.75 : 0.35})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(sx + 0.5, 0);
        ctx.lineTo(sx + 0.5, h);
        ctx.stroke();

        // Speaker label inside wide regions
        if (rw >= 46 && h >= 44) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(sx + 4, 3, rw - 8, 14);
          ctx.clip();
          ctx.font = "500 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
          ctx.fillStyle = `rgba(${rgb}, ${isActive ? 0.95 : 0.72})`;
          ctx.fillText(seg.speaker_tag, sx + 5, 13);
          ctx.restore();
        }
      }
    }

    // 2. Crisp waveform bars (higher density, subtle vertical padding for labels if tall)
    const topPad = h >= 44 && segments.length > 0 ? 16 : 6;
    const botPad = 6;
    const maxBarH = Math.max(8, h - topPad - botPad);
    const centerY = topPad + maxBarH / 2;

    const progress = totalSec > 0 ? Math.min(1, Math.max(0, currentSec / totalSec)) : 0;
    const bars = peaks.length > 0 ? peaks : new Array(360).fill(0.08);
    const barW = w / bars.length;

    bars.forEach((amp, i) => {
      const barH = Math.max(2, Math.round(amp * maxBarH));
      const x = Math.round(i * barW);
      const y = Math.round(centerY - barH / 2);
      const bw = Math.max(1.2, barW >= 3 ? Math.floor(barW - 1) : barW * 0.72);
      const ratio = i / bars.length;
      ctx.fillStyle = ratio <= progress ? "#38bdf8" : "rgba(148, 163, 184, 0.34)";
      ctx.fillRect(x, y, bw, barH);
    });

    // 3. Playhead line + top marker cap
    const playX = Math.round(progress * w);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(playX + 0.5, 0);
    ctx.lineTo(playX + 0.5, h);
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(playX - 3.5, 0);
    ctx.lineTo(playX + 4.5, 0);
    ctx.lineTo(playX + 0.5, 5);
    ctx.closePath();
    ctx.fill();
  }, [peaks, currentSec, totalSec, segments, waveSize, activeSegmentIndex, speakerTags]);

  const startPlaybackFrom = async (startSec: number) => {
    const el = audioElRef.current;
    if (!el) return;
    const seq = ++playSeqRef.current;
    clearPauseTimer();
    ensureAnalyserConnected();

    // 1. Stop current playback & mute both <audio> and WebAudio gain
    setAudioMuted(true);
    el.pause();

    // 2. Suspend WebAudio context to flush/halt any queued hardware audio buffer
    if (audioCtxRef.current && audioCtxRef.current.state === "running") {
      try {
        await audioCtxRef.current.suspend();
      } catch {
        // ignore
      }
      if (seq !== playSeqRef.current) return;
    }

    // 3. Seek to target position and wait for the exact seeked completion
    const clamped = Math.min(Math.max(0, startSec), totalSec || startSec);
    if (Math.abs(el.currentTime - clamped) > 0.01 || el.seeking) {
      await new Promise<void>((resolve) => {
        let done = false;
        let timerId = 0;
        const finish = () => {
          if (done) return;
          done = true;
          window.clearTimeout(timerId);
          el.removeEventListener("seeked", onSeeked);
          resolve();
        };
        const onSeeked = () => {
          if (seq !== playSeqRef.current) {
            finish();
            return;
          }
          if (!el.seeking && Math.abs(el.currentTime - clamped) <= 0.15) {
            finish();
          }
        };
        el.addEventListener("seeked", onSeeked);
        el.currentTime = clamped;
        timerId = window.setTimeout(finish, 300);
      });
      if (seq !== playSeqRef.current) return;
    }

    setCurrentSec(clamped);

    // 4. Pause 0.1s so AVPlayer/CoreAudio drains residual buffer before starting playback
    await new Promise<void>((resolve) => {
      pauseTimerRef.current = window.setTimeout(() => {
        pauseTimerRef.current = null;
        resolve();
      }, 100);
    });
    if (seq !== playSeqRef.current) return;

    // 5. Resume WebAudio, unmute, and start playback
    if (audioCtxRef.current && audioCtxRef.current.state === "suspended") {
      try {
        await audioCtxRef.current.resume();
      } catch {
        // ignore
      }
      if (seq !== playSeqRef.current) return;
    }
    setAudioMuted(false);
    try {
      await el.play();
    } catch {
      return;
    }
    if (seq !== playSeqRef.current) return;
    setIsPlaying(true);
    stopRaf();
    rafRef.current = requestAnimationFrame(drawFftFrame);
  };

  const togglePlay = () => {
    const el = audioElRef.current;
    if (!el) return;
    if (isPlaying) {
      playSeqRef.current += 1;
      clearPauseTimer();
      el.pause();
      setAudioMuted(false);
      stopRaf();
      setIsPlaying(false);
    } else {
      startPlaybackFrom(el.currentTime || currentSec);
    }
  };

  const handleWaveformClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const targetSec = ratio * totalSec;
    if (isPlaying) {
      startPlaybackFrom(targetSec);
    } else {
      if (audioElRef.current) {
        audioElRef.current.currentTime = targetSec;
      }
      setCurrentSec(targetSec);
    }
  };

  return (
    <div className="miniplayer">
      <audio
        ref={audioElRef}
        src={audioSrc}
        crossOrigin="anonymous"
        preload="metadata"
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setMediaDurationSec(d);
        }}
        onEnded={() => {
          stopRaf();
          setIsPlaying(false);
          setCurrentSec(0);
        }}
        onPause={() => {
          stopRaf();
          setIsPlaying(false);
        }}
      />

      <div className="miniplayer-left">
        <button className="btn-play-round" onClick={togglePlay} type="button" title={isPlaying ? "Пауза" : "Слушать"}>
          {isPlaying ? (
            <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
              <rect x="3" y="2" width="4" height="12" rx="1" />
              <rect x="9" y="2" width="4" height="12" rx="1" />
            </svg>
          ) : (
            <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
              <path d="M4 2.5l9 5.5-9 5.5V2.5z" />
            </svg>
          )}
        </button>
        <div className="time-stack">
          <span className="time-current">{formatTime(currentSec)}</span>
          <span className="time-sep">/</span>
          <span className="time-total">{formatTime(totalSec)}</span>
        </div>
      </div>

      <div className="miniplayer-center">
        <canvas
          ref={waveCanvasRef}
          className="waveform-canvas"
          width={900}
          height={46}
          onClick={handleWaveformClick}
          title="Кликните для перемотки"
        />
        {(segments.length > 1 || failedCount > 0 || canExportUtterances) && (
          <div className="segment-chips">
            {segments.map((seg) => {
              const isActive = activeSegmentIndex === seg.segment_index;
              return (
                <div
                  key={seg.segment_index}
                  className={`segment-chip-wrap ${seg.failed ? "failed" : ""}`}
                >
                  <button
                    ref={isActive ? activeChipRef : undefined}
                    className={`segment-chip ${seg.failed ? "failed" : ""} ${isActive ? "active" : ""}`}
                    onClick={() => startPlaybackFrom(seg.start_ms / 1000)}
                    title={seg.fail_reason ? `${seg.fail_reason} — ${seg.text}` : seg.text}
                    type="button"
                  >
                    <span
                      className="chip-dot"
                      style={
                        seg.failed
                          ? undefined
                          : { background: `rgb(${getSpeakerRgb(seg.speaker_tag, speakerTags)})` }
                      }
                    />
                    {seg.speaker_tag} · {formatTime(seg.start_ms / 1000)}
                    {seg.failed && " ⚠ брак"}
                  </button>
                  {canExportUtterances && seg.utterance_index !== undefined && (
                    <button
                      className="btn-regen-chip"
                      disabled={exporting}
                      onClick={() => onExportUtterances(seg.utterance_index)}
                      title="Сохранить реплику"
                      type="button"
                    >
                      WAV
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="miniplayer-right">
        <canvas ref={fftCanvasRef} className="fft-canvas" width={140} height={34} title="Живой FFT-спектр" />
        <div className="export-actions">
          <button
            className="btn-ghost btn-sm"
            disabled={exporting || !canExport}
            onClick={() => onExport("wav")}
            type="button"
          >
            WAV
          </button>
          <button
            className="btn-ghost btn-sm"
            disabled={exporting || !canExport}
            onClick={() => onExport("mp3")}
            type="button"
          >
            MP3
          </button>
          {canExportUtterances && (
            <>
              <button className="btn-ghost btn-sm" disabled={exporting} onClick={() => onExportUtterances()} type="button">
                Все реплики
              </button>
              <button
                className="btn-ghost btn-sm"
                disabled={exporting}
                onClick={onExportPipeline}
                title="Экспорт пакета: Ren'Py (.rpy), SRT, CSV, JSON и −16 LUFS"
                type="button"
              >
                Пакет
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
