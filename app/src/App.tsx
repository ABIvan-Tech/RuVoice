import React, { useEffect, useMemo, useRef, useState } from "react";
import { invoke, convertFileSrc } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Download, MODEL_LABELS, ModelSetup, ModelCache, ModelName, formatBytes } from "./components/ModelSetup";
import { DictionaryEntry, DictionaryModal } from "./components/DictionaryModal";
import { McpModal } from "./components/McpModal";
import { LicensesModal } from "./components/LicensesModal";
import { CloneConsentModal } from "./components/CloneConsentModal";
import { VoiceDesignModal } from "./components/VoiceDesignModal";
import { grantCloneConsent, runWithCloneConsent } from "./legal";
import { DEMO_SCRIPT } from "./lib/demo";
import { MiniPlayer, SegmentMeta } from "./components/MiniPlayer";
import {
  autoMapVoices,
  autoMarkupDialogues,
  getMissingMappedTags,
  isSpeechMarkTag,
  parseMarkup,
  SPEECH_MARKS,
  VoiceSample,
  VoiceSampleQuality,
} from "./lib/markup";
import {
  EngineKind,
  QWEN_BASE_MODELS,
  QwenBaseModelKey,
  loadScriptText,
  loadSettings,
  saveScriptText,
  saveSettings,
} from "./lib/settings";

interface HealthPayload {
  model_cache?: ModelCache;
}

const modelSizes: Partial<Record<ModelName, number>> = {
  qwen: 4_580_000_000,
  qwen_ru_8bit: 3_100_000_000,
  qwen_ru_4bit: 2_430_000_000,
  qwen_17b_base_bf16: 4_540_000_000,
  qwen_17b_base_8bit: 3_100_000_000,
  qwen_17b_base_6bit: 2_720_000_000,
  qwen_17b_base_4bit: 2_340_000_000,
  qwen_06b_base_8bit: 1_990_000_000,
  chatterbox: 2_720_000_000,
  whisper: 1_614_000_000,
  dpdfnet2: 8_000_000,
  custom_06b_8bit: 2_000_000_000,
  custom_17b_8bit: 3_100_000_000,
  custom_17b_bf16: 4_500_000_000,
  voice_design: 3_100_000_000,
  voice_design_bf16: 4_500_000_000,
  voice_design_6bit: 2_700_000_000,
  voice_design_4bit: 2_300_000_000,
};

interface CompletedInput {
  jobId: string;
  input: string;
  exportReady?: boolean;
}

const completedInputKey = "ruvoice.completedInput.v1";

function readCompletedInput(): CompletedInput | null {
  try {
    const value = JSON.parse(localStorage.getItem(completedInputKey) ?? "null");
    return typeof value?.jobId === "string" && typeof value.input === "string" ? value : null;
  } catch {
    return null;
  }
}

function persistCompletedInput(value: CompletedInput | null) {
  try {
    if (value) localStorage.setItem(completedInputKey, JSON.stringify(value));
    else localStorage.removeItem(completedInputKey);
  } catch {
    // The current session can still export when storage is unavailable.
  }
}

interface DaemonStatusPayload {
  ready: boolean;
  status?: string | null;
  error?: string | null;
  log_path?: string;
}

interface ProgressPayload {
  stage?: "downloading_model" | "preparing_voice" | "loading_model" | "synthesizing" | "finalizing";
  segment_index: number;
  total_segments: number;
  speaker_tag: string;
  beat_index: number;
  total_beats: number;
  model_id?: string;
  downloaded_bytes?: number;
  total_bytes?: number;
}

interface BatchResult {
  job_id: string;
  engine: EngineKind;
  sample_rate: number;
  duration_ms: number;
  wav_path: string;
  segments: SegmentMeta[];
  failed_segments?: number;
  utterances?: { utterance_index: number; wav_path: string }[];
}

interface PersistedJobPayload {
  job_id: string;
  engine: EngineKind;
  status: string;
  progress?: { completed_segments?: number; total_segments?: number } | null;
  result?: BatchResult | null;
  error?: string | null;
}

function playerSegments(result: BatchResult): SegmentMeta[] {
  if (!result.utterances?.length) return result.segments;
  const byUtterance = new Map<number, SegmentMeta>();
  for (const segment of result.segments) {
    const index = segment.utterance_index ?? segment.segment_index;
    const previous = byUtterance.get(index);
    if (!previous) {
      byUtterance.set(index, { ...segment, utterance_index: index });
      continue;
    }
    previous.text += ` ${segment.text}`;
    previous.end_ms = segment.end_ms;
    previous.duration_ms = previous.end_ms - previous.start_ms;
    previous.failed ||= segment.failed;
    previous.fail_reason ??= segment.fail_reason;
  }
  return [...byUtterance.values()];
}

const ROLE_COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#2dd4bf"];

function folderShortName(fullPath: string): string {
  const parts = fullPath.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? fullPath;
}

export const App: React.FC = () => {
  const initial = useMemo(() => loadSettings(), []);
  const initialText = useMemo(() => loadScriptText(), []);

  const [daemonReady, setDaemonReady] = useState(false);
  const [daemonStatusMsg, setDaemonStatusMsg] = useState<string | null>(null);
  const [daemonError, setDaemonError] = useState<string | null>(null);
  const [modelCache, setModelCache] = useState<ModelCache | null>(null);
  const [setupModel, setSetupModel] = useState<ModelName | null>(null);
  const [modelDownload, setModelDownload] = useState<Download | null>(null);
  const [modelsManagerOpen, setModelsManagerOpen] = useState(false);
  const setupOffered = useRef(Boolean(localStorage.getItem("ruvoice.modelSetupSeen")));
  const [completedInput, setCompletedInput] = useState(readCompletedInput);
  const previousSuccessfulJob = useRef(completedInput?.jobId);
  const pendingInput = useRef<string | null>(null);

  const [voiceFolder, setVoiceFolder] = useState(initial.voiceFolder);
  const [voices, setVoices] = useState<VoiceSample[]>([]);
  const [scanError, setScanError] = useState<string | null>(null);
  const [demoBusy, setDemoBusy] = useState(false);
  const draft = useRef<{ text: string; folder: string; voices: VoiceSample[]; mapping: Record<string, string> } | null>(null);
  const [demoActive, setDemoActive] = useState(false);

  const [text, setText] = useState(initialText);
  const [debouncedText, setDebouncedText] = useState(initialText);

  const [engine, setEngine] = useState<EngineKind>(initial.engine);
  const [qwenModel, setQwenModel] = useState<QwenBaseModelKey>(initial.qwenModel);
  const [speakerChangePause, setSpeakerChangePause] = useState<number>(initial.speakerChangePause);
  const [mapping, setMapping] = useState<Record<string, string>>(initial.mapping);
  const [uiScale, setUiScale] = useState<number>(initial.uiScale);

  const [stressPreview, setStressPreview] = useState<string | null>(null);
  const [unknownWords, setUnknownWords] = useState<string[]>([]);
  const [dictionaryEntries, setDictionaryEntries] = useState<DictionaryEntry[]>([]);
  const [dictOpen, setDictOpen] = useState(false);
  const [mcpOpen, setMcpOpen] = useState(false);
  const [licensesOpen, setLicensesOpen] = useState(false);
  const [denoiseOpen, setDenoiseOpen] = useState(false);
  const [denoiseSamplePath, setDenoiseSamplePath] = useState("");
  const [denoiseBusy, setDenoiseBusy] = useState(false);
  const [denoiseError, setDenoiseError] = useState<string | null>(null);
  const [denoiseResult, setDenoiseResult] = useState<{
    output_path: string;
    before_quality?: VoiceSampleQuality;
    quality?: VoiceSampleQuality;
  } | null>(null);
  const [voiceDesignTag, setVoiceDesignTag] = useState<string | null>(null);
  const [pendingConsentAction, setPendingConsentAction] = useState<(() => void) | null>(null);
  const [pipelineOpen, setPipelineOpen] = useState(false);
  const [pipelineTemplate, setPipelineTemplate] = useState("utt_{index:04d}_{speaker}");
  const [pipelineLufs, setPipelineLufs] = useState(true);
  const [uttPreviewBusy, setUttPreviewBusy] = useState(false);
  const [uttPreviewPlaying, setUttPreviewPlaying] = useState(false);
  const [uttPreviewElapsed, setUttPreviewElapsed] = useState(0);
  const [cacheClearing, setCacheClearing] = useState(false);
  const [hasSelection, setHasSelection] = useState(false);
  const uttPreviewAudioRef = useRef<HTMLAudioElement | null>(null);
  const uttPreviewAbortRef = useRef(false);
  const uttPreviewTimerRef = useRef<number | null>(null);
  const stressPreRef = useRef<HTMLPreElement | null>(null);
  const stressRefreshTimerRef = useRef<number | null>(null);
  const syncingScrollRef = useRef<"editor" | "stress" | null>(null);

  const getPreviewSelection = (): { raw: string; start: number } => {
    const domSel = window.getSelection();
    const preEl = stressPreRef.current;
    if (domSel && preEl && domSel.rangeCount > 0 && !domSel.isCollapsed) {
      const anchor = domSel.anchorNode;
      if (anchor && preEl.contains(anchor)) {
        const raw = domSel.toString();
        if (raw.trim()) return { raw, start: 0 };
      }
    }
    const el = editorRef.current;
    if (el && el.selectionEnd > el.selectionStart) {
      return { raw: el.value.slice(el.selectionStart, el.selectionEnd), start: el.selectionStart };
    }
    return { raw: "", start: 0 };
  };

  const updateSelectionState = () => {
    const { raw } = getPreviewSelection();
    setHasSelection(raw.trim().length > 0);
  };

  useEffect(() => {
    if (!uttPreviewBusy) {
      setUttPreviewElapsed(0);
      return;
    }
    setUttPreviewElapsed(0);
    const id = window.setInterval(() => setUttPreviewElapsed((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [uttPreviewBusy]);

  useEffect(() => {
    const onSelChange = () => updateSelectionState();
    document.addEventListener("selectionchange", onSelChange);
    return () => document.removeEventListener("selectionchange", onSelChange);
  }, []);
  const [dictInitialWord, setDictInitialWord] = useState("");
  const [previewBusy, setPreviewBusy] = useState(false);
  const [inspectorWidth, setInspectorWidth] = useState(370);
  const [dockHeight, setDockHeight] = useState<number | null>(null);
  const [draggingResizer, setDraggingResizer] = useState<"v" | "h" | null>(null);

  const workspaceRef = useRef<HTMLElement | null>(null);
  const dockRef = useRef<HTMLElement | null>(null);

  const [generating, setGenerating] = useState(false);
  const generatingRef = useRef(false);
  const activeJobIdRef = useRef<string | null>(null);
  const jobStartedAtRef = useRef<number>(0);

  const [cancelling, setCancelling] = useState(false);
  const [progress, setProgress] = useState<ProgressPayload | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [lastGenStats, setLastGenStats] = useState<string | null>(null);
  const [genError, setGenError] = useState<string | null>(null);
  const [interruptedJob, setInterruptedJob] = useState<{
    jobId: string;
    completedSegments: number;
    totalSegments: number;
  } | null>(null);
  const [result, setResult] = useState<BatchResult | null>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [trackVersion, setTrackVersion] = useState(1);
  const [exporting, setExporting] = useState(false);

  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const [playingSamplePath, setPlayingSamplePath] = useState<string | null>(null);

  // Debounce live markup parsing & script persistence so large scripts never lag typing.
  useEffect(() => {
    const id = setTimeout(() => {
      setDebouncedText(text);
      if (!draft.current) saveScriptText(text);
    }, 120);
    return () => clearTimeout(id);
  }, [text]);

  const parsed = useMemo(() => parseMarkup(debouncedText), [debouncedText]);
  const inputSignature = useMemo(
    () => JSON.stringify([text, engine, speakerChangePause, Object.entries(mapping).sort()]),
    [text, engine, speakerChangePause, mapping]
  );
  const canExport = Boolean(!generating && result && completedInput?.exportReady !== false && completedInput?.jobId === result.job_id
    && completedInput.input === inputSignature);
  const missingTags = useMemo(
    () => getMissingMappedTags(parsed.speakerTags, mapping, voices),
    [parsed.speakerTags, mapping, voices]
  );

  useEffect(() => {
    if (!draft.current) saveSettings({ voiceFolder, engine, qwenModel, speakerChangePause, uiScale, mapping });
  }, [voiceFolder, engine, qwenModel, speakerChangePause, uiScale, mapping]);

  useEffect(() => {
    document.documentElement.style.setProperty("--ui-zoom", String(uiScale));
  }, [uiScale]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
      if (e.key === "+" || e.key === "=" || e.code === "Equal" || e.code === "NumpadAdd") {
        e.preventDefault();
        setUiScale((s) => Math.min(1.75, Math.round((s + 0.1) * 100) / 100));
      } else if (e.key === "-" || e.key === "_" || e.code === "Minus" || e.code === "NumpadSubtract") {
        e.preventDefault();
        setUiScale((s) => Math.max(0.75, Math.round((s - 0.1) * 100) / 100));
      } else if (e.key === "0" || e.code === "Digit0" || e.code === "Numpad0") {
        e.preventDefault();
        setUiScale(1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (voices.length === 0) return;
    setMapping((prev) => autoMapVoices(parsed.speakerTags, voices, prev));
  }, [parsed.speakerTags.join("|"), voices]);

  const loadPeaksForJob = async (jobId: string) => {
    try {
      const p = await invoke<number[]>("get_wav_peaks", { jobId, bars: 360 });
      setPeaks(p);
    } catch {
      setPeaks([]);
    }
  };

  const refreshSavedVoices = async () => {
    if (draft.current) return;
    try {
      const res = await invoke<{ folder: string; voices: VoiceSample[] } | null>("scan_saved_voices");
      if (res && !draft.current) {
        setVoices(res.voices);
        setVoiceFolder(res.folder);
        setScanError(null);
      }
    } catch (e) {
      if (!draft.current) {
        setVoices([]);
        setScanError(String(e));
      }
    }
  };

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        const st = await invoke<DaemonStatusPayload>("daemon_status");
        if (mounted) {
          setDaemonStatusMsg(st.status ?? null);
          if (!st.ready) {
            setDaemonReady(false);
            setDaemonError(st.error ?? null);
            return;
          }
        }
        const health = await invoke<HealthPayload>("daemon_health");
        if (mounted) {
          setDaemonReady(true);
          setDaemonError(null);
          setDaemonStatusMsg(null);
          if (health?.model_cache) {
            setModelCache(health.model_cache);
          }
        }
      } catch (e) {
        if (mounted) {
          setDaemonReady(false);
          setDaemonError(String(e));
        }
      }
    };
    check();
    const timer = setInterval(check, 1500);

    const unlistenProgress = listen<ProgressPayload>("synthesis-progress", (ev) => {
      if (mounted) setProgress(ev.payload);
    });

    const unlistenDone = listen<{ job_id: string; result: BatchResult }>("job-done", async (ev) => {
      if (!mounted) return;
      const batchRes = ev.payload.result;
      activeJobIdRef.current = null;
      generatingRef.current = false;
      setGenerating(false);
      setCancelling(false);
      setInterruptedJob(null);
      setResult(batchRes);
      const submittedInput = pendingInput.current;
      pendingInput.current = null;
      const failedCount = batchRes.failed_segments ?? batchRes.segments.filter((s) => s.failed).length;
      if (failedCount === 0 && submittedInput !== null) {
        const completed = { jobId: batchRes.job_id, input: submittedInput };
        previousSuccessfulJob.current = batchRes.job_id;
        setCompletedInput(completed);
        persistCompletedInput(completed);
      }
      setTrackVersion((v) => v + 1);
      await loadPeaksForJob(batchRes.job_id);
      const took = ((Date.now() - jobStartedAtRef.current) / 1000).toFixed(1);
      if (failedCount > 0) {
        setGenError(`Не удалось озвучить сегменты: ${failedCount}. Нажми «Озвучить», чтобы повторить.`);
      } else {
        setLastGenStats(`Готово · ${(batchRes.duration_ms / 1000).toFixed(1)}с аудио за ${took}с`);
      }
      if (batchRes.engine === "qwen") {
        refreshSavedVoices();
      }
    });

    const unlistenErr = listen<{
      job_id: string;
      message: string;
      interrupted?: boolean;
      completed_segments?: number;
      total_segments?: number;
    }>("job-error", (ev) => {
      if (!mounted) return;
      activeJobIdRef.current = null;
      generatingRef.current = false;
      setGenerating(false);
      setCancelling(false);
      pendingInput.current = null;
      if (ev.payload.interrupted) {
        setInterruptedJob({
          jobId: ev.payload.job_id,
          completedSegments: ev.payload.completed_segments ?? 0,
          totalSegments: ev.payload.total_segments ?? 0,
        });
      }
      setGenError(ev.payload.message || "Ошибка генерации");
    });

    const unlistenCancelled = listen<{ job_id: string; message: string }>("job-cancelled", (ev) => {
      if (!mounted) return;
      activeJobIdRef.current = null;
      generatingRef.current = false;
      setGenerating(false);
      setCancelling(false);
      pendingInput.current = null;
      setLastGenStats(ev.payload.message || "Генерация отменена");
    });

    return () => {
      mounted = false;
      clearInterval(timer);
      unlistenProgress.then((u) => u());
      unlistenDone.then((u) => u());
      unlistenErr.then((u) => u());
      unlistenCancelled.then((u) => u());
    };
  }, []);

  // Restore last generated track across reloads.
  useEffect(() => {
    (async () => {
      try {
        const latest = await invoke<PersistedJobPayload | null>("get_latest_job");
        if (latest?.status === "completed" && latest.result) {
          if (generatingRef.current) return;
          setResult(latest.result);
          if (!(latest.result.failed_segments ?? latest.result.segments.filter((segment) => segment.failed).length)) {
            previousSuccessfulJob.current ??= latest.result.job_id;
          }
          setTrackVersion((v) => v + 1);
          await loadPeaksForJob(latest.result.job_id);
          setLastGenStats(`Восстановлен трек · ${(latest.result.duration_ms / 1000).toFixed(1)}с`);
        } else if (latest?.status === "interrupted") {
          if (generatingRef.current) return;
          setInterruptedJob({
            jobId: latest.job_id,
            completedSegments: latest.progress?.completed_segments ?? 0,
            totalSegments: latest.progress?.total_segments ?? 0,
          });
          setGenError(latest.error || "Предыдущая генерация была прервана");
        }
      } catch {
        // ignore missing latest job
      }
    })();
  }, []);

  useEffect(() => {
    if (daemonReady) {
      refreshSavedVoices();
      invoke<{ entries: DictionaryEntry[] }>("get_dictionary")
        .then((res) => setDictionaryEntries(res.entries ?? []))
        .catch(() => {});
    }
  }, [daemonReady]);

  useEffect(() => {
    if (!generating) return;
    setElapsedSec(0);
    const t0 = Date.now();
    const id = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - t0) / 1000));
    }, 500);
    return () => clearInterval(id);
  }, [generating]);

  const handleDemo = async () => {
    setDemoBusy(true);
    setScanError(null);
    const saved = draft.current;
    try {
      if (saved) {
        const restored = await invoke<{ folder: string; voices: VoiceSample[] } | null>("scan_saved_voices");
        draft.current = null;
        setDemoActive(false);
        setText(saved.text);
        setDebouncedText(saved.text);
        setVoiceFolder(restored?.folder ?? saved.folder);
        setVoices(restored?.voices ?? saved.voices);
        setMapping(saved.mapping);
        if (stressPreview !== null && daemonReady) {
          void refreshStressPreview(saved.text, false);
        }
      } else {
        const original = { text, folder: voiceFolder, voices, mapping };
        draft.current = original;
        saveScriptText(original.text);
        const demo = await invoke<{ folder: string; voices: VoiceSample[] }>("scan_demo_voices");
        setDemoActive(true);
        setVoiceFolder(demo.folder);
        setVoices(demo.voices);
        setText(DEMO_SCRIPT);
        setDebouncedText(DEMO_SCRIPT);
        setMapping(autoMapVoices(parseMarkup(DEMO_SCRIPT).speakerTags, demo.voices, {}));
        if (stressPreview !== null && daemonReady) {
          void refreshStressPreview(DEMO_SCRIPT, false);
        }
      }
    } catch (e) {
      if (!saved) draft.current = null;
      setScanError(String(e));
    } finally {
      setDemoBusy(false);
    }
  };

  const handlePickFolder = async () => {
    setScanError(null);
    try {
      const res = await invoke<{ folder: string; voices: VoiceSample[] } | null>("pick_voice_folder");
      if (res) {
        setVoices(res.voices);
        setVoiceFolder(res.folder);
      }
    } catch (e) {
      setVoices([]);
      setScanError(String(e));
    }
  };

  const handleOpenTextFile = async () => {
    try {
      const content = await invoke<string | null>("open_text_file");
      if (typeof content === "string") {
        setText(content);
        setDebouncedText(content);
        if (!draft.current) saveScriptText(content);
        if (stressPreview !== null && daemonReady) {
          void refreshStressPreview(content, false);
        }
      }
    } catch (e) {
      setGenError(String(e));
    }
  };

  const insertSnippet = (snippet: string) => {
    const el = editorRef.current;
    const isCustomTag = snippet.startsWith("[");
    if (!el) {
      const fallback =
        snippet === "voice"
          ? "[voice1]\nРеплика"
          : isCustomTag
            ? `${snippet} `
            : "<pause=0.8>";
      setText((prev) => `${prev}${prev.endsWith("\n") || !prev ? "" : "\n"}${fallback}`);
      return;
    }
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const selectedText = text.slice(start, end);
    const needsLeadingNewline = snippet === "voice" && start > 0 && text[start - 1] !== "\n";
    const needsLeadingSpace =
      isCustomTag && start > 0 && !/[\s\n]/.test(text[start - 1]);
    const needsTrailingSpace =
      isCustomTag && end < text.length && !/[\s\n.,!?;:]/.test(text[end]);
    const toInsert =
      snippet === "voice"
        ? `${needsLeadingNewline ? "\n" : ""}[voice1]\n${selectedText || "Реплика"}`
        : isCustomTag
          ? `${needsLeadingSpace ? " " : ""}${snippet}${needsTrailingSpace ? " " : ""}${selectedText}`
          : `<pause=0.8>`;
    const updated = text.slice(0, start) + toInsert + text.slice(end);
    const nextCursor = start + toInsert.length;
    setText(updated);
    if (stressPreview !== null && daemonReady) {
      void refreshStressPreview(updated, false);
    }
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(nextCursor, nextCursor);
      setHasSelection(false);
    });
  };

  const handleAutoMarkup = () => {
    if (!text.trim()) return;
    const nextText = autoMarkupDialogues(text);
    if (nextText === text) {
      return;
    }
    setText(nextText);
    setDebouncedText(nextText);
    if (stressPreview !== null && daemonReady) {
      void refreshStressPreview(nextText, false);
    }
  };

  const handlePreviewSample = async (samplePath: string) => {
    if (previewAudioRef.current) {
      previewAudioRef.current.pause();
      previewAudioRef.current = null;
    }
    if (playingSamplePath === samplePath) {
      setPlayingSamplePath(null);
      return;
    }
    try {
      const b64 = await invoke<string>("read_audio_base64", { path: samplePath });
      const ext = samplePath.toLowerCase().endsWith(".mp3") ? "audio/mpeg" : "audio/wav";
      const audio = new Audio(`data:${ext};base64,${b64}`);
      previewAudioRef.current = audio;
      setPlayingSamplePath(samplePath);
      audio.onended = () => setPlayingSamplePath(null);
      await audio.play();
    } catch (e) {
      setPlayingSamplePath(null);
      setScanError(`Не удалось прослушать сэмпл: ${String(e)}`);
    }
  };

  const refreshStressPreview = async (sourceText: string, showErrors = true) => {
    if (stressRefreshTimerRef.current !== null) {
      window.clearTimeout(stressRefreshTimerRef.current);
      stressRefreshTimerRef.current = null;
    }
    const currentParsed = parseMarkup(sourceText);
    const plain = currentParsed.items
      .filter((it) => it.type === "segment")
      .map((it) => `[${it.speakerTag}]\n${it.text}`)
      .join("\n\n");
    if (!plain.trim()) {
      setStressPreview("");
      return;
    }
    setPreviewBusy(true);
    try {
      const res = await invoke<{ preprocessed_text: string; unknown_words?: string[] }>("preprocess_text", {
        text: plain,
        engine,
      });
      setStressPreview(res.preprocessed_text);
      setUnknownWords(res.unknown_words ?? []);
    } catch (e) {
      if (showErrors) setGenError(String(e));
    } finally {
      setPreviewBusy(false);
    }
  };

  const syncScroll = (source: "editor" | "stress") => {
    if (syncingScrollRef.current && syncingScrollRef.current !== source) return;
    const from = source === "editor" ? editorRef.current : stressPreRef.current;
    const to = source === "editor" ? stressPreRef.current : editorRef.current;
    if (!from || !to) return;
    const fromMax = from.scrollHeight - from.clientHeight;
    const toMax = to.scrollHeight - to.clientHeight;
    if (fromMax <= 0 || toMax <= 0) return;
    syncingScrollRef.current = source;
    to.scrollTop = (from.scrollTop / fromMax) * toMax;
    requestAnimationFrame(() => {
      if (syncingScrollRef.current === source) {
        syncingScrollRef.current = null;
      }
    });
  };

  const handleShowStressPreview = async () => {
    if (stressPreview !== null) {
      setStressPreview(null);
      return;
    }
    await refreshStressPreview(text, true);
    requestAnimationFrame(() => syncScroll("editor"));
  };

  const handleToggleAcuteAtCursor = () => {
    const el = editorRef.current;
    if (!el) return;
    const vowels = new Set("аеиоуыэюяАЕИОУЫЭЮЯ");
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? start;
    let targetIdx = -1;

    if (end - start === 1 && vowels.has(text[start])) {
      targetIdx = start;
    } else if (start === end) {
      if (start < text.length && vowels.has(text[start])) {
        targetIdx = start;
      } else if (start > 0 && vowels.has(text[start - 1])) {
        targetIdx = start - 1;
      } else if (start > 1 && text[start - 1] === "\u0301" && vowels.has(text[start - 2])) {
        targetIdx = start - 2;
      }
    }

    if (targetIdx < 0) {
      setGenError("Поставьте курсор на гласную букву (или выделите её), чтобы поставить ударение");
      return;
    }

    const hasAcute = text[targetIdx + 1] === "\u0301";
    let next: string;
    let nextCursor: number;

    if (hasAcute) {
      next = text.slice(0, targetIdx + 1) + text.slice(targetIdx + 2);
      nextCursor = targetIdx + 1;
    } else {
      // Remove any existing acute marks in the same word so only one stress mark remains
      const wordCharRe = /[а-яА-ЯёЁ\u0301]/;
      let wordStart = targetIdx;
      while (wordStart > 0 && wordCharRe.test(text[wordStart - 1])) wordStart--;
      let wordEnd = targetIdx + 1;
      while (wordEnd < text.length && wordCharRe.test(text[wordEnd])) wordEnd++;

      const word = text.slice(wordStart, wordEnd);
      const relTarget = targetIdx - wordStart;
      let removedBefore = 0;
      let cleanWord = "";
      for (let i = 0; i < word.length; i++) {
        if (word[i] === "\u0301") {
          if (i < relTarget) removedBefore++;
        } else {
          cleanWord += word[i];
        }
      }
      const cleanRelTarget = relTarget - removedBefore;
      const stressedWord =
        cleanWord.slice(0, cleanRelTarget + 1) + "\u0301" + cleanWord.slice(cleanRelTarget + 1);
      next = text.slice(0, wordStart) + stressedWord + text.slice(wordEnd);
      nextCursor = wordStart + cleanRelTarget + 2;
    }
    setText(next);
    setGenError(null);
    if (stressPreview !== null && daemonReady) {
      void refreshStressPreview(next, false);
    }
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(nextCursor, nextCursor);
    });
  };

  const handleOpenDictionary = async (useSelection = false) => {
    let initial = "";
    if (useSelection && editorRef.current) {
      const el = editorRef.current;
      const start = el.selectionStart ?? 0;
      const end = el.selectionEnd ?? start;
      if (end > start) {
        initial = text.slice(start, end).trim();
      } else {
        const wordChar = /[а-яА-ЯёЁa-zA-Z\u0301-]/;
        let l = start;
        let r = start;
        while (l > 0 && wordChar.test(text[l - 1])) l--;
        while (r < text.length && wordChar.test(text[r])) r++;
        initial = text.slice(l, r).trim();
      }
    }
    setDictInitialWord(initial);
    setDictOpen(true);

    if (daemonReady && text.trim()) {
      const currentParsed = parseMarkup(text);
      const plain = currentParsed.items
        .filter((it) => it.type === "segment")
        .map((it) => it.text)
        .join("\n");
      if (plain.trim()) {
        invoke<{ unknown_words?: string[] }>("preprocess_text", { text: plain, engine })
          .then((res) => setUnknownWords(res.unknown_words ?? []))
          .catch(() => {});
      }
    }
  };

  const handleSaveDictionary = async (nextEntries: DictionaryEntry[]) => {
    const res = await invoke<{ entries: DictionaryEntry[] }>("save_dictionary", {
      entries: nextEntries,
    });
    setDictionaryEntries(res.entries ?? nextEntries);
    if (stressPreview !== null && daemonReady) {
      void refreshStressPreview(text, false);
    }
  };

  const handleStopUttPreview = () => {
    uttPreviewAbortRef.current = true;
    if (uttPreviewTimerRef.current !== null) {
      window.clearTimeout(uttPreviewTimerRef.current);
      uttPreviewTimerRef.current = null;
    }
    if (uttPreviewAudioRef.current) {
      uttPreviewAudioRef.current.pause();
      uttPreviewAudioRef.current = null;
    }
    setUttPreviewPlaying(false);
    if (uttPreviewBusy) {
      invoke("cancel_preview").catch(() => {});
    }
  };

  const resolveSelectionTarget = () => {
    const { raw: rawSelected, start: selStart } = getPreviewSelection();
    const uttText = rawSelected
      .replace(/<\/?(?!pause\s*=)([a-zA-Zа-яА-ЯёЁ0-9_-]+)(?:=[^>]+)?>/gi, " ")
      .replace(/^[ \t]*\[([a-zA-Zа-яА-ЯёЁ0-9_-]+)\][ \t]*$/gm, (full, tag: string) =>
        isSpeechMarkTag(tag) ? full : " ",
      )
      .trim();
    if (!uttText.replace(/<pause\s*=[^>]+>/gi, "").trim()) {
      return null;
    }
    const currentParsed = parseMarkup(text);
    const segs = currentParsed.items.filter((it) => it.type === "segment");
    let speakerTag = segs[0]?.speakerTag ?? "narrator";
    let searchFrom = 0;
    for (const s of segs) {
      const idx = text.indexOf(s.text, searchFrom);
      if (idx >= 0) {
        if (selStart >= idx && selStart <= idx + s.text.length) {
          speakerTag = s.speakerTag;
          break;
        }
        searchFrom = idx + s.text.length;
      }
    }
    const samplePath = mapping[speakerTag];
    return { uttText, speakerTag, samplePath };
  };

  const handleClearVoiceCache = async () => {
    if (!daemonReady || !result || generating || cacheClearing) return;
    setCacheClearing(true);
    setGenError(null);
    try {
      const sel = resolveSelectionTarget();
      const res = await invoke<{ cleared_preview: number; cleared_segments: number }>("clear_voice_cache", {
        jobId: result.job_id,
        text: sel ? sel.uttText : null,
        engine,
        samplePath: sel?.samplePath ?? null,
      });
      if (uttPreviewPlaying) handleStopUttPreview();
      const scope = sel ? "Кэш фрагмента очищен" : "Кэш озвучки очищен";
      setLastGenStats(`${scope} (превью: ${res.cleared_preview}, сегм.: ${res.cleared_segments})`);
    } catch (e) {
      setGenError(String(e));
    } finally {
      setCacheClearing(false);
    }
  };

  const handleUttPreview = async () => {
    if (uttPreviewPlaying || uttPreviewBusy) {
      handleStopUttPreview();
      return;
    }
    if (!daemonReady) return;
    const sel = resolveSelectionTarget();
    if (!sel) return;
    const { uttText, speakerTag, samplePath } = sel;
    if (!samplePath) {
      setGenError(`Назначьте голос для <${speakerTag}>`);
      return;
    }
    const sample = voices.find((v) => v.path === samplePath);

    const allowed = runWithCloneConsent({
      demoActive,
      voiceFolder,
      onNeedsConsent: (retry) => setPendingConsentAction(() => retry),
      run: () => {},
    });
    if (!allowed) {
      setPendingConsentAction(() => () => void handleUttPreview());
      return;
    }

    setUttPreviewBusy(true);
    setGenError(null);
    uttPreviewAbortRef.current = false;
    try {
      const { raw: rawSelected } = getPreviewSelection();
      const selParsed = parseMarkup(rawSelected);
      const distinctSpeakers = new Set(
        selParsed.items
          .filter((it): it is Extract<typeof it, { type: "segment" }> => it.type === "segment")
          .map((it) => it.speakerTag),
      );

      if (distinctSpeakers.size > 1) {
        for (const tag of selParsed.speakerTags) {
          if (!mapping[tag]) {
            setGenError(`Назначьте голос для <${tag}>`);
            return;
          }
        }
        const steps: Array<{ kind: "audio"; wavPath: string } | { kind: "pause"; ms: number }> = [];
        let prevSpeaker: string | null = null;
        let lastHadPause = false;
        let allCached = true;
        let lastEngine: string = engine;
        for (const item of selParsed.items) {
          if (uttPreviewAbortRef.current) return;
          if (item.type === "pause") {
            steps.push({ kind: "pause", ms: Math.max(0, Math.round(item.seconds * 1000)) });
            lastHadPause = true;
            continue;
          }
          if (prevSpeaker !== null && prevSpeaker !== item.speakerTag && !lastHadPause && speakerChangePause > 0) {
            steps.push({ kind: "pause", ms: Math.round(speakerChangePause * 1000) });
          }
          lastHadPause = false;
          prevSpeaker = item.speakerTag;
          const spPath = mapping[item.speakerTag];
          const spSample = voices.find((v) => v.path === spPath);
          const segRes = await invoke<{
            wav_path: string;
            cached: boolean;
            draft: boolean;
            engine: string;
          }>("preview_utterance", {
            text: item.text,
            engine,
            qwenModel: engine === "qwen" ? qwenModel : undefined,
            samplePath: spPath,
            refText: spSample?.transcript ?? "",
            draft: false,
          });
          allCached = allCached && segRes.cached;
          lastEngine = segRes.engine;
          steps.push({ kind: "audio", wavPath: segRes.wav_path });
        }

        if (uttPreviewAbortRef.current || steps.length === 0) return;
        setUttPreviewBusy(false);
        setUttPreviewPlaying(true);
        setLastGenStats(`Превью (${distinctSpeakers.size} гол.) · ${lastEngine} · ${allCached ? "кэш" : "полное"}`);

        const playStep = (idx: number) => {
          if (uttPreviewAbortRef.current || idx >= steps.length) {
            setUttPreviewPlaying(false);
            uttPreviewAudioRef.current = null;
            return;
          }
          const step = steps[idx];
          if (step.kind === "pause") {
            uttPreviewTimerRef.current = window.setTimeout(() => {
              uttPreviewTimerRef.current = null;
              playStep(idx + 1);
            }, step.ms);
            return;
          }
          const audio = new Audio(convertFileSrc(step.wavPath));
          uttPreviewAudioRef.current = audio;
          audio.onended = () => playStep(idx + 1);
          audio.onerror = () => {
            setUttPreviewPlaying(false);
            uttPreviewAudioRef.current = null;
          };
          void audio.play().catch(() => {
            setUttPreviewPlaying(false);
            uttPreviewAudioRef.current = null;
          });
        };
        playStep(0);
        return;
      }

      const res = await invoke<{
        wav_path: string;
        cached: boolean;
        draft: boolean;
        engine: string;
      }>("preview_utterance", {
        text: uttText,
        engine,
        qwenModel: engine === "qwen" ? qwenModel : undefined,
        samplePath,
        refText: sample?.transcript ?? "",
        draft: false,
      });
      if (uttPreviewAbortRef.current) return;
      const audio = new Audio(convertFileSrc(res.wav_path));
      uttPreviewAudioRef.current = audio;
      setUttPreviewPlaying(true);
      audio.onended = () => setUttPreviewPlaying(false);
      audio.onerror = () => setUttPreviewPlaying(false);
      await audio.play();
      const modeTag = res.cached ? "кэш" : res.draft ? "черновик" : "полное";
      setLastGenStats(`Превью · ${res.engine} · ${modeTag}`);
    } catch (e) {
      setGenError(String(e));
    } finally {
      setUttPreviewBusy(false);
    }
  };

  const handleExportPipeline = async () => {
    if (!result || !canExport) return;
    setExporting(true);
    setGenError(null);
    try {
      const res = await invoke<{ exported: boolean; count?: number; out_dir?: string }>(
        "export_job_pipeline",
        {
          jobId: result.job_id,
          nameTemplate: pipelineTemplate,
          normalizeLufs: pipelineLufs,
        },
      );
      if (res.exported) {
        setPipelineOpen(false);
        setLastGenStats(`Пакет экспортирован (${res.count ?? 0} реплик) → ${res.out_dir ?? ""}`);
      }
    } catch (e) {
      setGenError(String(e));
    } finally {
      setExporting(false);
    }
  };

  const canGenerate =
    daemonReady &&
    !generating &&
    !demoBusy &&
    parsed.errors.length === 0 &&
    parsed.items.some((i) => i.type === "segment") &&
    missingTags.length === 0;

  const progressPercent = useMemo(() => {
    if (!generating || !progress) return 0;
    if (progress.stage === "downloading_model") {
      if (progress.total_bytes && progress.total_bytes > 0) {
        return Math.min(99, Math.round(((progress.downloaded_bytes ?? 0) / progress.total_bytes) * 100));
      }
      return Math.min(99, Math.max(2, progress.beat_index || 2));
    }
    if (progress.stage === "preparing_voice") return 4;
    if (progress.stage === "loading_model") return 8;
    const segTotal = Math.max(1, progress.total_segments);
    const segDone = Math.max(0, progress.segment_index - 1);
    const beatTotal = Math.max(1, progress.total_beats);
    const beatFrac = Math.min(1, Math.max(0, progress.beat_index / beatTotal));
    return Math.min(99, Math.round(((segDone + beatFrac) / segTotal) * 100));
  }, [generating, progress]);

  const progressLabel = useMemo(() => {
    if (!generating) return lastGenStats;
    if (cancelling) return "Отмена генерации…";
    if (progress?.stage === "downloading_model") {
      const done = progress.downloaded_bytes ?? 0;
      const total = progress.total_bytes ?? 0;
      if (total > 0) {
        return `Первый запуск · скачивание ${progress.speaker_tag} (${formatBytes(done)} / ${formatBytes(total)})…`;
      }
      return `Первый запуск · подготовка скачивания ${progress.speaker_tag}…`;
    }
    if (!progress || progress.stage === "preparing_voice") {
      return `Подготовка голоса <${progress?.speaker_tag ?? ""}> (Whisper)…`;
    }
    if (progress.stage === "loading_model") {
      return `Загрузка модели ${engine === "qwen" ? "Qwen3-TTS" : "Chatterbox"} в Metal…`;
    }
    return `Синтез <${progress.speaker_tag}> · сегмент ${progress.segment_index}/${progress.total_segments} · бит ${progress.beat_index}/${progress.total_beats}`;
  }, [generating, cancelling, progress, engine, lastGenStats]);

  const needsWhisperPrep = useMemo(() => {
    if (engine !== "qwen" || !voices.length) return false;
    const byPath = new Map(voices.map((v) => [v.path, v]));
    return parsed.speakerTags.some((tag) => {
      const p = mapping[tag];
      const v = p ? byPath.get(p) : undefined;
      return v && (v.needs_whisper ?? !v.has_transcript);
    });
  }, [engine, voices, parsed.speakerTags, mapping]);

  useEffect(() => {
    if (!modelCache || setupOffered.current) return;
    setupOffered.current = true;
    setSetupModel(modelCache[engine] || !modelCache.chatterbox ? engine : "chatterbox");
  }, [modelCache, engine]);

  const closeSetup = () => {
    localStorage.setItem("ruvoice.modelSetupSeen", "1");
    setSetupModel(null);
  };

  useEffect(() => {
    if (!daemonReady) {
      setModelDownload(null);
      return;
    }
    let active = true;
    const refresh = async () => {
      try {
        const value = await invoke<Download>("get_model_download");
        if (active) setModelDownload(value);
      } catch {
        // The daemon may be restarting; the next poll will pick it up.
      }
    };
    void refresh();
    const timer = setInterval(refresh, 1000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [daemonReady]);

  const handleCancelModelDownload = async () => {
    try {
      setModelDownload(await invoke<Download>("cancel_model_download"));
    } catch (e) {
      setScanError(String(e));
    }
  };

  const handleGenerate = async () => {
    if (generatingRef.current || !daemonReady) return;
    const immediateParsed = parseMarkup(text);
    const immediateMissing = getMissingMappedTags(immediateParsed.speakerTags, mapping, voices);
    const needsWhisper = engine === "qwen" && immediateParsed.speakerTags.some((tag) => {
      const voice = voices.find((sample) => sample.path === mapping[tag]);
      return voice && (voice.needs_whisper ?? !voice.has_transcript);
    });
    if (
      immediateParsed.errors.length > 0 ||
      !immediateParsed.items.some((i) => i.type === "segment") ||
      immediateMissing.length > 0
    ) {
      setDebouncedText(text);
      return;
    }

    const activeModelKey: ModelName = engine === "qwen" ? qwenModel : "chatterbox";
    if (!modelCache?.[activeModelKey] || (needsWhisper && !modelCache.whisper)) {
      setSetupModel(modelCache?.[activeModelKey] ? "whisper" : activeModelKey);
      return;
    }

    const allowed = runWithCloneConsent({
      demoActive,
      voiceFolder,
      onNeedsConsent: (retry) => setPendingConsentAction(() => retry),
      run: () => {},
    });
    if (!allowed) {
      setPendingConsentAction(() => () => void handleGenerate());
      return;
    }

    pendingInput.current = inputSignature;
    const previous = completedInput && { ...completedInput, exportReady: false };
    setCompletedInput(previous);
    persistCompletedInput(previous);
    generatingRef.current = true;
    setGenerating(true);
    setCancelling(false);
    setGenError(null);
    setLastGenStats(null);
    const resumeReuseId = previousSuccessfulJob.current ?? interruptedJob?.jobId ?? null;
    setInterruptedJob(null);
    setProgress({
      stage: "loading_model",
      segment_index: 0,
      total_segments: immediateParsed.items.filter((i) => i.type === "segment").length,
      speaker_tag: engine,
      beat_index: 0,
      total_beats: 1,
    });

    const voiceByPath = new Map(voices.map((v) => [v.path, v]));
    const items = immediateParsed.items.map((item) => {
      if (item.type === "pause") {
        return { type: "pause", seconds: item.seconds, utterance_index: item.utteranceIndex };
      }
      const samplePath = mapping[item.speakerTag];
      const sample = voiceByPath.get(samplePath);
      return {
        type: "segment",
        speaker_tag: item.speakerTag,
        utterance_index: item.utteranceIndex,
        text: item.text,
        sample_path: samplePath,
        ref_text: sample?.transcript ?? "",
      };
    });

    jobStartedAtRef.current = Date.now();
    try {
      const started = await invoke<{ job_id: string }>("start_job", {
        engine,
        qwenModel: engine === "qwen" ? qwenModel : undefined,
        speakerChangePause,
        items,
        previousJobId: resumeReuseId,
      });
      if (generatingRef.current) activeJobIdRef.current = started.job_id;
    } catch (e) {
      pendingInput.current = null;
      generatingRef.current = false;
      setGenerating(false);
      setGenError(String(e));
    }
  };

  const handleResume = async () => {
    if (!interruptedJob || generatingRef.current || !daemonReady) return;
    const target = interruptedJob;
    generatingRef.current = true;
    setGenerating(true);
    setCancelling(false);
    setGenError(null);
    setLastGenStats(null);
    setInterruptedJob(null);
    setProgress({
      stage: "loading_model",
      segment_index: target.completedSegments,
      total_segments: target.totalSegments || 1,
      speaker_tag: engine,
      beat_index: 0,
      total_beats: 1,
    });
    jobStartedAtRef.current = Date.now();
    try {
      const resumed = await invoke<{ job_id: string }>("resume_job", { jobId: target.jobId });
      if (generatingRef.current) activeJobIdRef.current = resumed.job_id;
    } catch (e) {
      generatingRef.current = false;
      setGenerating(false);
      setInterruptedJob(target);
      setGenError(String(e));
    }
  };

  const handleCancel = async () => {
    const jid = activeJobIdRef.current;
    if (!jid || cancelling) return;
    setCancelling(true);
    try {
      await invoke("cancel_job", { jobId: jid });
    } catch (e) {
      setGenError(`Не удалось отменить: ${String(e)}`);
    }
  };

  const handleRestartDaemon = async () => {
    setDaemonError(null);
    setDaemonStatusMsg("Перезапуск MLX-демона…");
    try {
      await invoke("restart_daemon");
    } catch (e) {
      setDaemonError(String(e));
    }
  };

  const handleOpenLog = async () => {
    try {
      await invoke("open_log");
    } catch (e) {
      setGenError(String(e));
    }
  };

  const handleExport = async (format: "wav" | "mp3" | "utterances", utteranceIndex?: number) => {
    if (!result || !canExport || exporting) return;
    setExporting(true);
    try {
      if (format === "utterances") {
        await invoke("export_job_utterances", { jobId: result.job_id, utteranceIndex });
      } else {
        await invoke("export_job_audio", { jobId: result.job_id, format });
      }
    } catch (e) {
      setGenError(`Ошибка экспорта: ${String(e)}`);
    } finally {
      setExporting(false);
    }
  };

  const startVerticalResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = inspectorWidth;
    setDraggingResizer("v");

    const onMove = (ev: MouseEvent) => {
      const maxW = Math.max(320, (workspaceRef.current?.clientWidth ?? window.innerWidth) - 320);
      const next = Math.min(maxW, Math.max(260, startWidth - (ev.clientX - startX) / uiScale));
      setInspectorWidth(next);
    };
    const onUp = () => {
      setDraggingResizer(null);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startDockResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = (dockRef.current?.getBoundingClientRect().height ?? 90) / uiScale;
    setDraggingResizer("h");

    const onMove = (ev: MouseEvent) => {
      const maxH = Math.max(180, (window.innerHeight / uiScale) * 0.55);
      const next = Math.min(maxH, Math.max(46, startH + (startY - ev.clientY) / uiScale));
      setDockHeight(next);
    };
    const onUp = () => {
      setDraggingResizer(null);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const menuDispatchRef = useRef<(action: string) => void>(() => {});
  menuDispatchRef.current = (action: string) => {
    switch (action) {
      case "menu-open-txt":
        void handleOpenTextFile();
        break;
      case "menu-pick-voices":
        if (!demoActive && !demoBusy) void handlePickFolder();
        break;
      case "menu-toggle-stress":
        if (text.trim()) handleToggleAcuteAtCursor();
        break;
      case "menu-add-dict":
        if (daemonReady && text.trim()) handleOpenDictionary(true);
        break;
      case "menu-dict":
        if (daemonReady) handleOpenDictionary(false);
        break;
      case "menu-insert-voice":
        insertSnippet("voice");
        break;
      case "menu-insert-pause":
        insertSnippet("pause");
        break;
      case "menu-stress-preview":
        if (daemonReady && !previewBusy && text.trim()) void handleShowStressPreview();
        break;
      case "menu-utt-preview":
        if (daemonReady && (uttPreviewPlaying || uttPreviewBusy || hasSelection)) {
          void handleUttPreview();
        }
        break;
      case "menu-models":
        setModelsManagerOpen(true);
        break;
      case "menu-denoise":
        setDenoiseSamplePath((prev) => (prev && voices.some((v) => v.path === prev) ? prev : (voices[0]?.path ?? "")));
        setDenoiseError(null);
        setDenoiseResult(null);
        setDenoiseOpen(true);
        break;
      case "menu-mcp":
        setMcpOpen(true);
        break;
      case "menu-licenses":
        setLicensesOpen(true);
        break;
      case "menu-demo":
        if (daemonReady && !generating && !demoBusy) void handleDemo();
        break;
    }
  };

  useEffect(() => {
    const unlistenPromise = listen<string>("menu-action", (event) => {
      menuDispatchRef.current(event.payload);
    });
    return () => {
      void unlistenPromise.then((fn) => fn());
    };
  }, []);

  const segmentCount = parsed.items.filter((i) => i.type === "segment").length;

  return (
    <div className={`studio-shell ${draggingResizer ? "is-resizing" : ""}`}>
      {setupModel && modelCache && (
        <ModelSetup
          key={setupModel}
          cache={modelCache}
          sizes={modelSizes}
          initialModel={setupModel}
          onClose={closeSetup}
          onReady={(model) => {
            if (model === "chatterbox") {
              setEngine("chatterbox");
            } else if (QWEN_BASE_MODELS.includes(model as QwenBaseModelKey)) {
              setEngine("qwen");
              setQwenModel(model as QwenBaseModelKey);
            }
            setModelCache((cache) => cache && { ...cache, [model]: true });
            closeSetup();
          }}
          onCacheUpdated={(nextCache) => setModelCache(nextCache)}
        />
      )}
      {modelsManagerOpen && modelCache && (
        <ModelSetup
          mode="manager"
          cache={modelCache}
          sizes={modelSizes}
          initialModel={engine === "qwen" ? qwenModel : "chatterbox"}
          activeEngine={engine}
          activeQwenModel={qwenModel}
          onSelectEngine={(nextEngine, nextQwenModel) => {
            setEngine(nextEngine);
            if (nextQwenModel) setQwenModel(nextQwenModel);
          }}
          onClose={() => setModelsManagerOpen(false)}
          onReady={(model) => {
            if (model === "chatterbox") {
              setEngine("chatterbox");
            } else if (QWEN_BASE_MODELS.includes(model as QwenBaseModelKey)) {
              setEngine("qwen");
              setQwenModel(model as QwenBaseModelKey);
            }
            setModelCache((cache) => cache && { ...cache, [model]: true });
            setModelsManagerOpen(false);
          }}
          onCacheUpdated={(nextCache) => setModelCache(nextCache)}
        />
      )}
      <VoiceDesignModal
        open={voiceDesignTag !== null}
        targetTag={voiceDesignTag}
        voicesDir={voiceFolder}
        modelCache={modelCache}
        onCacheUpdated={(nextCache) => setModelCache(nextCache)}
        onModelReady={(modelKey) =>
          setModelCache((cache) => (cache ? { ...cache, [modelKey]: true } : cache))
        }
        onSaved={async (savedPath, tag) => {
          await refreshSavedVoices();
          if (tag) {
            setMapping((prev) => ({ ...prev, [tag]: savedPath }));
          }
        }}
        onClose={() => setVoiceDesignTag(null)}
      />
      {denoiseOpen && (
        <div className="modal-backdrop" onClick={() => !denoiseBusy && setDenoiseOpen(false)}>
          <div className="modal-card voice-design-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
              <div className="modal-title-group">
                <h3>Убрать шум (DPDFNet2)</h3>
              </div>
              <button
                className="btn-ghost btn-sm"
                disabled={denoiseBusy}
                onClick={() => setDenoiseOpen(false)}
                type="button"
              >
                Закрыть
              </button>
            </div>
            <div className="vd-body">
              <p className="vd-hint">
                Очистка голосового сэмпла от фонового шума на CPU (DPDFNet2, 48 кГц). Оригинал сохраняется, рядом создаётся копия <code>*_clean.wav</code>.
              </p>
              <label className="vd-field">
                <span>Голосовой сэмпл</span>
                <select
                  value={denoiseSamplePath}
                  disabled={denoiseBusy || voices.length === 0}
                  onChange={(e) => {
                    setDenoiseSamplePath(e.target.value);
                    setDenoiseResult(null);
                    setDenoiseError(null);
                  }}
                >
                  {voices.length === 0 && <option value="">Нет загруженных сэмплов</option>}
                  {voices.map((v) => (
                    <option key={v.path} value={v.path}>
                      {v.name}{v.quality ? ` (${v.quality.status.toUpperCase()}, SNR ${v.quality.snr_db} дБ)` : ""}
                    </option>
                  ))}
                </select>
              </label>
              {denoiseError && <div className="error-banner">{denoiseError}</div>}
              {denoiseResult && (
                <div className="vd-hint" style={{ color: "#4ade80" }}>
                  Готово: <code>{denoiseResult.output_path.split("/").pop()}</code>
                  {denoiseResult.before_quality && denoiseResult.quality && (
                    <> · SNR: {denoiseResult.before_quality.snr_db} дБ → {denoiseResult.quality.snr_db} дБ</>
                  )}
                </div>
              )}
            </div>
            <div className="vd-footer">
              <div className="vd-hint">
                {modelCache?.dpdfnet2
                  ? "Модель DPDFNet2 скачана и готова."
                  : "При первом запуске модель (~8 МБ) скачается автоматически."}
              </div>
              <div className="vd-footer-actions">
                <button
                  className="btn-primary btn-sm"
                  disabled={!daemonReady || denoiseBusy || !denoiseSamplePath}
                  onClick={async () => {
                    setDenoiseBusy(true);
                    setDenoiseError(null);
                    setDenoiseResult(null);
                    try {
                      const res = await invoke<{
                        output_path: string;
                        before_quality?: VoiceSampleQuality;
                        quality?: VoiceSampleQuality;
                      }>("denoise_voice_sample", { samplePath: denoiseSamplePath });
                      setDenoiseResult(res);
                      setModelCache((cache) => (cache ? { ...cache, dpdfnet2: true } : cache));
                      await refreshSavedVoices();
                    } catch (e) {
                      setDenoiseError(String(e));
                    } finally {
                      setDenoiseBusy(false);
                    }
                  }}
                  type="button"
                >
                  {denoiseBusy ? "Очистка…" : "Очистить шум"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      {/* Top Studio Bar */}
      <header className="studio-topbar">
        <div className="brand">
          <div className="brand-mark">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
              <rect x="2" y="5" width="2" height="6" rx="1" fill="#38bdf8" />
              <rect x="6" y="2" width="2" height="12" rx="1" fill="#38bdf8" />
              <rect x="10" y="4" width="2" height="8" rx="1" fill="#7dd3fc" />
              <rect x="14" y="6" width="2" height="4" rx="1" fill="#7dd3fc" />
            </svg>
          </div>
          <span className="brand-name">RuVoice</span>
          <span className="brand-tag">MLX</span>
        </div>

        <div className="topbar-controls">
          <button className="folder-pill" disabled={demoActive || demoBusy} onClick={handlePickFolder} title={voiceFolder || "Выбрать папку"} type="button">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M2 4.5A1.5 1.5 0 013.5 3h2.8l1.2 1.5h5A1.5 1.5 0 0114 6v6a1.5 1.5 0 01-1.5 1.5h-9A1.5 1.5 0 012 12V4.5z" />
            </svg>
            <span className="folder-name">
              {voiceFolder ? folderShortName(voiceFolder) : "Выбрать голоса…"}
            </span>
            {voices.length > 0 && <span className="count-badge">{voices.length}</span>}
          </button>

          <select
            className="engine-select"
            aria-label="Выбор модели озвучивания"
            value={engine === "chatterbox" ? "chatterbox" : qwenModel}
            onChange={(e) => {
              const val = e.target.value;
              if (val === "__manage__") {
                setModelsManagerOpen(true);
                return;
              }
              if (val === "chatterbox") {
                setEngine("chatterbox");
              } else if (QWEN_BASE_MODELS.includes(val as QwenBaseModelKey)) {
                setEngine("qwen");
                setQwenModel(val as QwenBaseModelKey);
              }
            }}
          >
            {QWEN_BASE_MODELS.map((key) => (
              <option key={key} value={key}>
                {MODEL_LABELS[key]}{modelCache?.[key] ? " · скачана" : ""}
              </option>
            ))}
            <option value="chatterbox">
              {MODEL_LABELS.chatterbox}{modelCache?.chatterbox ? " · скачана" : ""}
            </option>
            <option value="__manage__">Управление моделями…</option>
          </select>
        </div>

        <div className="daemon-controls">
          <button className="btn-ghost btn-sm" onClick={handleOpenLog} title="Открыть лог демона" type="button">
            Лог
          </button>
          <div className={`daemon-badge ${daemonReady ? "ready" : "booting"}`} title={daemonError ?? daemonStatusMsg ?? undefined}>
            <span className="pulse-dot" />
            {daemonReady ? "MLX готов" : daemonStatusMsg ? "Настройка…" : "Запуск…"}
          </div>
        </div>
      </header>

      {!daemonReady && daemonStatusMsg && !daemonError && (
        <div className="top-info">{daemonStatusMsg}</div>
      )}
      {!daemonReady && daemonError && (
        <div className="top-alert">
          <span className="top-alert-text">{daemonError}</span>
          <div className="top-alert-actions">
            <button className="btn-ghost btn-sm" onClick={handleRestartDaemon} type="button">
              Повторить
            </button>
            <button className="btn-ghost btn-sm" onClick={handleOpenLog} type="button">
              Открыть лог
            </button>
          </div>
        </div>
      )}
      {scanError && <div className="top-alert"><span className="top-alert-text">{scanError}</span></div>}
      {(modelDownload?.status === "running" || modelDownload?.status === "cancelling") && (() => {
        const model = modelDownload.model ?? null;
        const total = modelDownload.total_bytes || (model ? modelSizes[model] ?? 0 : 0);
        const downloaded = modelDownload.downloaded_bytes ?? 0;
        const percent = total > 0 ? Math.min(100, Math.round((downloaded / total) * 100)) : null;
        const cancelling = modelDownload.status === "cancelling";
        return (
          <div className="download-banner" role="status">
            <div className="download-banner-head">
              <span className="download-banner-label">
                Скачивается модель{model ? ` ${MODEL_LABELS[model]}` : ""} · {formatBytes(downloaded)}
                {total > 0 ? ` / ${formatBytes(total)}` : ""}
                {percent !== null ? ` · ${percent}%` : ""}
              </span>
              <button
                className="btn-cancel btn-sm"
                type="button"
                disabled={cancelling}
                onClick={() => void handleCancelModelDownload()}
              >
                {cancelling ? "Отмена…" : "Отменить"}
              </button>
            </div>
            <div className="progress-track">
              <div
                className={`progress-fill ${percent === null ? "indeterminate" : ""}`}
                style={{ width: percent === null ? "100%" : `${percent}%` }}
              />
            </div>
          </div>
        );
      })()}

      {/* Main Split Workspace */}
      <main
        ref={workspaceRef}
        className="studio-workspace"
        style={{ gridTemplateColumns: `minmax(0, 1fr) 5px ${inspectorWidth}px` }}
      >
        {/* Left: Script Editor */}
        <section className="pane editor-pane">
          <div className="pane-bar">
            <div className="pane-title-group">
              <span className="pane-title">Сценарий</span>
              <span className="meta-chip">{segmentCount} сегм. · {text.length} симв.</span>
            </div>
            <div className="pane-actions">
              <button className="btn-ghost btn-sm" onClick={handleOpenTextFile} type="button">
                Открыть .txt
              </button>
              <button
                className={`btn-ghost btn-sm ${stressPreview !== null ? "active" : ""}`}
                disabled={!daemonReady || previewBusy || !text.trim()}
                onClick={handleShowStressPreview}
                type="button"
              >
                {previewBusy ? "Обработка…" : "Просмотреть ударения"}
              </button>
              <div className="v-divider" />
              <button
                className={`btn-ghost btn-sm ${uttPreviewBusy || uttPreviewPlaying ? "active" : ""}`}
                disabled={!daemonReady || (!uttPreviewPlaying && !uttPreviewBusy && !hasSelection)}
                onClick={handleUttPreview}
                title="Прослушать выделенный фрагмент текста (без сброса основной задачи)"
                type="button"
              >
                {uttPreviewBusy
                  ? `Отмена (${uttPreviewElapsed}с)`
                  : uttPreviewPlaying
                    ? "Стоп превью"
                    : "Прослушать"}
              </button>
              <div className="v-divider" />
              <button
                className="btn-ghost btn-sm"
                disabled={!daemonReady}
                onClick={() => handleOpenDictionary(false)}
                type="button"
              >
                Словарь{dictionaryEntries.length > 0 ? ` (${dictionaryEntries.length})` : ""}
              </button>
              <button
                className="btn-ghost btn-sm"
                disabled={!daemonReady || !text.trim()}
                onClick={() => handleOpenDictionary(true)}
                title="Добавить слово под курсором в словарь"
                type="button"
              >
                В словарь
              </button>
              <div className="v-divider" />
              <button
                className="btn-ghost btn-sm"
                disabled={!text.trim()}
                onClick={handleToggleAcuteAtCursor}
                title="Поставить или убрать ударение на выбранной гласной (U+0301)"
                type="button"
              >
                а́ Ударение
              </button>
              <button className="btn-ghost btn-sm" onClick={() => insertSnippet("voice")} type="button">
                + [voice]
              </button>
              <button
                className="btn-ghost btn-sm"
                disabled={!text.trim()}
                onClick={handleAutoMarkup}
                title="Автоматически разметить диалоги на [narrator], [voice1], [voice2]"
                type="button"
              >
                Авторазметка
              </button>
              <button className="btn-ghost btn-sm" onClick={() => insertSnippet("pause")} type="button">
                + &lt;pause&gt;
              </button>
              <label className="pause-control" title="Пауза по умолчанию при смене диктора">
                <span>Пауза</span>
                <input
                  type="number"
                  min={0}
                  max={5}
                  step={0.05}
                  value={speakerChangePause}
                  onChange={(e) => setSpeakerChangePause(Math.min(5, Math.max(0, Number(e.target.value) || 0)))}
                />
                <span className="unit">с</span>
              </label>
            </div>
          </div>

          {SPEECH_MARKS.some((m) => m.supportedEngines.includes(engine)) && (
            <div className="editor-marks-bar" aria-label="Маркеры речи">
              <span className="marks-bar-label">Маркеры:</span>
              {SPEECH_MARKS.filter((m) => m.supportedEngines.includes(engine)).map((mark) => (
                <button
                  key={mark.tag}
                  className="btn-ghost btn-sm mark-btn mark-supported"
                  onClick={() => insertSnippet(mark.tag)}
                  title={`${mark.label} — поддерживается движком ${engine}`}
                  type="button"
                >
                  {mark.tag}
                </button>
              ))}
            </div>
          )}

          <div className="editor-split">
            <textarea
              ref={editorRef}
              className="script-textarea"
              value={text}
              onChange={(e) => {
                const nextVal = e.target.value;
                setText(nextVal);
                if (stressPreview !== null && daemonReady) {
                  if (stressRefreshTimerRef.current !== null) {
                    window.clearTimeout(stressRefreshTimerRef.current);
                  }
                  stressRefreshTimerRef.current = window.setTimeout(() => {
                    stressRefreshTimerRef.current = null;
                    void refreshStressPreview(nextVal, false);
                  }, 250);
                }
                updateSelectionState();
              }}
              onScroll={() => syncScroll("editor")}
              onSelect={updateSelectionState}
              onKeyUp={updateSelectionState}
              onMouseUp={updateSelectionState}
              spellCheck={false}
              placeholder="Вставьте русский текст. Для нескольких дикторов используйте [voice1] и <pause=0.8>."
            />

            {stressPreview !== null && (
              <div className="stress-pane">
                <div className="stress-drawer-head">
                  <span>Препроцессинг ({engine})</span>
                  <button className="btn-link" onClick={() => setStressPreview(null)} type="button">
                    Закрыть
                  </button>
                </div>
                <pre ref={stressPreRef} onScroll={() => syncScroll("stress")}>
                  {stressPreview}
                </pre>
              </div>
            )}
          </div>

          {parsed.errors.length > 0 && (
            <div className="inline-error">
              {parsed.errors.map((err, i) => (
                <div key={i}>
                  <strong>Строка {err.line}:</strong> {err.message}
                </div>
              ))}
            </div>
          )}
        </section>

        <div
          className="resizer-v"
          onMouseDown={startVerticalResize}
          title="Потяните влево или вправо для изменения ширины"
        />

        {/* Right: Roles & Generation Dock */}
        <aside className="pane inspector-pane">
          <div className="pane-bar">
            <span className="pane-title">Дикторы</span>
            <span className="meta-chip">{parsed.speakerTags.length}</span>
          </div>

          <div className="roles-scroll">
            {parsed.speakerTags.length === 0 ? (
              <div className="empty-hint">Введите текст слева, чтобы назначить голоса.</div>
            ) : voices.length === 0 ? (
              <div className="empty-hint">Выберите папку с .wav / .mp3 сэмплами в верхней панели.</div>
            ) : (
              parsed.speakerTags.map((tag, idx) => {
                const selectedPath = mapping[tag] ?? "";
                const selectedVoice = voices.find((v) => v.path === selectedPath);
                const accent = ROLE_COLORS[idx % ROLE_COLORS.length];
                const isPlaying = playingSamplePath === selectedPath && selectedPath !== "";

                return (
                  <div className="role-card" key={tag} style={{ borderLeftColor: accent }}>
                    <div className="role-card-head">
                      <button
                        type="button"
                        className="btn-voice-design"
                        onClick={() => setVoiceDesignTag(tag)}
                        title="Синтезировать новый голос по текстовому описанию"
                      >
                        Синтез голоса
                      </button>
                      <span className="role-name" style={{ color: accent }}>
                        {tag === "narrator" ? "narrator" : `<${tag}>`}
                      </span>
                      {tag === "narrator" && <span className="role-sub">вне тегов</span>}
                      {selectedVoice && engine === "qwen" && (
                        <span className={`tx-badge ${selectedVoice.has_transcript ? "has-tx" : ""}`}>
                          {selectedVoice.has_transcript ? ".txt" : "Whisper"}
                        </span>
                      )}
                      {selectedVoice?.quality && (
                        <span
                          className={`quality-badge quality-${selectedVoice.quality.status}`}
                          title={
                            `${selectedVoice.quality.duration_sec}с · SNR ${selectedVoice.quality.snr_db} дБ · Peak ${selectedVoice.quality.peak_db} dB\n` +
                            (selectedVoice.quality.issues.length > 0
                              ? `${selectedVoice.quality.issues.join("; ")}. ${selectedVoice.quality.advice}`
                              : selectedVoice.quality.advice)
                          }
                        >
                          {selectedVoice.quality.status === "ok"
                            ? "OK"
                            : selectedVoice.quality.status === "warn"
                              ? selectedVoice.quality.issues[0] || "Внимание"
                              : selectedVoice.quality.issues[0] || "Брак"}
                        </span>
                      )}
                    </div>

                    <div className="role-select-row">
                      <select
                        value={selectedPath}
                        onChange={(e) =>
                          setMapping((prev) => ({ ...prev, [tag]: e.target.value }))
                        }
                      >
                        <option value="">Выберите голос…</option>
                        {voices.map((v) => (
                          <option key={v.path} value={v.path}>
                            {v.name}
                          </option>
                        ))}
                      </select>

                      <button
                        className={`btn-sample-play ${isPlaying ? "playing" : ""}`}
                        disabled={!selectedPath}
                        onClick={() => selectedPath && handlePreviewSample(selectedPath)}
                        title="Прослушать сэмпл"
                        type="button"
                      >
                        {isPlaying ? (
                          <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor">
                            <rect x="3" y="3" width="10" height="10" rx="1.5" />
                          </svg>
                        ) : (
                          <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor">
                            <path d="M4 2.5l9 5.5-9 5.5V2.5z" />
                          </svg>
                        )}
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Pinned Generation & Progress Dock */}
          <div className="action-dock">
            {(generating || uttPreviewBusy || progressLabel) && (
              <div className="progress-card">
                <div className="progress-meta">
                  <span className="progress-label">
                    {uttPreviewBusy
                      ? `Генерация превью (${engine === "qwen" ? "Qwen3-TTS" : "Chatterbox"})…`
                      : progressLabel}
                  </span>
                  {(generating || uttPreviewBusy) && (
                    <span className="progress-pct">
                      {uttPreviewBusy
                        ? `${uttPreviewElapsed}с`
                        : progress?.stage === "loading_model"
                          ? `${elapsedSec}с`
                          : `${progressPercent}% · ${elapsedSec}с`}
                    </span>
                  )}
                </div>
                <div className="progress-track">
                  <div
                    className={`progress-fill ${
                      uttPreviewBusy ||
                      (generating &&
                        (progress?.stage === "loading_model" ||
                          progress?.stage === "preparing_voice" ||
                          (progress?.stage === "downloading_model" &&
                            !(progress?.total_bytes && progress.total_bytes > 0))))
                        ? "indeterminate"
                        : ""
                    }`}
                    style={{ width: generating ? `${progressPercent}%` : "100%" }}
                  />
                </div>
              </div>
            )}

            {genError && <div className="inline-error">{genError}</div>}

            {!generating && interruptedJob && daemonReady && (
              <button
                className="btn-ghost"
                type="button"
                onClick={handleResume}
              >
                {interruptedJob.totalSegments > 0
                  ? `Продолжить с ${Math.min(interruptedJob.completedSegments + 1, interruptedJob.totalSegments)}-й из ${interruptedJob.totalSegments}`
                  : "Продолжить прерванную генерацию"}
              </button>
            )}

            {!generating && missingTags.length > 0 && voices.length > 0 && (
              <div className="dock-hint">
                Назначьте голос для: {missingTags.join(", ")}
              </div>
            )}

            {!generating && modelCache && (!modelCache[engine] || (needsWhisperPrep && !modelCache.whisper)) && (
              <button
                className="btn-ghost"
                type="button"
                onClick={() => setSetupModel(modelCache[engine] ? "whisper" : engine)}
              >
                {modelCache[engine] ? "Подготовить голос с Whisper…" : "Скачать модель…"}
              </button>
            )}

            {!generating && needsWhisperPrep && !demoActive && (
              <button className="btn-ghost btn-sm" type="button" onClick={refreshSavedVoices}>Обновить список голосов</button>
            )}

            {generating ? (
              <button
                className="btn-cancel"
                disabled={cancelling}
                onClick={handleCancel}
                type="button"
              >
                {cancelling ? "Останавливаем…" : "Отменить генерацию"}
              </button>
            ) : (
              <button
                className="btn-generate"
                disabled={!canGenerate}
                onClick={handleGenerate}
                type="button"
              >
                Озвучить
              </button>
            )}

            <button
              className="btn-ghost btn-clear-cache"
              disabled={generating || cacheClearing || !daemonReady || !result}
              onClick={handleClearVoiceCache}
              title={
                hasSelection
                  ? "Сбросить кэш только для выделенного фрагмента"
                  : "Сбросить весь кэш озвучки и предпрослушивания"
              }
              type="button"
            >
              {cacheClearing
                ? "Очищаем…"
                : hasSelection
                  ? "Очистить кэш фрагмента"
                  : "Очистить кэш озвучки"}
            </button>
          </div>
        </aside>
      </main>

      {/* Bottom Transport Dock */}
      <footer
        ref={dockRef}
        className="transport-dock"
        style={dockHeight !== null ? { height: dockHeight } : undefined}
      >
        <div
          className="resizer-h"
          onMouseDown={startDockResize}
          title="Потяните вверх или вниз для изменения высоты панели плеера"
        />
        <div className="transport-body">
          {result ? (
            <MiniPlayer
              jobId={result.job_id}
              wavPath={result.wav_path}
              trackVersion={trackVersion}
              durationMs={result.duration_ms}
              segments={playerSegments(result)}
              peaks={peaks}
              onExport={handleExport}
              onExportUtterances={(index) => handleExport("utterances", index)}
              onExportPipeline={() => setPipelineOpen(true)}
              canExport={canExport}
              canExportUtterances={canExport && Boolean(result.utterances?.length)}
              exporting={exporting}
            />
          ) : (
            <div className="transport-empty">
              <span className="transport-dot" />
              Готовый трек с волноформой и спектром появится здесь после генерации
            </div>
          )}
        </div>
      </footer>

      {dictOpen && (
        <DictionaryModal
          entries={dictionaryEntries}
          unknownWords={unknownWords}
          initialWord={dictInitialWord}
          onSave={handleSaveDictionary}
          onClose={() => setDictOpen(false)}
        />
      )}
      {mcpOpen && <McpModal onClose={() => setMcpOpen(false)} />}
      {licensesOpen && <LicensesModal onClose={() => setLicensesOpen(false)} />}
      {pendingConsentAction && voiceFolder && (
        <CloneConsentModal
          voiceFolder={voiceFolder}
          onCancel={() => setPendingConsentAction(null)}
          onConfirm={async () => {
            try {
              await invoke("grant_clone_consent", { voiceFolder });
              grantCloneConsent(voiceFolder);
              const action = pendingConsentAction;
              setPendingConsentAction(null);
              action();
            } catch (e) {
              setGenError(String(e));
            }
          }}
        />
      )}
      {pipelineOpen && (
        <div className="modal-backdrop" onClick={() => setPipelineOpen(false)}>
          <div className="modal-card dict-modal" onClick={(e) => e.stopPropagation()}>
            <div className="dict-head">
              <h3>Экспорт в пайплайн (Ren'Py / SRT / CSV / JSON)</h3>
              <button className="btn-ghost" type="button" onClick={() => setPipelineOpen(false)}>
                Закрыть
              </button>
            </div>
            <div className="dict-form">
              <div className="dict-section-title">Шаблон имени файла реплики:</div>
              <input
                type="text"
                value={pipelineTemplate}
                onChange={(e) => setPipelineTemplate(e.target.value)}
                placeholder="utt_{index:04d}_{speaker}"
              />
              <label className="dict-stem-check">
                <input
                  type="checkbox"
                  checked={pipelineLufs}
                  onChange={(e) => setPipelineLufs(e.target.checked)}
                />
                Нормализовать громкость до −16 LUFS (общий gain для всех реплик)
              </label>
            </div>
            <div className="dict-footer">
              <button
                className="btn-primary"
                type="button"
                disabled={exporting}
                onClick={handleExportPipeline}
              >
                {exporting ? "Экспорт…" : "Выбрать папку и экспортировать"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
