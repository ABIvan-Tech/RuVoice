import React, { useEffect, useRef, useState } from "react";
import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { formatBytes, ModelCache, VoiceDesignModelKey } from "./ModelSetup";

interface DownloadState {
  model?: string | null;
  status: "idle" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
  downloaded_bytes?: number;
  total_bytes?: number;
  error?: string | null;
}

interface VoiceDesignResult {
  wav_path: string;
  text: string;
  duration_ms: number;
  sample_rate: number;
}

interface SaveVoiceResult {
  saved: boolean;
  path: string | null;
}

interface VoiceDesignModalProps {
  open: boolean;
  targetTag: string | null;
  voicesDir: string;
  modelCache: ModelCache | null;
  onCacheUpdated: (cache: ModelCache) => void;
  onModelReady: (model: VoiceDesignModelKey) => void;
  onSaved: (savedPath: string, targetTag: string | null) => Promise<void> | void;
  onClose: () => void;
}

const VOICE_DESIGN_MODELS: {
  key: VoiceDesignModelKey;
  label: string;
  shortName: string;
  isCustom?: boolean;
}[] = [
  {
    key: "custom_06b_8bit",
    label: "Пресетные голоса · Qwen3-TTS-0.6B-CustomVoice-8bit · ~2.0 ГБ",
    shortName: "Qwen3-TTS-0.6B-CustomVoice-8bit",
    isCustom: true,
  },
  {
    key: "custom_17b_8bit",
    label: "Пресетные голоса · Qwen3-TTS-1.7B-CustomVoice-8bit · ~3.1 ГБ",
    shortName: "Qwen3-TTS-1.7B-CustomVoice-8bit",
    isCustom: true,
  },
  {
    key: "custom_17b_bf16",
    label: "Пресетные голоса · Qwen3-TTS-1.7B-CustomVoice-bf16 · ~4.5 ГБ",
    shortName: "Qwen3-TTS-1.7B-CustomVoice-bf16",
    isCustom: true,
  },
  {
    key: "voice_design",
    label: "По описанию · Qwen3-TTS-1.7B-VoiceDesign-8bit · ~3.1 ГБ",
    shortName: "Qwen3-TTS-1.7B-VoiceDesign-8bit",
  },
  {
    key: "voice_design_bf16",
    label: "По описанию · Qwen3-TTS-1.7B-VoiceDesign-bf16 · ~4.5 ГБ",
    shortName: "Qwen3-TTS-1.7B-VoiceDesign-bf16",
  },
  {
    key: "voice_design_6bit",
    label: "По описанию · Qwen3-TTS-1.7B-VoiceDesign-6bit · ~2.7 ГБ",
    shortName: "Qwen3-TTS-1.7B-VoiceDesign-6bit",
  },
  {
    key: "voice_design_4bit",
    label: "По описанию · Qwen3-TTS-1.7B-VoiceDesign-4bit · ~2.3 ГБ",
    shortName: "Qwen3-TTS-1.7B-VoiceDesign-4bit",
  },
];

const CUSTOM_SPEAKERS = [
  { value: "ryan", label: "Ryan (мужской)" },
  { value: "aiden", label: "Aiden (мужской)" },
  { value: "dylan", label: "Dylan (мужской)" },
  { value: "eric", label: "Eric (мужской)" },
  { value: "uncle_fu", label: "Uncle_Fu (мужской, зрелый)" },
  { value: "vivian", label: "Vivian (женский)" },
  { value: "serena", label: "Serena (женский)" },
  { value: "ono_anna", label: "Ono_Anna (женский)" },
  { value: "sohee", label: "Sohee (женский)" },
];

const isVoiceDesignKey = (m: string | null | undefined): m is VoiceDesignModelKey =>
  m === "voice_design" ||
  m === "voice_design_4bit" ||
  m === "voice_design_6bit" ||
  m === "voice_design_bf16" ||
  m === "custom_06b_8bit" ||
  m === "custom_17b_8bit" ||
  m === "custom_17b_bf16";

const DEFAULT_TEXT = "Когда солнце скрылось за лесом, на старой станции зажёгся одинокий фонарь.";
const DEFAULT_LANGUAGE = "auto";
const DEFAULT_TEMPERATURE = 0.9;
const DEFAULT_MAX_TOKENS = 8192;
const DEFAULT_TOP_K = 50;
const DEFAULT_TOP_P = 1.0;
const DEFAULT_REPETITION_PENALTY = 1.05;
const DEFAULT_VERBOSE = false;
const DEFAULT_STREAM = false;
const DEFAULT_STREAMING_INTERVAL = 2.0;

const LANGUAGE_OPTIONS = [
  { value: "auto", label: "auto (по умолчанию)" },
  { value: "russian", label: "russian (Русский)" },
  { value: "english", label: "english (English)" },
  { value: "chinese", label: "chinese (中文)" },
  { value: "german", label: "german (Deutsch)" },
  { value: "french", label: "french (Français)" },
  { value: "spanish", label: "spanish (Español)" },
  { value: "italian", label: "italian (Italiano)" },
  { value: "portuguese", label: "portuguese (Português)" },
  { value: "japanese", label: "japanese (日本語)" },
  { value: "korean", label: "korean (한국어)" },
];

const TEMPERATURE_OPTIONS = [0.3, 0.5, 0.7, 0.9, 1.0, 1.2];
const MAX_TOKENS_OPTIONS = [1024, 2048, 4096, 8192];
const TOP_K_OPTIONS = [10, 20, 40, 50, 80, 100];
const TOP_P_OPTIONS = [0.7, 0.85, 0.9, 0.95, 1.0];
const REPETITION_PENALTY_OPTIONS = [1.0, 1.05, 1.1, 1.2, 1.3];
const STREAMING_INTERVAL_OPTIONS = [0.5, 1.0, 2.0, 3.0, 5.0];

export const VoiceDesignModal: React.FC<VoiceDesignModalProps> = ({
  open,
  targetTag,
  voicesDir,
  modelCache,
  onCacheUpdated,
  onModelReady,
  onSaved,
  onClose,
}) => {
  const [selectedModel, setSelectedModel] = useState<VoiceDesignModelKey>("voice_design");
  const [speaker, setSpeaker] = useState("ryan");
  const [text, setText] = useState(DEFAULT_TEXT);
  const [instruct, setInstruct] = useState("");
  const [language, setLanguage] = useState(DEFAULT_LANGUAGE);
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE);
  const [maxTokens, setMaxTokens] = useState(DEFAULT_MAX_TOKENS);
  const [topK, setTopK] = useState(DEFAULT_TOP_K);
  const [topP, setTopP] = useState(DEFAULT_TOP_P);
  const [repetitionPenalty, setRepetitionPenalty] = useState(DEFAULT_REPETITION_PENALTY);
  const [verbose, setVerbose] = useState(DEFAULT_VERBOSE);
  const [stream, setStream] = useState(DEFAULT_STREAM);
  const [streamingInterval, setStreamingInterval] = useState(DEFAULT_STREAMING_INTERVAL);

  const [download, setDownload] = useState<DownloadState | null>(null);
  const [generating, setGenerating] = useState(false);
  const [synthesizing, setSynthesizing] = useState(false);
  const [synthElapsedSec, setSynthElapsedSec] = useState(0);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VoiceDesignResult | null>(null);
  const [resultVersion, setResultVersion] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playTimeSec, setPlayTimeSec] = useState(0);

  const [deleting, setDeleting] = useState(false);

  const cancelledRef = useRef(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const onModelReadyRef = useRef(onModelReady);
  onModelReadyRef.current = onModelReady;

  const modelReady = Boolean(modelCache?.[selectedModel]);

  useEffect(() => {
    if (!open) return;
    cancelledRef.current = false;
    setError(null);
    let active = true;
    const syncDownload = async () => {
      try {
        const st = await invoke<DownloadState>("get_model_download");
        if (!active) return;
        if (isVoiceDesignKey(st.model)) {
          setDownload(st);
          if (st.status === "completed") {
            onModelReadyRef.current(st.model);
          }
        }
      } catch {
        // ignore transient polling errors
      }
    };
    void syncDownload();
    const timer = window.setInterval(syncDownload, 700);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [open]);

  useEffect(() => {
    if (!synthesizing) {
      setSynthElapsedSec(0);
      return;
    }
    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      setSynthElapsedSec((Date.now() - startedAt) / 1000);
    }, 200);
    return () => window.clearInterval(timer);
  }, [synthesizing]);

  if (!open) return null;

  const isDownloading =
    isVoiceDesignKey(download?.model) &&
    (download.status === "running" || download.status === "cancelling");

  const activeDownloadModel = isVoiceDesignKey(download?.model)
    ? download.model
    : selectedModel;

  const resetDefaults = () => {
    setLanguage(DEFAULT_LANGUAGE);
    setTemperature(DEFAULT_TEMPERATURE);
    setMaxTokens(DEFAULT_MAX_TOKENS);
    setTopK(DEFAULT_TOP_K);
    setTopP(DEFAULT_TOP_P);
    setRepetitionPenalty(DEFAULT_REPETITION_PENALTY);
    setVerbose(DEFAULT_VERBOSE);
    setStream(DEFAULT_STREAM);
    setStreamingInterval(DEFAULT_STREAMING_INTERVAL);
  };

  const waitForVoiceDesignDownload = async (modelKey: VoiceDesignModelKey): Promise<boolean> => {
    try {
      setDownload(await invoke<DownloadState>("start_model_download", { model: modelKey }));
    } catch (e) {
      const current = await invoke<DownloadState>("get_model_download").catch(() => null);
      if (current && current.model === modelKey && (current.status === "running" || current.status === "cancelling")) {
        setDownload(current);
      } else {
        throw e;
      }
    }
    while (!cancelledRef.current) {
      await new Promise((r) => setTimeout(r, 700));
      if (cancelledRef.current) return false;
      const st = await invoke<DownloadState>("get_model_download");
      setDownload(st);
      if (st.model !== modelKey) continue;
      if (st.status === "completed") {
        onModelReadyRef.current(modelKey);
        return true;
      }
      if (st.status === "cancelled") {
        setDownload(null);
        return false;
      }
      if (st.status === "failed") {
        throw new Error(st.error || "Загрузка модели VoiceDesign не завершена");
      }
    }
    return false;
  };

  const handleCancelDownload = async () => {
    try {
      const st = await invoke<DownloadState>("cancel_model_download");
      setDownload(st);
    } catch (e) {
      setError(String(e));
    }
  };

  const handleDownloadOnly = async () => {
    setError(null);
    setGenerating(true);
    try {
      await waitForVoiceDesignDownload(selectedModel);
    } catch (e) {
      setError(String(e));
    } finally {
      setGenerating(false);
    }
  };

  const handleDeleteModel = async () => {
    setError(null);
    setDeleting(true);
    try {
      const res = await invoke<{ model_cache?: ModelCache }>("delete_model_cache", {
        model: selectedModel,
      });
      if (res.model_cache) {
        onCacheUpdated(res.model_cache);
      }
      if (download?.model === selectedModel) {
        setDownload(null);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setDeleting(false);
    }
  };

  const handleGenerate = async () => {
    const cleanText = text.trim();
    const cleanInstruct = instruct.trim();
    const isCustom = selectedModel.startsWith("custom_");
    if (!cleanText) {
      setError("Введите текст для озвучки образца.");
      return;
    }
    if (!isCustom && !cleanInstruct) {
      setError("Опишите характеристики нового голоса (поле «Описание голоса»).");
      return;
    }

    setError(null);
    setGenerating(true);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    setIsPlaying(false);
    setPlayTimeSec(0);
    try {
      if (!modelReady) {
        const ok = await waitForVoiceDesignDownload(selectedModel);
        if (!ok) return;
      }
      setSynthesizing(true);
      const res = await invoke<VoiceDesignResult>("generate_voice_design", {
        text: cleanText,
        instruct: cleanInstruct,
        modelKey: selectedModel,
        speaker: isCustom ? speaker : "",
        language,
        temperature,
        maxTokens,
        topK,
        topP,
        repetitionPenalty,
        verbose,
        stream,
        streamingInterval,
      });
      if (cancelledRef.current) return;
      setResult(res);
      setResultVersion((v) => v + 1);
      setPlayTimeSec(0);
    } catch (e) {
      setError(String(e));
    } finally {
      setSynthesizing(false);
      setGenerating(false);
    }
  };

  const toggleResultPlay = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (isPlaying) {
      el.pause();
      setIsPlaying(false);
    } else {
      try {
        await el.play();
        setIsPlaying(true);
      } catch (e) {
        setError(`Не удалось воспроизвести образец: ${String(e)}`);
      }
    }
  };

  const handleSave = async () => {
    if (!result) return;
    setError(null);
    setSaving(true);
    try {
      const defaultName =
        targetTag && targetTag !== "narrator" ? targetTag : "new_voice";
      const res = await invoke<SaveVoiceResult>("save_generated_voice", {
        wavPath: result.wav_path,
        text: result.text,
        defaultDir: voicesDir || null,
        defaultName,
      });
      if (res.saved && res.path) {
        await onSaved(res.path, targetTag);
        onClose();
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setSaving(false);
    }
  };

  const handleClose = () => {
    cancelledRef.current = true;
    if (audioRef.current) {
      audioRef.current.pause();
    }
    setIsPlaying(false);
    onClose();
  };

  const totalBytes = download?.total_bytes ?? 0;
  const downloadedBytes = download?.downloaded_bytes ?? 0;

  const selectedMeta =
    VOICE_DESIGN_MODELS.find((m) => m.key === selectedModel) ?? VOICE_DESIGN_MODELS[0];
  const activeDownloadMeta =
    VOICE_DESIGN_MODELS.find((m) => m.key === activeDownloadModel) ?? selectedMeta;

  return (
    <div className="modal-backdrop" onClick={handleClose}>
      <div className="modal-card voice-design-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-group">
            <h3>
              Синтез голоса
              {targetTag ? (
                <span className="vd-target-badge">
                  {targetTag === "narrator" ? "narrator" : `<${targetTag}>`}
                </span>
              ) : null}
            </h3>
            <span className="modal-subtitle">
              {selectedMeta.shortName} · {modelReady ? "модель готова" : "не скачана"}
            </span>
          </div>
          <button
            className="btn-ghost"
            onClick={handleClose}
            type="button"
            disabled={saving}
          >
            Закрыть
          </button>
        </div>

        <div className="vd-body">
          <div className="vd-field">
            <label htmlFor="vd-model">Модель Qwen3-TTS VoiceDesign</label>
            <div className="vd-model-row">
              <select
                id="vd-model"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value as VoiceDesignModelKey)}
                disabled={generating || saving || deleting || isDownloading}
              >
                {VOICE_DESIGN_MODELS.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.label}{modelCache?.[m.key] ? " · скачана" : ""}
                  </option>
                ))}
              </select>
              {modelReady ? (
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  onClick={handleDeleteModel}
                  disabled={generating || saving || deleting || isDownloading}
                  title="Удалить эту модель из локального кэша (~/.cache/huggingface)"
                >
                  {deleting ? "Удаление…" : "Удалить"}
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={handleDownloadOnly}
                  disabled={generating || saving || deleting || isDownloading}
                >
                  Скачать
                </button>
              )}
            </div>
          </div>

          {selectedMeta.isCustom && (
            <div className="vd-field">
              <label htmlFor="vd-speaker">Предустановленный диктор (<code>speaker</code>)</label>
              <select
                id="vd-speaker"
                value={speaker}
                onChange={(e) => setSpeaker(e.target.value)}
                disabled={generating || saving}
              >
                {CUSTOM_SPEAKERS.map((sp) => (
                  <option key={sp.value} value={sp.value}>
                    {sp.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="vd-field">
            <label htmlFor="vd-instruct">
              {selectedMeta.isCustom
                ? <>Стиль / эмоция (<code>instruct</code>, опционально; 0.6B игнорирует)</>
                : <>Описание голоса (<code>instruct</code>, на английском или китайском) *</>}
            </label>
            <textarea
              id="vd-instruct"
              rows={2}
              value={instruct}
              onChange={(e) => setInstruct(e.target.value)}
              placeholder={
                selectedMeta.isCustom
                  ? "Например: Calm and confident tone (только для 1.7B CustomVoice)"
                  : "Например: Deep low male bass voice with a slight rasp, calm confident tone, clear diction"
              }
              disabled={generating || saving || selectedModel === "custom_06b_8bit"}
            />
            {!selectedMeta.isCustom && (
              <span className="vd-hint">
                Qwen3-TTS VoiceDesign обучалась на EN/ZH инструкциях — русский текст в <code>instruct</code> модель игнорирует и выдаёт голос по умолчанию.
              </span>
            )}
          </div>

          <div className="vd-field">
            <label htmlFor="vd-text">
              Текст для озвучки образца (<code>text</code>)
            </label>
            <textarea
              id="vd-text"
              rows={2}
              value={text}
              onChange={(e) => setText(e.target.value)}
              disabled={generating || saving}
            />
          </div>

          <div className="vd-section-head">
            <span>Параметры генерации (по умолчанию — настройки модели)</span>
            <button
              type="button"
              className="btn-link-reset"
              onClick={resetDefaults}
              disabled={generating || saving}
            >
              Сбросить по умолчанию
            </button>
          </div>

          <div className="vd-grid">
            <label className="vd-control">
              <span>Язык (<code>language</code>)</span>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                disabled={generating || saving}
              >
                {LANGUAGE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Температура (<code>temperature</code>)</span>
              <select
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                disabled={generating || saving}
              >
                {TEMPERATURE_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val}{val === DEFAULT_TEMPERATURE ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Макс. токенов (<code>max_tokens</code>)</span>
              <select
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                disabled={generating || saving}
              >
                {MAX_TOKENS_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val}{val === DEFAULT_MAX_TOKENS ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Top-K (<code>top_k</code>)</span>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                disabled={generating || saving}
              >
                {TOP_K_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val}{val === DEFAULT_TOP_K ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Top-P (<code>top_p</code>)</span>
              <select
                value={topP}
                onChange={(e) => setTopP(Number(e.target.value))}
                disabled={generating || saving}
              >
                {TOP_P_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val.toFixed(2).replace(/\.00$/, ".0")}{val === DEFAULT_TOP_P ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Штраф повторов (<code>repetition_penalty</code>)</span>
              <select
                value={repetitionPenalty}
                onChange={(e) => setRepetitionPenalty(Number(e.target.value))}
                disabled={generating || saving}
              >
                {REPETITION_PENALTY_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val}{val === DEFAULT_REPETITION_PENALTY ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="vd-control">
              <span>Интервал стриминга (<code>streaming_interval</code>)</span>
              <select
                value={streamingInterval}
                onChange={(e) => setStreamingInterval(Number(e.target.value))}
                disabled={generating || saving}
              >
                {STREAMING_INTERVAL_OPTIONS.map((val) => (
                  <option key={val} value={val}>
                    {val} с{val === DEFAULT_STREAMING_INTERVAL ? " (по умолч.)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <div className="vd-checks">
              <label className="vd-check">
                <input
                  type="checkbox"
                  checked={stream}
                  onChange={(e) => setStream(e.target.checked)}
                  disabled={generating || saving}
                />
                <span><code>stream</code></span>
              </label>
              <label className="vd-check">
                <input
                  type="checkbox"
                  checked={verbose}
                  onChange={(e) => setVerbose(e.target.checked)}
                  disabled={generating || saving}
                />
                <span><code>verbose</code></span>
              </label>
            </div>
          </div>

          {isDownloading && (
            <div className="vd-download-box">
              <div className="vd-download-row">
                <span>
                  Скачивание {activeDownloadMeta.shortName} · {formatBytes(downloadedBytes)}
                  {totalBytes ? ` / ${formatBytes(totalBytes)}` : ""}
                </span>
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  onClick={handleCancelDownload}
                  disabled={download?.status === "cancelling"}
                >
                  {download?.status === "cancelling" ? "Отмена…" : "Отменить"}
                </button>
              </div>
              <progress
                value={totalBytes ? Math.min(downloadedBytes, totalBytes) : undefined}
                max={totalBytes || undefined}
              />
            </div>
          )}

          {synthesizing && !isDownloading && (
            <div className="vd-download-box">
              <div className="vd-download-row">
                <span>
                  Синтез голоса (Qwen3-TTS VoiceDesign) · {synthElapsedSec.toFixed(1)} с
                </span>
                <span className="vd-result-note">
                  Первый запуск подгружает модель в Metal GPU
                </span>
              </div>
              <progress />
            </div>
          )}

          {error && (
            <div className="vd-error" role="alert">
              {error}
            </div>
          )}

          {result && (
            <div className="vd-result-box">
              <div className="vd-result-head">
                <span>Готово · {(result.duration_ms / 1000).toFixed(1)} с</span>
                <span className="vd-result-note">
                  После сохранения будет создан WAV + одноимённый TXT
                </span>
              </div>
              <div className="vd-player">
                <button
                  type="button"
                  className="btn-play-round"
                  onClick={toggleResultPlay}
                  title={isPlaying ? "Пауза" : "Прослушать образец"}
                >
                  {isPlaying ? (
                    <svg width="13" height="13" viewBox="0 0 16 16" fill="currentColor">
                      <rect x="3" y="2" width="4" height="12" rx="1" />
                      <rect x="9" y="2" width="4" height="12" rx="1" />
                    </svg>
                  ) : (
                    <svg width="13" height="13" viewBox="0 0 16 16" fill="currentColor">
                      <path d="M4 2.5l9 5.5-9 5.5V2.5z" />
                    </svg>
                  )}
                </button>
                <input
                  type="range"
                  className="vd-player-range"
                  min={0}
                  max={Math.max(0.1, result.duration_ms / 1000)}
                  step={0.05}
                  value={Math.min(playTimeSec, result.duration_ms / 1000)}
                  onChange={(e) => {
                    const t = Number(e.target.value);
                    setPlayTimeSec(t);
                    if (audioRef.current) {
                      audioRef.current.currentTime = t;
                    }
                  }}
                />
                <span className="vd-player-time">
                  {playTimeSec.toFixed(1)} / {(result.duration_ms / 1000).toFixed(1)} с
                </span>
              </div>
              <audio
                key={resultVersion}
                ref={audioRef}
                autoPlay
                src={`${convertFileSrc(result.wav_path)}?v=${resultVersion}`}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                onEnded={() => {
                  setIsPlaying(false);
                  setPlayTimeSec(0);
                }}
                onTimeUpdate={(e) => setPlayTimeSec(e.currentTarget.currentTime)}
              />
            </div>
          )}
        </div>

        <div className="modal-footer vd-footer">
          <button
            type="button"
            className="btn-ghost"
            onClick={handleClose}
            disabled={saving}
          >
            Отмена
          </button>
          <div className="vd-footer-actions">
            {result && (
              <button
                type="button"
                className="btn-secondary"
                onClick={handleSave}
                disabled={generating || saving}
              >
                {saving ? "Сохранение…" : "Сохранить голос…"}
              </button>
            )}
            <button
              type="button"
              className="btn-generate"
              onClick={handleGenerate}
              disabled={generating || saving}
            >
              {isDownloading
                ? "Скачивание модели…"
                : generating
                  ? "Синтез…"
                  : result
                    ? "Перегенерировать"
                    : "Сгенерировать"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
