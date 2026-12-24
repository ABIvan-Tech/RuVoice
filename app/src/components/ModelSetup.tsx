import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { QWEN_BASE_MODELS, type EngineKind, type QwenBaseModelKey } from "../lib/settings";

export type VoiceDesignModelKey =
  | "voice_design"
  | "voice_design_4bit"
  | "voice_design_6bit"
  | "voice_design_bf16"
  | "custom_06b_8bit"
  | "custom_17b_8bit"
  | "custom_17b_bf16";
export type ModelName = EngineKind | QwenBaseModelKey | "whisper" | "dpdfnet2" | VoiceDesignModelKey;
export type ModelCache = Partial<Record<ModelName, boolean>> & Record<EngineKind | "whisper", boolean>;

export interface Download {
  model?: ModelName | null;
  status: "idle" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
  downloaded_bytes?: number;
  total_bytes?: number;
  error?: string | null;
}

export const MODEL_LABELS: Record<ModelName, string> = {
  qwen: "Qwen3-TTS 1.7B RU stress (bf16)",
  qwen_ru_8bit: "Qwen3-TTS 1.7B RU stress (8bit)",
  qwen_ru_4bit: "Qwen3-TTS 1.7B RU stress (4bit)",
  qwen_17b_base_bf16: "Qwen3-TTS 1.7B Base (bf16)",
  qwen_17b_base_8bit: "Qwen3-TTS 1.7B Base (8bit)",
  qwen_17b_base_6bit: "Qwen3-TTS 1.7B Base (6bit)",
  qwen_17b_base_4bit: "Qwen3-TTS 1.7B Base (4bit)",
  qwen_06b_base_8bit: "Qwen3-TTS 0.6B Base (8bit)",
  chatterbox: "Chatterbox Multilingual v3",
  whisper: "Whisper large-v3-turbo",
  dpdfnet2: "DPDFNet2 (шумодав 48 кГц)",
  voice_design: "Qwen3-TTS-1.7B-VoiceDesign-8bit",
  voice_design_4bit: "Qwen3-TTS-1.7B-VoiceDesign-4bit",
  voice_design_6bit: "Qwen3-TTS-1.7B-VoiceDesign-6bit",
  voice_design_bf16: "Qwen3-TTS-1.7B-VoiceDesign-bf16",
  custom_06b_8bit: "Qwen3-TTS-0.6B-CustomVoice-8bit",
  custom_17b_8bit: "Qwen3-TTS-1.7B-CustomVoice-8bit",
  custom_17b_bf16: "Qwen3-TTS-1.7B-CustomVoice-bf16",
};

const labels = MODEL_LABELS;

const MODEL_GROUPS: Array<{ title: string; models: ModelName[]; selectableEngine?: boolean }> = [
  {
    title: "Озвучивание сценария (клонирование голоса)",
    models: [...QWEN_BASE_MODELS, "chatterbox"],
    selectableEngine: true,
  },
  {
    title: "Подготовка сэмплов (транскрибация и шумодав)",
    models: ["whisper", "dpdfnet2"],
  },
  {
    title: "Синтез голосов (CustomVoice и VoiceDesign)",
    models: [
      "custom_06b_8bit",
      "custom_17b_8bit",
      "custom_17b_bf16",
      "voice_design",
      "voice_design_bf16",
      "voice_design_6bit",
      "voice_design_4bit",
    ],
  },
];

export function formatBytes(bytes: number): string {
  if (bytes >= 1_000 ** 3) return `${(bytes / 1_000 ** 3).toFixed(1)} ГБ`;
  return `${Math.ceil(bytes / 1_000 ** 2)} МБ`;
}

interface Props {
  cache: ModelCache;
  sizes: Partial<Record<ModelName, number>>;
  initialModel: ModelName;
  mode?: "setup" | "manager";
  activeEngine?: EngineKind;
  activeQwenModel?: QwenBaseModelKey;
  onSelectEngine?: (engine: EngineKind, qwenModel?: QwenBaseModelKey) => void;
  onClose: () => void;
  onReady: (model: ModelName) => void;
  onCacheUpdated?: (cache: ModelCache) => void;
}

export function ModelSetup({
  cache,
  sizes,
  initialModel,
  mode = "setup",
  activeEngine = "qwen",
  activeQwenModel = "qwen",
  onSelectEngine,
  onClose,
  onReady,
  onCacheUpdated,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [selected, setSelected] = useState(initialModel);
  const [download, setDownload] = useState<Download | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const lastCompletedModel = useRef<ModelName | null>(null);

  useEffect(() => {
    dialog.current?.showModal();
    let active = true;
    const refresh = async () => {
      try {
        const value = await invoke<Download>("get_model_download");
        if (!active) return;
        setDownload(value);
        if (
          value.status === "completed" &&
          value.model &&
          lastCompletedModel.current !== value.model
        ) {
          lastCompletedModel.current = value.model;
          if (onCacheUpdated) {
            onCacheUpdated({ ...cache, [value.model]: true });
          }
        }
      } catch (e) {
        if (active) setError(String(e));
      }
    };
    void refresh();
    const timer = setInterval(refresh, 800);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [cache, onCacheUpdated]);

  const cancelling = download?.status === "cancelling";
  const running = download?.status === "running" || cancelling;
  const displayed = running && download.model ? download.model : selected;
  const isSelectedDownload = download?.model === selected;
  const ready = cache[selected] || (isSelectedDownload && download.status === "completed");
  const total = running ? download.total_bytes || sizes[displayed] : sizes[displayed];
  const downloaded = running ? download.downloaded_bytes ?? 0 : 0;

  async function send(
    command: "start_model_download" | "cancel_model_download",
    modelTarget: ModelName = selected,
  ) {
    setPending(true);
    setError(null);
    if (command === "start_model_download") {
      lastCompletedModel.current = null;
      setSelected(modelTarget);
    }
    try {
      setDownload(
        await invoke<Download>(
          command,
          command === "start_model_download" ? { model: modelTarget } : {},
        ),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }

  async function deleteModel(modelTarget: ModelName = selected) {
    setPending(true);
    setError(null);
    try {
      const res = await invoke<{ model_cache?: ModelCache }>("delete_model_cache", { model: modelTarget });
      if (res.model_cache && onCacheUpdated) {
        onCacheUpdated(res.model_cache);
      }
      if (download?.model === modelTarget) {
        setDownload(null);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }

  const isManager = mode === "manager";

  return (
    <dialog
      ref={dialog}
      className={isManager ? "model-setup model-manager" : "model-setup"}
      aria-labelledby="model-setup-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <h2 id="model-setup-title">
        {isManager ? "Модели RuVoice" : initialModel === "whisper" ? "Подготовка сэмпла" : "Модель озвучивания"}
      </h2>
      {isManager ? (
        <div className="model-groups">
          {MODEL_GROUPS.map((group) => (
            <fieldset key={group.title} disabled={pending}>
              <legend>{group.title}</legend>
              {group.models.map((model) => {
                const isCached = Boolean(cache[model]) || (download?.model === model && download.status === "completed");
                const isActiveEngine =
                  Boolean(group.selectableEngine) &&
                  (activeEngine === "chatterbox" ? model === "chatterbox" : model === activeQwenModel);
                const isDownloadingThis = running && download?.model === model;
                const sizeBytes = sizes[model];
                return (
                  <div key={model} className={`model-row ${isActiveEngine ? "active" : ""}`}>
                    {group.selectableEngine ? (
                      <label className="model-row-main">
                        <input
                          type="radio"
                          name="active-engine"
                          checked={isActiveEngine}
                          onChange={() => {
                            if (model === "chatterbox") {
                              onSelectEngine?.("chatterbox");
                            } else {
                              onSelectEngine?.("qwen", model as QwenBaseModelKey);
                            }
                          }}
                        />
                        <span>{labels[model]}{model === "qwen" ? " · рекомендуется" : ""}</span>
                      </label>
                    ) : (
                      <span className="model-row-main">{labels[model]}</span>
                    )}
                    <small className={`model-status ${isCached ? "cached" : ""}`}>
                      {isDownloadingThis
                        ? "Скачивается…"
                        : isCached
                          ? `Скачана${sizeBytes ? ` · ${formatBytes(sizeBytes)}` : ""}`
                          : sizeBytes
                            ? `≈ ${formatBytes(sizeBytes)}`
                            : ""}
                    </small>
                    <div className="model-row-actions">
                      {isDownloadingThis ? (
                        <button
                          type="button"
                          className="btn-cancel btn-sm"
                          disabled={pending || cancelling}
                          onClick={() => void send("cancel_model_download")}
                        >
                          {cancelling ? "Отмена…" : "Отменить"}
                        </button>
                      ) : isCached ? (
                        <button
                          type="button"
                          className="btn-ghost btn-sm"
                          disabled={pending || running}
                          onClick={() => void deleteModel(model)}
                        >
                          Удалить
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn-ghost btn-sm"
                          disabled={pending || running}
                          onClick={() => void send("start_model_download", model)}
                        >
                          Скачать
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </fieldset>
          ))}
        </div>
      ) : initialModel === "whisper" ? (
        <p>Whisper транскрибирует голос локально. Можно также положить рядом с аудио одноимённый TXT и обновить список голосов.{sizes.whisper ? ` Загрузка ≈ ${formatBytes(sizes.whisper)}.` : ""}</p>
      ) : (
        <fieldset disabled={running || pending}>
          <legend>Выбери один движок</legend>
          {(["qwen", "chatterbox"] as const).map((model) => (
            <label key={model} className="model-option">
              <input type="radio" name="model" checked={selected === model} onChange={() => setSelected(model)} />
              <span>{labels[model]}{model === "qwen" ? " · рекомендуется" : ""}</span>
              <small>{cache[model] ? "Готова" : sizes[model] ? `≈ ${formatBytes(sizes[model]!)}` : ""}</small>
            </label>
          ))}
        </fieldset>
      )}
      {running && (
        <div className="model-progress" role="status">
          <span>{labels[displayed]} · {formatBytes(downloaded)}{total ? ` / ${formatBytes(total)}` : ""}</span>
          <progress aria-label="Скачивание модели" value={total ? Math.min(downloaded, total) : undefined} max={total} />
        </div>
      )}
      {(error || (download?.error && (isManager || isSelectedDownload))) && (
        <p className="inline-error" role="alert">{error || download?.error}</p>
      )}
      <div className="model-setup-actions">
        {isManager ? (
          <button type="button" className="btn-generate" onClick={onClose}>
            Готово
          </button>
        ) : (
          <>
            <button type="button" className="btn-ghost" onClick={onClose}>{running ? "В редактор" : "Скачать позже"}</button>
            {!running && ready && onCacheUpdated && (
              <button type="button" className="btn-ghost" disabled={pending} onClick={() => void deleteModel(selected)}>
                Удалить с диска
              </button>
            )}
            {running ? (
              <button type="button" className="btn-cancel" disabled={pending || cancelling} onClick={() => void send("cancel_model_download")}>
                {cancelling ? "Отменяем…" : "Отменить загрузку"}
              </button>
            ) : (
              <button
                type="button"
                className="btn-generate"
                disabled={pending}
                onClick={() => ready ? onReady(selected) : void send("start_model_download")}
              >
                {ready ? "Использовать" : isSelectedDownload && ["failed", "cancelled"].includes(download.status) ? "Повторить" : "Скачать"}
              </button>
            )}
          </>
        )}
      </div>
    </dialog>
  );
}
