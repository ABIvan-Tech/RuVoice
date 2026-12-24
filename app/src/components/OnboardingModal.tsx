import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { MODEL_LABELS, formatBytes, type ModelCache, type ModelName } from "./ModelSetup";

interface DownloadState {
  model?: ModelName | null;
  status: "idle" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
  downloaded_bytes?: number;
  total_bytes?: number;
  error?: string | null;
}

interface Props {
  cache: ModelCache;
  sizes: Partial<Record<ModelName, number>>;
  activeModel: ModelName;
  onModelCached: (model: ModelName) => void;
  onOpenModels: () => void;
  onUseDemo: () => void;
  onPickFolder: () => void;
  onClose: () => void;
}

const STEPS = ["Модель", "Голоса", "Текст"] as const;

export function OnboardingModal({
  cache,
  sizes,
  activeModel,
  onModelCached,
  onOpenModels,
  onUseDemo,
  onPickFolder,
  onClose,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [step, setStep] = useState(0);
  const [download, setDownload] = useState<DownloadState | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const lastCompletedModel = useRef<ModelName | null>(null);
  const onModelCachedRef = useRef(onModelCached);
  onModelCachedRef.current = onModelCached;

  useEffect(() => {
    dialog.current?.showModal();
    let active = true;
    const refresh = async () => {
      try {
        const value = await invoke<DownloadState>("get_model_download");
        if (!active) return;
        setDownload(value);
        if (
          value.status === "completed" &&
          value.model &&
          lastCompletedModel.current !== value.model
        ) {
          lastCompletedModel.current = value.model;
          onModelCachedRef.current(value.model);
        }
      } catch {
        // The daemon may still be starting; the next poll will pick it up.
      }
    };
    void refresh();
    const timer = setInterval(refresh, 800);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const cancelling = download?.status === "cancelling";
  const running = download?.status === "running" || cancelling;
  const modelReady =
    Boolean(cache[activeModel]) ||
    (download?.model === activeModel && download.status === "completed");
  const total = running ? download?.total_bytes || sizes[activeModel] : sizes[activeModel];
  const downloaded = running ? download?.downloaded_bytes ?? 0 : 0;

  async function startDownload() {
    setPending(true);
    setError(null);
    lastCompletedModel.current = null;
    try {
      setDownload(await invoke<DownloadState>("start_model_download", { model: activeModel }));
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      className="model-setup onboarding-modal"
      aria-labelledby="onboarding-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
    >
      <button className="onboarding-close" type="button" onClick={onClose} aria-label="Закрыть">
        ×
      </button>
      <div className="onboarding-steps" aria-hidden="true">
        {STEPS.map((label, index) => (
          <span
            key={label}
            className={`onboarding-step ${index === step ? "active" : index < step ? "done" : ""}`}
          >
            {index + 1}. {label}
          </span>
        ))}
      </div>
      <h2 id="onboarding-title">Добро пожаловать в RuVoice</h2>

      {step === 0 && (
        <>
          <p className="onboarding-text">
            Локальная озвучка русских текстов на Apple Silicon. Шаг 1 из 3 — модель озвучивания.
          </p>
          <p className="onboarding-text">
            Для выбранного движка нужна модель <strong>{MODEL_LABELS[activeModel]}</strong>
            {sizes[activeModel] ? ` (≈ ${formatBytes(sizes[activeModel]!)})` : ""}. Она скачается
            один раз и останется на диске.
          </p>
          {modelReady ? (
            <p className="onboarding-ok">Модель уже скачана — можно переходить к голосам.</p>
          ) : running ? (
            <div className="model-progress" role="status">
              <span>
                {MODEL_LABELS[download?.model ?? activeModel]} · {formatBytes(downloaded)}
                {total ? ` / ${formatBytes(total)}` : ""}
              </span>
              <progress
                aria-label="Скачивание модели"
                value={total ? Math.min(downloaded, total) : undefined}
                max={total || undefined}
              />
            </div>
          ) : null}
          {(error || (download?.model === activeModel && download?.error)) && (
            <p className="inline-error" role="alert">
              {error || download?.error}
            </p>
          )}
          <div className="model-setup-actions">
            <button className="btn-ghost" type="button" onClick={onOpenModels}>
              Выбрать другую…
            </button>
            {modelReady ? (
              <button className="btn-generate" type="button" onClick={() => setStep(1)}>
                Далее
              </button>
            ) : running ? (
              <button className="btn-ghost" type="button" onClick={() => setStep(1)}>
                Далее
              </button>
            ) : (
              <>
                <button className="btn-ghost" type="button" onClick={() => setStep(1)}>
                  Пропустить
                </button>
                <button
                  className="btn-generate"
                  type="button"
                  disabled={pending}
                  onClick={() => void startDownload()}
                >
                  {download?.model === activeModel &&
                  ["failed", "cancelled"].includes(download.status)
                    ? "Повторить"
                    : "Скачать модель"}
                </button>
              </>
            )}
          </div>
        </>
      )}

      {step === 1 && (
        <>
          <p className="onboarding-text">
            Шаг 2 из 3 — голоса. RuVoice клонирует голос по образцу речи: 10–15 секунд чистой
            записи.
          </p>
          <ul className="onboarding-list">
            <li>
              <strong>Демо-голоса</strong> — три встроенных образца (narrator, voice1, voice2) и
              демо-сцена. Можно попробовать сразу.
            </li>
            <li>
              <strong>Свои сэмплы</strong> — папка с .wav/.mp3 и, по желанию, одноимёнными .txt.
            </li>
          </ul>
          <div className="model-setup-actions">
            <button className="btn-ghost" type="button" onClick={() => setStep(2)}>
              Пропустить
            </button>
            <button className="btn-ghost" type="button" onClick={onPickFolder}>
              Выбрать папку…
            </button>
            <button className="btn-generate" type="button" onClick={onUseDemo}>
              Загрузить демо-голоса
            </button>
          </div>
        </>
      )}

      {step === 2 && (
        <>
          <p className="onboarding-text">Шаг 3 из 3 — текст и озвучка.</p>
          <ul className="onboarding-list">
            <li>Вставьте текст в поле «Сценарий» или нажмите «Открыть .txt».</li>
            <li>
              Для диалога разметьте реплики [narrator], [voice1]… или нажмите «Авторазметка».
            </li>
            <li>Нажмите «Озвучить» — результат можно сохранить в WAV или MP3.</li>
          </ul>
          <div className="model-setup-actions">
            <button className="btn-ghost" type="button" onClick={() => setStep(1)}>
              Назад
            </button>
            <button className="btn-generate" type="button" onClick={onClose}>
              Начать работу
            </button>
          </div>
        </>
      )}
    </dialog>
  );
}
