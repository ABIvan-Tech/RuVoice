export interface ModelLicenseInfo {
  name: string;
  version: string;
  license: string;
  url: string;
  commercial: string;
  attribution: string;
}

export const MODEL_LICENSES: ModelLicenseInfo[] = [
  {
    name: "Qwen3-TTS (Base / CustomVoice / VoiceDesign)",
    version: "siriusfreak RU stress, mlx-community 0.6B/1.7B",
    license: "Apache-2.0",
    url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    commercial: "Да",
    attribution: "При распространении весов/производных моделей (Apache-2.0 NOTICE)",
  },
  {
    name: "Chatterbox Multilingual v3",
    version: "mlx-community/chatterbox-multilingual-v3 (0356577)",
    license: "MIT",
    url: "https://github.com/resemble-ai/chatterbox",
    commercial: "Да",
    attribution: "Сохранение уведомления MIT при распространении кода/весов",
  },
  {
    name: "Whisper large-v3-turbo",
    version: "mlx-community/whisper-large-v3-turbo (a4aaeec)",
    license: "MIT",
    url: "https://github.com/openai/whisper",
    commercial: "Да",
    attribution: "Сохранение уведомления MIT при распространении кода/весов",
  },
  {
    name: "Silero Stress",
    version: "silero-stress==1.5 (код + веса accentor*.pt)",
    license: "MIT",
    url: "https://github.com/snakers4/silero-stress",
    commercial: "Да",
    attribution: "Лицензия MIT в пакете покрывает и код, и встроенные веса",
  },
  {
    name: "RuVoice",
    version: "0.1.0",
    license: "MIT",
    url: "",
    commercial: "Да",
    attribution: "Упоминание RuVoice при публикации и коммерческом использовании аудио",
  },
];

export const CLONE_CONSENT_VERSION = "2026-12-01";

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function cloneConsentKey(voiceFolder: string, version = CLONE_CONSENT_VERSION): string {
  return `ruvoice:clone-consent:${version}:${voiceFolder.trim()}`;
}

export function hasCloneConsent(
  voiceFolder: string,
  storage: StorageLike | null = typeof localStorage !== "undefined" ? localStorage : null,
): boolean {
  if (!voiceFolder.trim() || !storage) return false;
  return storage.getItem(cloneConsentKey(voiceFolder)) === "accepted";
}

export function grantCloneConsent(
  voiceFolder: string,
  storage: StorageLike | null = typeof localStorage !== "undefined" ? localStorage : null,
): void {
  if (!voiceFolder.trim() || !storage) return;
  storage.setItem(cloneConsentKey(voiceFolder), "accepted");
}

export function runWithCloneConsent(opts: {
  demoActive: boolean;
  voiceFolder: string;
  storage?: StorageLike | null;
  onNeedsConsent: (retry: () => void) => void;
  run: () => void;
}): boolean {
  if (!opts.demoActive && opts.voiceFolder.trim() && !hasCloneConsent(opts.voiceFolder, opts.storage)) {
    opts.onNeedsConsent(opts.run);
    return false;
  }
  opts.run();
  return true;
}
