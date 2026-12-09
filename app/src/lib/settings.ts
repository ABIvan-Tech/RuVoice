export type EngineKind = "qwen" | "chatterbox";

export type QwenBaseModelKey =
  | "qwen"
  | "qwen_ru_8bit"
  | "qwen_ru_4bit"
  | "qwen_17b_base_bf16"
  | "qwen_17b_base_8bit"
  | "qwen_17b_base_6bit"
  | "qwen_17b_base_4bit"
  | "qwen_06b_base_8bit";

export const QWEN_BASE_MODELS: QwenBaseModelKey[] = [
  "qwen",
  "qwen_ru_8bit",
  "qwen_ru_4bit",
  "qwen_17b_base_bf16",
  "qwen_17b_base_8bit",
  "qwen_17b_base_6bit",
  "qwen_17b_base_4bit",
  "qwen_06b_base_8bit",
];

export interface AppSettings {
  voiceFolder: string;
  engine: EngineKind;
  qwenModel: QwenBaseModelKey;
  speakerChangePause: number;
  uiScale: number;
  mapping: Record<string, string>;
}

const STORAGE_KEY = "ruvoice.settings.v1";
const SCRIPT_STORAGE_KEY = "ruvoice.script.v1";

export const DEFAULT_SCRIPT_TEXT =
  `[voice1]\nПривет! Это тест многоголосой озвучки.\n<pause=0.8>\n[narrator]\nА это текст нарратора между репликами.`;

export const DEFAULT_SETTINGS: AppSettings = {
  voiceFolder: "",
  engine: "qwen",
  qwenModel: "qwen",
  speakerChangePause: 0.45,
  uiScale: 1,
  mapping: {},
};

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const qwenModel =
      typeof parsed.qwenModel === "string" &&
      QWEN_BASE_MODELS.includes(parsed.qwenModel as QwenBaseModelKey)
        ? (parsed.qwenModel as QwenBaseModelKey)
        : "qwen";
    return {
      voiceFolder: typeof parsed.voiceFolder === "string" ? parsed.voiceFolder : "",
      engine: parsed.engine === "chatterbox" ? "chatterbox" : "qwen",
      qwenModel,
      speakerChangePause:
        typeof parsed.speakerChangePause === "number" && Number.isFinite(parsed.speakerChangePause)
          ? Math.min(5, Math.max(0, parsed.speakerChangePause))
          : 0.45,
      uiScale:
        typeof parsed.uiScale === "number" && Number.isFinite(parsed.uiScale)
          ? Math.min(1.75, Math.max(0.75, parsed.uiScale))
          : 1,
      mapping:
        parsed.mapping && typeof parsed.mapping === "object" && !Array.isArray(parsed.mapping)
          ? parsed.mapping
          : {},
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadScriptText(): string {
  try {
    const saved = localStorage.getItem(SCRIPT_STORAGE_KEY);
    return typeof saved === "string" ? saved : DEFAULT_SCRIPT_TEXT;
  } catch {
    return DEFAULT_SCRIPT_TEXT;
  }
}

export function saveScriptText(text: string): void {
  try {
    localStorage.setItem(SCRIPT_STORAGE_KEY, text);
  } catch {
    // Ignore storage quota errors
  }
}
