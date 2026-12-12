export interface SpeechMarkDef {
  tag: string;
  label: string;
  supportedEngines: Array<"qwen" | "chatterbox">;
}

export const SPEECH_MARKS: SpeechMarkDef[] = [
  { tag: "[laugh]", label: "Смех", supportedEngines: ["chatterbox"] },
  { tag: "[sigh]", label: "Вздох", supportedEngines: ["chatterbox"] },
  { tag: "[whisper]", label: "Шёпот", supportedEngines: [] },
  { tag: "[sad]", label: "Грустно", supportedEngines: [] },
  { tag: "[happy]", label: "Радостно", supportedEngines: [] },
  { tag: "[slow]", label: "Медленно", supportedEngines: [] },
  { tag: "[fast]", label: "Быстро", supportedEngines: [] },
];

const SPEECH_MARK_NAMES = new Set(
  SPEECH_MARKS.map((m) => m.tag.slice(1, -1).toLowerCase()),
);

export function isSpeechMarkTag(tag: string): boolean {
  return SPEECH_MARK_NAMES.has(tag.trim().toLowerCase());
}

export interface VoiceSampleQuality {
  status: "ok" | "warn" | "bad";
  duration_sec: number;
  peak_db: number;
  rms_db: number;
  snr_db: number;
  issues: string[];
  advice: string;
}

export interface VoiceSample {
  id: string;
  name: string;
  path: string;
  has_transcript: boolean;
  needs_whisper?: boolean;
  transcript: string;
  quality?: VoiceSampleQuality;
}

export type ParsedItem =
  | { type: "segment"; speakerTag: string; text: string; utteranceIndex: number }
  | { type: "pause"; seconds: number; utteranceIndex?: number };

export interface MarkupError {
  line: number;
  message: string;
}

export interface ParseResult {
  items: ParsedItem[];
  speakerTags: string[];
  errors: MarkupError[];
}

// Matches either:
//  - standalone line `[speaker]`
//  - `<tag>`, `</tag>`, `<pause=1.5>`
const TOKEN_RE =
  /^[ \t]*\[([a-zA-Zа-яА-ЯёЁ0-9_-]+)\][ \t]*$|<\/?([a-zA-Zа-яА-ЯёЁ0-9_-]+)(?:=([^\s>]+))?\s*\/?>/gm;

const CLOSING_ANGLE_RE = /<\/([a-zA-Zа-яА-ЯёЁ0-9_-]+)\s*>/g;

function computeLineStarts(text: string): number[] {
  const starts = [0];
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) === 10) {
      starts.push(i + 1);
    }
  }
  return starts;
}

function lineAt(lineStarts: number[], index: number): number {
  let lo = 0;
  let hi = lineStarts.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (lineStarts[mid] <= index) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

function isStandaloneLineMatch(text: string, start: number, len: number): boolean {
  let i = start - 1;
  while (i >= 0 && (text[i] === " " || text[i] === "\t")) i--;
  const atLineStart = i < 0 || text[i] === "\n";

  let j = start + len;
  while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
  const atLineEnd = j >= text.length || text[j] === "\n" || text[j] === "\r";

  return atLineStart && atLineEnd;
}

export function parseMarkup(input: string): ParseResult {
  const items: ParsedItem[] = [];
  const speakerTags: string[] = [];
  const errors: MarkupError[] = [];
  const lineStarts = computeLineStarts(input);

  // Collect all tag names that have an explicit closing `</tag>` anywhere in the text.
  const pairedTagNames = new Set<string>();
  for (const m of input.matchAll(CLOSING_ANGLE_RE)) {
    pairedTagNames.add(m[1]);
  }

  const pushSpeakerTag = (tag: string) => {
    if (!speakerTags.includes(tag)) speakerTags.push(tag);
  };

  let group = 1;
  const spokenGroups = new Map<number, number>();

  const pushTextSegment = (speakerTag: string, raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    pushSpeakerTag(speakerTag);
    if (!spokenGroups.has(group)) spokenGroups.set(group, spokenGroups.size + 1);
    const prev = items[items.length - 1];
    if (prev && prev.type === "segment" && prev.utteranceIndex === group) {
      prev.text = `${prev.text}\n\n${trimmed}`;
    } else {
      items.push({ type: "segment", speakerTag, text: trimmed, utteranceIndex: group });
    }
  };

  let activePairedTag: { name: string; openLine: number } | null = null;
  let currentSwitchSpeaker = "narrator";
  let hasSwitchHeader = false;
  let lastIndex = 0;

  for (const match of input.matchAll(TOKEN_RE)) {
    const full = match[0];
    const idx = match.index ?? 0;
    const bracketSpeaker = match[1];
    const angleName = match[2];
    const attrVal = match[3];
    const line = lineAt(lineStarts, idx);

    const chunkBefore = input.slice(lastIndex, idx);
    const activeSpeaker = activePairedTag ? activePairedTag.name : currentSwitchSpeaker;
    pushTextSegment(activeSpeaker, chunkBefore);
    lastIndex = idx + full.length;

    // 1. Standalone `[speaker]` switch-style header
    if (bracketSpeaker !== undefined) {
      if (isSpeechMarkTag(bracketSpeaker)) {
        pushTextSegment(activeSpeaker, full.trim());
        continue;
      }
      if (activePairedTag) {
        errors.push({
          line,
          message: `Маркер [${bracketSpeaker}] нельзя использовать внутри открытого блока <${activePairedTag.name}> (строка ${activePairedTag.openLine}).`,
        });
        continue;
      }
      group++;
      currentSwitchSpeaker = bracketSpeaker;
      hasSwitchHeader = true;
      continue;
    }

    const rawName = angleName;
    const isClosing = full.startsWith("</");

    // 2. `<pause=...>`
    if (rawName.toLowerCase() === "pause") {
      if (isClosing) {
        errors.push({ line, message: "Закрывающий тег </pause> не поддерживается — используйте <pause=1.5>." });
        continue;
      }
      if (!attrVal) {
        errors.push({ line, message: "Укажите длительность паузы в секундах, например <pause=1.5>." });
        continue;
      }
      const seconds = Number(attrVal.replace(",", "."));
      if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 30) {
        errors.push({ line, message: `Некорректная пауза '${attrVal}': допустимо число от 0.1 до 30 сек.` });
        continue;
      }
      const belongsToUtterance = activePairedTag || hasSwitchHeader || spokenGroups.has(group);
      items.push({ type: "pause", seconds, ...(belongsToUtterance ? { utteranceIndex: group } : {}) });
      continue;
    }

    // 3. Closing `</tag>`
    if (isClosing) {
      if (!activePairedTag) {
        errors.push({ line, message: `Лишний закрывающий тег </${rawName}> без открывающего.` });
      } else if (activePairedTag.name !== rawName) {
        errors.push({
          line,
          message: `Ожидался закрывающий тег </${activePairedTag.name}> (открыт на строке ${activePairedTag.openLine}), но встречен </${rawName}>.`,
        });
      } else {
        activePairedTag = null;
        group++;
      }
      continue;
    }

    // 4. Opening `<tag>`
    if (attrVal !== undefined) {
      errors.push({ line, message: `Тег диктора <${rawName}> не должен содержать '='.` });
      continue;
    }

    if (activePairedTag) {
      errors.push({
        line,
        message: `Вложенный тег <${rawName}> запрещён внутри <${activePairedTag.name}> (открыт на строке ${activePairedTag.openLine}).`,
      });
      continue;
    }

    group++;
    const standalone = isStandaloneLineMatch(input, idx, full.length);
    if (standalone && !pairedTagNames.has(rawName)) {
      // Switch-style header `<voice1>` on its own line without `</voice1>`
      currentSwitchSpeaker = rawName;
      hasSwitchHeader = true;
    } else {
      // Paired block `<voice1>...</voice1>` (or inline `<voice1>...`)
      activePairedTag = { name: rawName, openLine: line };
    }
  }

  const tail = input.slice(lastIndex);
  pushTextSegment(activePairedTag ? activePairedTag.name : currentSwitchSpeaker, tail);

  if (activePairedTag) {
    errors.push({
      line: activePairedTag.openLine,
      message: `Незакрытый тег <${activePairedTag.name}> (открыт на строке ${activePairedTag.openLine}).`,
    });
  }

  for (const item of items) {
    if (item.type === "segment") {
      item.utteranceIndex = spokenGroups.get(item.utteranceIndex)!;
    } else if (item.utteranceIndex !== undefined) {
      item.utteranceIndex = spokenGroups.get(item.utteranceIndex);
    }
  }

  return { items, speakerTags, errors };
}

/**
 * Automatically splits unannotated Russian prose/dialogue into `[narrator]`, `[voice1]`, `[voice2]` blocks.
 */
export function autoMarkupDialogues(rawText: string): string {
  const trimmed = rawText.trim();
  if (!trimmed) return rawText;
  if (/^[ \t]*\[(?:narrator|voice\d+)\][ \t]*$/im.test(trimmed)) {
    return rawText;
  }

  const lines = rawText.split(/\r?\n/);
  const blocks: Array<{ tag: string; text: string }> = [];
  let nextVoiceIndex = 1;

  const pushBlock = (tag: string, text: string) => {
    const clean = text.trim();
    if (!clean) return;
    const last = blocks[blocks.length - 1];
    if (last && last.tag === tag) {
      last.text = `${last.text}\n${clean}`;
    } else {
      blocks.push({ tag, text: clean });
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    // Direct speech line starting with em-dash / en-dash / hyphen
    const dashMatch = line.match(/^[—–-]\s+(.+)$/);
    if (dashMatch) {
      const voiceTag = `voice${nextVoiceIndex}`;
      nextVoiceIndex = nextVoiceIndex === 1 ? 2 : 1;

      const body = dashMatch[1];
      // Split inline author remark: "Реплика! — сказал он. — Продолжение."
      const parts = body.split(/\s+[—–-]\s+/);
      if (parts.length === 1) {
        pushBlock(voiceTag, parts[0]);
      } else {
        for (let i = 0; i < parts.length; i++) {
          const part = parts[i].trim();
          if (!part) continue;
          if (i % 2 === 0) {
            pushBlock(voiceTag, part);
          } else {
            pushBlock("narrator", part);
          }
        }
      }
      continue;
    }

    // Narrative line with quoted speech: `Он сказал: «Привет!»`
    const quoteMatch = line.match(/^([^«"]+:\s*)[«"]([^»"]+)[»"](.*)$/);
    if (quoteMatch) {
      const [, lead, speech, tail] = quoteMatch;
      const voiceTag = `voice${nextVoiceIndex}`;
      nextVoiceIndex = nextVoiceIndex === 1 ? 2 : 1;
      pushBlock("narrator", lead.trim());
      pushBlock(voiceTag, speech.trim());
      if (tail.trim()) pushBlock("narrator", tail.trim());
      continue;
    }

    pushBlock("narrator", line);
  }

  if (blocks.length === 0) return rawText;
  return blocks.map((b) => `[${b.tag}]\n${b.text}`).join("\n\n");
}

function normKey(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9а-яё]/g, "");
}

export function autoMapVoices(
  speakerTags: string[],
  voices: VoiceSample[],
  existing: Record<string, string>
): Record<string, string> {
  const validPaths = new Set(voices.map((v) => v.path));
  const next: Record<string, string> = {};

  for (const tag of speakerTags) {
    const prevPath = existing[tag];
    if (prevPath && validPaths.has(prevPath)) {
      next[tag] = prevPath;
      continue;
    }
    const key = normKey(tag);
    const exact = voices.find(
      (v) => normKey(v.id) === key || normKey(v.name) === key || normKey(v.id.split("/").pop() ?? "") === key
    );
    if (exact) {
      next[tag] = exact.path;
    }
  }
  return next;
}

export function getMissingMappedTags(
  speakerTags: string[],
  mapping: Record<string, string>,
  voices: VoiceSample[]
): string[] {
  const validPaths = new Set(voices.map((v) => v.path));
  return speakerTags.filter((tag) => {
    const p = mapping[tag];
    return !p || !validPaths.has(p);
  });
}
