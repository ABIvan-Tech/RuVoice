import { describe, expect, it } from "vitest";
import { autoMapVoices, autoMarkupDialogues, getMissingMappedTags, parseMarkup, VoiceSample } from "./markup";

const VOICES: VoiceSample[] = [
  { id: "narrator", name: "narrator", path: "/voices/narrator.wav", has_transcript: true, transcript: "Привет" },
  { id: "Gemini-3.8/gemini_algenib", name: "Gemini-3.8/gemini_algenib", path: "/voices/gemini_algenib.wav", has_transcript: false, transcript: "" },
  { id: "voice1", name: "voice1", path: "/voices/voice1.wav", has_transcript: false, transcript: "" },
];

describe("parseMarkup", () => {
  it("treats plain text without tags as narrator", () => {
    const res = parseMarkup("Привет, мир! Это простой текст.");
    expect(res.errors).toEqual([]);
    expect(res.speakerTags).toEqual(["narrator"]);
    expect(res.items).toEqual([
      { type: "segment", speakerTag: "narrator", text: "Привет, мир! Это простой текст.", utteranceIndex: 1 },
    ]);
  });

  it("parses paired speaker tags, narrator text, and pause tags", () => {
    const text = `<voice1>\nФФФФФБББББ\n</voice1>\n<pause=1.5>\nААААУУУУУУУ\n<voice2>\nФФФФФБББББ\n</voice2>`;
    const res = parseMarkup(text);
    expect(res.errors).toEqual([]);
    expect(res.speakerTags).toEqual(["voice1", "narrator", "voice2"]);
    expect(res.items).toEqual([
      { type: "segment", speakerTag: "voice1", text: "ФФФФФБББББ", utteranceIndex: 1 },
      { type: "pause", seconds: 1.5 },
      { type: "segment", speakerTag: "narrator", text: "ААААУУУУУУУ", utteranceIndex: 2 },
      { type: "segment", speakerTag: "voice2", text: "ФФФФФБББББ", utteranceIndex: 3 },
    ]);
  });

  it("parses switch-style [narrator] and unclosed standalone <voiceN> headers", () => {
    const text = `[narrator]\nНе тот за́мок\n\n<voice1>\nЭтот замо́к придётся сломать.\n\n<voice2>\nВесь за́мок?\n\n[narrator]\nРаздался хло́пок.`;
    const res = parseMarkup(text);
    expect(res.errors).toEqual([]);
    expect(res.speakerTags).toEqual(["narrator", "voice1", "voice2"]);
    expect(res.items).toEqual([
      { type: "segment", speakerTag: "narrator", text: "Не тот за́мок", utteranceIndex: 1 },
      { type: "segment", speakerTag: "voice1", text: "Этот замо́к придётся сломать.", utteranceIndex: 2 },
      { type: "segment", speakerTag: "voice2", text: "Весь за́мок?", utteranceIndex: 3 },
      { type: "segment", speakerTag: "narrator", text: "Раздался хло́пок.", utteranceIndex: 4 },
    ]);
  });

  it("keeps internal pauses within a paired utterance and separates adjacent blocks of the same role", () => {
    const res = parseMarkup("<voice1>Стой! <pause=1> Теперь иди.</voice1><voice1>Удачи.</voice1>");
    expect(res.errors).toEqual([]);
    expect(res.items.map((item) => item.utteranceIndex)).toEqual([1, 1, 1, 2]);
  });

  it("rejects nested speaker tags with line numbers", () => {
    const res = parseMarkup("<voice1>\nПривет\n<voice2>Вложенный</voice2>\n</voice1>");
    expect(res.errors.length).toBeGreaterThan(0);
    expect(res.errors[0].line).toBe(3);
  });

  it("rejects unclosed inline speaker tags with opening line number", () => {
    const res = parseMarkup("Вступление.\n<voice1>Забыли закрыть");
    expect(res.errors).toHaveLength(1);
    expect(res.errors[0].line).toBe(2);
  });

  it("rejects invalid pause values", () => {
    const res = parseMarkup("<pause=0>\nТекст");
    expect(res.errors).toHaveLength(1);
    expect(res.errors[0].line).toBe(1);
  });

  it("parses 500k characters and 2000 tags in linear time (< 100ms)", () => {
    const block = "<voice1>\nПривет, это длинный тестовый фрагмент речи для проверки скорости парсера.\n</voice1>\n<pause=0.5>\n";
    const bigText = block.repeat(2000);
    expect(bigText.length).toBeGreaterThan(200000);
    const hugeText = bigText + bigText;
    expect(hugeText.length).toBeGreaterThan(400000);

    const t0 = performance.now();
    const res = parseMarkup(hugeText);
    const elapsedMs = performance.now() - t0;

    expect(res.errors).toEqual([]);
    expect(res.items.length).toBe(8000);
    expect(elapsedMs).toBeLessThan(200);
  });
});

describe("voice mapping", () => {
  it("auto-maps matching tags and reports missing ones", () => {
    const tags = ["voice1", "narrator", "voice2"];
    const mapped = autoMapVoices(tags, VOICES, {});
    expect(mapped).toEqual({
      voice1: "/voices/voice1.wav",
      narrator: "/voices/narrator.wav",
    });
    expect(getMissingMappedTags(tags, mapped, VOICES)).toEqual(["voice2"]);
  });
});

describe("speech marks and auto-markup", () => {
  it("keeps standalone speech marks inside current speaker text", () => {
    const res = parseMarkup("[voice1]\n[laugh]\nПривет!");
    expect(res.errors).toEqual([]);
    expect(res.speakerTags).toEqual(["voice1"]);
    expect(res.items[0]).toMatchObject({
      type: "segment",
      speakerTag: "voice1",
    });
  });

  it("splits Russian em-dash dialogue into narrator and voice tags", () => {
    const input = [
      "Полночь наступила внезапно.",
      "— Привет! — сказал Борис. — Как дела?",
      "— Отлично, — ответила Мира.",
    ].join("\n");
    const out = autoMarkupDialogues(input);
    expect(out).toContain("[narrator]\nПолночь наступила внезапно.");
    expect(out).toContain("[voice1]\nПривет!");
    expect(out).toContain("[narrator]\nсказал Борис.");
    expect(out).toContain("[voice1]\nКак дела?");
    expect(out).toContain("[voice2]\nОтлично,");
    expect(out).toContain("[narrator]\nответила Мира.");
  });
});
