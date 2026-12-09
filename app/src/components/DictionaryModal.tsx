import { useRef, useState } from "react";

export interface DictionaryEntry {
  word: string;
  pronunciation: string;
  stem: boolean;
}

interface DictionaryModalProps {
  entries: DictionaryEntry[];
  unknownWords: string[];
  initialWord?: string;
  onSave: (entries: DictionaryEntry[]) => Promise<void>;
  onClose: () => void;
}

const IT_GAME_PRESET: DictionaryEntry[] = [
  { word: "GitHub", pronunciation: "гитха\u0301б", stem: false },
  { word: "API", pronunciation: "эйпиа\u0301й", stem: false },
  { word: "SDK", pronunciation: "эсдика\u0301", stem: false },
  { word: "Steam", pronunciation: "сти\u0301м", stem: false },
  { word: "Unity", pronunciation: "ю\u0301нити", stem: false },
  { word: "Unreal", pronunciation: "анри\u0301л", stem: false },
  { word: "Ren'Py", pronunciation: "ренпа\u0301й", stem: false },
  { word: "Python", pronunciation: "па\u0301йтон", stem: false },
  { word: "TypeScript", pronunciation: "тайпскри\u0301пт", stem: false },
  { word: "Docker", pronunciation: "до\u0301кер", stem: false },
  { word: "JSON", pronunciation: "джейсо\u0301н", stem: false },
  { word: "WAV", pronunciation: "ва\u0301в", stem: false },
  { word: "MP3", pronunciation: "эмпи-три\u0301", stem: false },
  { word: "LUFS", pronunciation: "лу\u0301фс", stem: false },
  { word: "FPS", pronunciation: "эфпиэ\u0301с", stem: false },
  { word: "NPC", pronunciation: "энписи\u0301", stem: false },
  { word: "UI", pronunciation: "юа\u0301й", stem: false },
  { word: "DLC", pronunciation: "диэлси\u0301", stem: false },
  { word: "RPG", pronunciation: "эрпэгэ\u0301", stem: false },
  { word: "AI", pronunciation: "эйа\u0301й", stem: false },
];

function mergeDictionaryEntries(primary: DictionaryEntry[], secondary: DictionaryEntry[]): DictionaryEntry[] {
  const merged = [...primary];
  for (const item of secondary) {
    if (!merged.some((m) => m.word.toLowerCase() === item.word.toLowerCase() && m.stem === item.stem)) {
      merged.push(item);
    }
  }
  return merged;
}

const VOWELS = new Set("аеёиоуыэюяАЕЁИОУЫЭЮЯ");

function toggleStressAtChar(text: string, plainIdx: number): string {
  const plain = text.replace(/\u0301/g, "");
  const ch = plain[plainIdx];
  if (!ch || !VOWELS.has(ch) || ch === "ё" || ch === "Ё") return text;
  const target = plain.slice(0, plainIdx + 1) + "\u0301" + plain.slice(plainIdx + 1);
  return text === target ? plain : target;
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      out.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function DictionaryModal({
  entries,
  unknownWords,
  initialWord = "",
  onSave,
  onClose,
}: DictionaryModalProps) {
  const [word, setWord] = useState(initialWord.replace(/\u0301/g, ""));
  const [pronunciation, setPronunciation] = useState(initialWord);
  const [stem, setStem] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const plainPron = pronunciation.replace(/\u0301/g, "");

  const handleAdd = async () => {
    const w = word.trim();
    const p = pronunciation.trim();
    if (!w || !p) {
      setError("Укажите слово и произношение/ударение");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const filtered = entries.filter(
        (e) => !(e.word.toLowerCase() === w.toLowerCase() && e.stem === stem),
      );
      await onSave([{ word: w, pronunciation: p, stem }, ...filtered]);
      setWord("");
      setPronunciation("");
      setStem(false);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (target: DictionaryEntry) => {
    setBusy(true);
    setError(null);
    try {
      await onSave(
        entries.filter(
          (e) => !(e.word.toLowerCase() === target.word.toLowerCase() && e.stem === target.stem),
        ),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleExportJson = () => {
    downloadTextFile(
      "ruvoice-dictionary.json",
      JSON.stringify({ entries }, null, 2),
      "application/json;charset=utf-8",
    );
  };

  const handleExportCsv = () => {
    const esc = (v: string) => `"${v.replace(/"/g, '""')}"`;
    const lines = ["word,pronunciation,stem"];
    for (const e of entries) {
      lines.push(`${esc(e.word)},${esc(e.pronunciation)},${e.stem ? "1" : "0"}`);
    }
    downloadTextFile("ruvoice-dictionary.csv", lines.join("\n"), "text/csv;charset=utf-8");
  };

  const handleImportFile = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      const text = await file.text();
      let imported: DictionaryEntry[] = [];
      if (file.name.toLowerCase().endsWith(".csv")) {
        const lines = text.split(/\r?\n/).filter((l) => l.trim());
        for (let i = 0; i < lines.length; i++) {
          const cols = parseCsvLine(lines[i]);
          if (i === 0 && cols[0]?.trim().toLowerCase() === "word") continue;
          const w = (cols[0] ?? "").trim();
          const p = (cols[1] ?? "").trim();
          const s = ["1", "true", "yes", "да"].includes((cols[2] ?? "").trim().toLowerCase());
          if (w && p) imported.push({ word: w, pronunciation: p, stem: s });
        }
      } else {
        const parsed = JSON.parse(text);
        const list = Array.isArray(parsed) ? parsed : parsed?.entries;
        if (!Array.isArray(list)) throw new Error("Ожидается JSON-массив или { entries: [...] }");
        imported = list
          .map((item) => ({
            word: String(item.word ?? "").trim(),
            pronunciation: String(item.pronunciation ?? "").trim(),
            stem: Boolean(item.stem),
          }))
          .filter((item) => item.word && item.pronunciation);
      }
      await onSave(mergeDictionaryEntries(imported, entries));
    } catch (e) {
      setError(`Ошибка импорта: ${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const handleLoadPreset = async () => {
    setBusy(true);
    setError(null);
    try {
      await onSave(mergeDictionaryEntries(entries, IT_GAME_PRESET));
    } catch (e) {
      setError(`Ошибка добавления пресета: ${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const remainingUnknown = unknownWords.filter(
    (u) => !entries.some((e) => e.word.toLowerCase() === u.toLowerCase()),
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card dict-modal" onClick={(e) => e.stopPropagation()}>
        <div className="dict-head">
          <h3>Словарь произношения</h3>
          <button className="btn-ghost" type="button" onClick={onClose}>
            Закрыть
          </button>
        </div>

        <div className="dict-form">
          <div className="dict-inputs">
            <input
              type="text"
              placeholder="Слово (напр. Аэлир или GitHub)"
              value={word}
              onChange={(e) => setWord(e.target.value)}
            />
            <input
              type="text"
              placeholder="Ударение / произношение (напр. Аэли́р или гитха́б)"
              value={pronunciation}
              onChange={(e) => setPronunciation(e.target.value)}
            />
          </div>

          {plainPron.length > 0 && (
            <div className="dict-vowels" title="Нажмите на гласную, чтобы поставить ударение">
              <span className="dict-vowels-label">Ударение:</span>
              {Array.from(plainPron).map((ch, idx) => {
                const isVowel = VOWELS.has(ch) && ch !== "ё" && ch !== "Ё";
                if (!isVowel) {
                  return (
                    <span key={idx} className="dict-char">
                      {ch}
                    </span>
                  );
                }
                return (
                  <button
                    key={idx}
                    type="button"
                    className="dict-vowel-btn"
                    onClick={() => setPronunciation((prev) => toggleStressAtChar(prev, idx))}
                  >
                    {ch}
                  </button>
                );
              })}
            </div>
          )}

          <div className="dict-form-actions">
            <label className="dict-stem-check">
              <input
                type="checkbox"
                checked={stem}
                onChange={(e) => setStem(e.target.checked)}
              />
              Все формы основы (Аэлир → Аэлира, Аэлиру…)
            </label>
            <button
              className="btn-primary"
              type="button"
              disabled={busy || !word.trim() || !pronunciation.trim()}
              onClick={handleAdd}
            >
              Добавить
            </button>
          </div>
        </div>

        {error && <div className="inline-error">{error}</div>}

        {remainingUnknown.length > 0 && (
          <div className="dict-unknown">
            <div className="dict-section-title">Неизвестные / безударные слова в тексте:</div>
            <div className="dict-chips">
              {remainingUnknown.slice(0, 20).map((u) => (
                <button
                  key={u}
                  type="button"
                  className="dict-chip"
                  onClick={() => {
                    setWord(u);
                    setPronunciation(u);
                  }}
                >
                  {u}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="dict-list">
          {entries.length === 0 ? (
            <div className="dict-empty">Словарь пока пуст</div>
          ) : (
            entries.map((entry) => (
              <div key={`${entry.word.toLowerCase()}-${entry.stem}`} className="dict-row">
                <span className="dict-word">{entry.word}</span>
                <span className="dict-arrow">→</span>
                <span className="dict-pron">{entry.pronunciation}</span>
                {entry.stem && <span className="dict-badge">основа*</span>}
                <button
                  className="btn-ghost dict-del"
                  type="button"
                  disabled={busy}
                  onClick={() => handleDelete(entry)}
                >
                  Удалить
                </button>
              </div>
            ))
          )}
        </div>

        <div className="dict-footer">
          <div className="dict-io">
            <button className="btn-ghost" type="button" onClick={handleLoadPreset} disabled={busy}>
              Пресет: IT и игры
            </button>
            <button className="btn-ghost" type="button" onClick={handleExportJson} disabled={!entries.length}>
              Экспорт JSON
            </button>
            <button className="btn-ghost" type="button" onClick={handleExportCsv} disabled={!entries.length}>
              Экспорт CSV
            </button>
            <button
              className="btn-ghost"
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
            >
              Импорт JSON/CSV
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.csv"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleImportFile(f);
                e.target.value = "";
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
