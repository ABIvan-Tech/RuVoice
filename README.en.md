# RuVoice

**English** | [Русский](README.md)

Local open-source studio for multi-voice Russian text-to-speech and dialogue synthesis on Apple Silicon (Metal GPU, `mlx-audio` + `silero-stress`).

https://github.com/user-attachments/assets/35adb6ce-a277-4531-8fb7-e1fb5976a069

> 🔊 **Audio sample** (dialogue *"Не тот замок"* / *"Wrong Castle"* below): [Download original `ruvoice-output.wav`](docs/ruvoice-output.wav?raw=true)

## Features

- **Russian phonetic preprocessing (`scripts/ruvoice/`)**:
  - `ё` letter restoration from a 107,262-form dictionary (`yoficator.py`, based on `e2yo/eyo-kernel`);
  - expansion of numbers, dates, years, and ordinals in the proper grammatical case (`numerals.py`);
  - neural stress placement via `silero-stress` + custom manual overrides (`stress.py`);
  - phonetic de-hyphenation of single-word compounds after stress placement (`dehyphenator.py`);
  - splitting long text into speech beats and pauses (`chunker.py`).
- **Local Apple Silicon MLX engines**:
  - `qwen` (`Qwen3-TTS`): Russian-finetuned `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf` (including 8-bit and 4-bit quantized variants), base `1.7B` / `0.6B` `mlx-community/Qwen3-TTS-12Hz-*` models with zero-shot voice cloning, plus `VoiceDesign` and `CustomVoice` for creating new voices;
  - `chatterbox` (`mlx-community/chatterbox-multilingual-v3`) — fast multilingual synthesis with `[laugh]` and `[sigh]` speech mark support;
  - automatic optimization of long reference clips (selecting the cleanest 12-second window) and automatic unloading of idle models from unified memory (`RUVOICE_IDLE_UNLOAD_SECONDS`, `POST /v1/models/unload`).
- **Tauri Desktop App (`app/`)**:
  - pick any folder with voice reference samples (`.wav` / `.mp3` and optional `.txt` transcripts) with instant preview and automatic **quality audit** (duration, clipping, loudness, SNR/noise floor, silence ratio);
  - built-in **DPDFNet2** denoiser (CPU ONNX, 48 kHz) in the **Tools** menu to clean noisy samples (`*_clean.wav`) while keeping the original;
  - built-in **Voice Generator** (`VoiceDesign` and `CustomVoice`): create new reference samples from a text description or preset timbres and save them straight into your voices folder;
  - script editor with `[voice1]` / `[narrator]` speaker tags (also supports `<voice1>...</voice1>`), `<pause=1.5>`, an **auto-markup dialogues** button, and strict validation;
  - stressed text preview before running synthesis;
  - pronunciation dictionary for names and neologisms: per-word stress overrides, stem-based rules, JSON/CSV import and export;
  - Ren'Py pipeline export: `.rpy`, SRT, CSV/JSON, and loudness-normalized per-line audio;
  - selection preview (including multi-speaker dialogues) with caching;
  - mini-player with interactive waveform, segment markers, live FFT spectrum, and `.wav` / `.mp3` export;
  - built-in MCP server for Claude Desktop, Claude Code CLI, Cursor, Codex, GitHub Copilot, and Antigravity: list voices, preprocess, synthesize, track jobs, and export from an AI agent.

## Sample Script (Homographs & Dialogue)

A Russian stress-test script packed with homographs (*за́мок/замо́к*, *хло́пок/хлопо́к*, *а́тлас/атла́с*, *сто́ит/стои́т*, *и́рис/ири́с*, *пла́чу/плачу́*, *му́ка/мука́*) for testing preprocessing and multi-speaker synthesis with the `narrator`, `voice1`, `voice2` samples in [scripts/demo_voices/](scripts/demo_voices/):

```text
[narrator]
Не тот замок

В полночь Мира и Борис добрались до старого замка. На воротах висел ржавый замок.

[voice1]
Этот замок придётся сломать.

[voice2]
Весь замок? Борис, у нас один молоток.

[voice1]
Не замок. Замок. Вон тот, на воротах.

[narrator]
Раздался хлопок. Ворота открылись сами. За ними стоял мешок. На мешке было написано: «Хлопок».

[voice2]
Отлично. Я чуть не умерла от страха из-за мешка ваты.

[narrator]
В караульной нашлись атлас подземелий и свёрток. Внутри был красный атлас, а в нём лежал ключ.

[voice1]
Вот он! Сколько стоит такой ключ?

[voice2]
Не знаю, сколько стоит ключ, но за твоей спиной стоит стражник.

[narrator]
Стражник поднял табличку: «Вход: один ирис». Борис достал из кармана увядший ирис.

[voice2]
Он просит конфету, а не цветок. Держи, у меня есть.

[voice1]
Почему каждый раз плачу я?

[voice2]
Плачу я. А ты, кажется, уже плачешь.

[narrator]
Стражник съел конфету и указал на две двери. На одной было написано «Мука», на другой «Мука».

[voice1]
Пойдём туда, где мука. В худшем случае испечём хлеб.

[voice2]
Согласна. На сегодня с меня муки хватит.
```

## Running from DMG (macOS Apple Silicon)

1. Drag `RuVoice.app` into **Applications** (`/Applications`).
2. Because the DMG is currently unsigned, macOS Gatekeeper may warn on first launch. Open it via **Right-click → Open**, or clear the quarantine attribute in Terminal:

```sh
xattr -cr /Applications/RuVoice.app
```

RuVoice uses your installed Python 3.12 and creates its own virtual environment on first launch. In the setup window, choose an engine to download or click "Download later". You can test synthesis immediately on the built-in demo scene and then switch to your own script.

After editing the script, click "Озвучить" (Synthesize) again. The resulting audio can be exported as a single WAV/MP3 or per-utterance WAV files.

## Running from Source (macOS Apple Silicon)

1. Create a Python virtual environment and install dependencies:

```sh
python3.12 -m venv .venv-mlx
.venv-mlx/bin/pip install -r requirements.txt
```

2. Build / run the desktop app (`app/`):

```sh
cd app
npm install
npm run tauri dev
```

## MCP Server (`scripts/ruvoice_mcp.py`)

`ruvoice_mcp.py` is a lightweight `stdio` server (JSON-RPC 2.0) running on top of the local `voice_daemon.py` for connecting to Claude Desktop, Cursor, Codex, and other MCP clients.

- **Tools**: `list_voices`, `preprocess_text`, `synthesize`, `get_job`, `cancel_job`, `export_audio`, `export_pipeline` (exports sliced lines, `track.wav`, `subtitles.srt`, `script.rpy`, `manifest.csv`, and `manifest.json` with optional LUFS loudness normalization).
- **Resources**: `Pronunciation Dictionary` and `Latest Synthesis Job`.

Manual smoke run:

```sh
.venv-mlx/bin/python scripts/ruvoice_mcp.py
```

### Connecting MCP Clients

Launch **RuVoice** first so it starts the local `voice_daemon.py` service. You can copy ready-to-use paths for Python, the script, and `RUVOICE_DATA_DIR` directly inside the app via **Инструменты → Подключение MCP…** (Tools → MCP Connection…).

1. **Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "ruvoice": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/path/to/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

2. **Claude Code CLI** (single command or `.mcp.json` in your project):

```sh
claude mcp add --transport stdio ruvoice \
  --env RUVOICE_DATA_DIR=/path/to/RUVOICE_DATA_DIR \
  -- /path/to/venv/bin/python /path/to/scripts/ruvoice_mcp.py
```

3. **Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.ruvoice]
command = "/path/to/venv/bin/python"
args = ["/path/to/scripts/ruvoice_mcp.py"]

[mcp_servers.ruvoice.env]
RUVOICE_DATA_DIR = "/path/to/RUVOICE_DATA_DIR"
```

4. **GitHub Copilot (VS Code)** — `.vscode/mcp.json` in your project (or global `mcp.json` via `MCP: Open User Configuration`):

```json
{
  "servers": {
    "ruvoice": {
      "type": "stdio",
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/path/to/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

5. **Antigravity (AGY)** — add `mcpServers.ruvoice` to your MCP config (`~/.gemini/antigravity/mcp_config.json` or via client MCP settings):

```json
{
  "mcpServers": {
    "ruvoice": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/path/to/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

## CLI & Tests

```sh
# Unit tests for Russian preprocessing and voice scanner
.venv-mlx/bin/python scripts/verify-voice-dehyphenator.py

# Integration tests for HTTP/SSE daemon and MCP export (mock engines)
.venv-mlx/bin/python -m unittest -v scripts/test_voice_daemon.py scripts/test_model_downloads.py

# Markup parser and voice mapping tests (UI)
cd app && npm test

# Rust Tauri backend tests
cargo test --manifest-path app/src-tauri/Cargo.toml

# Batch synthesis from a JSON manifest
.venv-mlx/bin/python scripts/voice-scenario-mlx.py --scenario tracks.json --engine qwen --out-dir ./out
```

## Linguistic References & Sources

- **D. E. Rosenthal's Russian Spelling & Style Reference** — phonetic single-word de-hyphenation rules in [dehyphenator.py](scripts/ruvoice/dehyphenator.py): all 8 compound prepositions (*из-за, из-под, по-за, по-над, по-под, с-под, для-ради, за-ради*), *по-* adverbs, compound color/taste adjectives with connecting vowels *-о-/-е-*, and compass points.
- **`e2yo/eyo-kernel` dictionary (MIT)** — safe `ё` restoration dictionary (107,262 unambiguous word forms) in [yoficator.py](scripts/ruvoice/yoficator.py) and [scripts/data/eyo_safe.txt](scripts/data/eyo_safe.txt).
- **OpenCorpora / `pymorphy3`** — morphological analysis and case agreement for expanding numbers, dates, and ordinals in [numerals.py](scripts/ruvoice/numerals.py).
- **Silero Stress (`snakers4/silero-stress`, MIT)** — neural stress placement and homograph dictionary in [stress.py](scripts/ruvoice/stress.py).
- **ITU-R BS.1770 / EBU R128 (`pyloudnorm`)** — integrated loudness standard for normalizing dialogue lines (−16 LUFS, true peak ≤ −1.5 dBTP) during pipeline export in [lufs_normalize.py](scripts/ruvoice/lufs_normalize.py).

## Commercial Use & Rights

- Generated audio may be used in commercial projects (Steam games, videos, podcasts): RuVoice and all bundled/downloadable models are distributed under permissive licenses (**MIT** for RuVoice, Chatterbox, Whisper, and Silero Stress; **Apache-2.0** for Qwen3-TTS).
- **RuVoice attribution**: when publishing or commercially distributing generated audio (in game credits, video/podcast descriptions, or acknowledgements), you must credit **RuVoice** (e.g., `Voiceover generated with RuVoice` / `Озвучено с помощью RuVoice`).
- Cloning a voice without rights or explicit consent from the recording owner is prohibited. The user bears full responsibility for the legality of source voice samples.
- The software and models are provided "AS IS", without warranty. See [docs/legal.md](docs/legal.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## License

[MIT](LICENSE)
