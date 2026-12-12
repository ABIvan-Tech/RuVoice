# RuVoice

**Русский** | [English](README.en.md)

Локальная open-source система для озвучивания русских текстов и диалогов разными голосами на Apple Silicon (Metal GPU, `mlx-audio` + `silero-stress`).

https://github.com/user-attachments/assets/35adb6ce-a277-4531-8fb7-e1fb5976a069

> 🔊 **Пример озвучки** (сценарий «Не тот замок» ниже): [Скачать оригинал `ruvoice-output.wav`](docs/ruvoice-output.wav?raw=true)

## Возможности

- **Русский фонетический препроцессинг (`scripts/ruvoice/`)**:
  - восстановление буквы `ё` по словарю на 107 262 формы (`yoficator.py`, база `e2yo/eyo-kernel`);
  - разворачивание числительных, дат, годов и номеров в нужном падеже (`numerals.py`);
  - расстановка ударений через `silero-stress` + локальные правки (`stress.py`);
  - фонетическая дедефисация однословных конструкций после акцентуации (`dehyphenator.py`);
  - разбивка текста на речевые биты и паузы (`chunker.py`).
- **Локальные движки на Apple Silicon MLX**:
  - `qwen` (`Qwen3-TTS`): русскоязычный `siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf` (включая квантованные 8-bit и 4-bit варианты), базовые `1.7B` / `0.6B` модели `mlx-community/Qwen3-TTS-12Hz-*` с zero-shot клонированием, а также `VoiceDesign` и `CustomVoice` для создания новых голосов;
  - `chatterbox` (`mlx-community/chatterbox-multilingual-v3`) — быстрый синтез с поддержкой маркеров `[laugh]` и `[sigh]`;
  - автооптимизация длинных референсных клипов (выбор чистого 12-секундного окна) и автовыгрузка неиспользуемых моделей из unified memory при простое (`RUVOICE_IDLE_UNLOAD_SECONDS`, `POST /v1/models/unload`).
- **Десктопное приложение на Tauri (`app/`)**:
  - выбор произвольной папки с голосовыми сэмплами (`.wav` / `.mp3` и опциональные `.txt`-транскрипты) с предпрослушиванием и автоматическим **аудитом качества** (длительность, клиппинг, громкость, SNR/шум, тишина);
  - встроенный шумодав **DPDFNet2** (CPU ONNX, 48 кГц) в меню **Инструменты** для очистки зашумлённых сэмплов (`*_clean.wav`) с сохранением оригинала;
  - встроенный **генератор голосов** (`VoiceDesign` и `CustomVoice`): создание новых референсных сэмплов по текстовому описанию или из предустановленных тембров с сохранением в папку голосов;
  - редактор текста с разметкой `[voice1]` / `[narrator]` (поддерживаются также `<voice1>...</voice1>`), `<pause=1.5>`, кнопкой **авторазметки диалогов** и строгой валидацией;
  - предпросмотр текста с расставленными ударениями до запуска синтеза;
  - словарь произношения для имён и неологизмов: правка ударения, правила по основе слова, импорт и экспорт JSON/CSV;
  - экспорт пакета для Ren'Py: `.rpy`, SRT, CSV/JSON и аудио с нормализацией громкости реплик;
  - предпрослушивание выделенного фрагмента (включая многоголосые диалоги) с кэшем;
  - миниплеер с интерактивной волноформой, маркерами сегментов, живым FFT-спектром и экспортом в `.wav` / `.mp3`;
  - встроенный MCP-сервер для Claude Desktop, Cursor и Codex: голоса, препроцессинг, синтез, статус и экспорт из агента.

## Пример сценария (омографы и диалог)

Пример текста с омографами (*замок*, *хлопок*, *атлас*, *стоит*, *ирис*, *плачу*, *мука*) для проверки препроцессинга и многоголосой озвучки на сэмплах `narrator`, `voice1`, `voice2` из [scripts/demo_voices/](scripts/demo_voices/):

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

## Запуск из DMG (macOS Apple Silicon)

1. Перенеси `RuVoice.app` в папку **Программы** (`/Applications`).
2. Если macOS предупредит о неподписанном приложении (Gatekeeper): открой его через **ПКМ (правый клик) → Открыть**, либо сними карантин в терминале:

```sh
xattr -cr /Applications/RuVoice.app
```

RuVoice использует установленный Python 3.12 и при первом запуске создаёт своё окружение. В окне настройки выбери один движок для скачивания или нажми «Скачать позже». Попробовать озвучку можно на встроенной демосцене, затем вернуться к своему тексту.

После правки текста нажми «Озвучить» ещё раз. Готовую озвучку можно сохранить одним WAV или MP3 либо выгрузить реплики отдельными WAV.

## Запуск из исходников (macOS Apple Silicon)

1. Создай Python-окружение и установи зависимости:

```sh
python3.12 -m venv .venv-mlx
.venv-mlx/bin/pip install -r requirements.txt
```

2. Собери/запусти десктопное приложение (`app/`):

```sh
cd app
npm install
npm run tauri dev
```

## MCP-сервер (`scripts/ruvoice_mcp.py`)

`ruvoice_mcp.py` — лёгкий `stdio`-сервер (JSON-RPC 2.0) поверх запущенного локального демона `voice_daemon.py` для подключения к Claude Desktop, Cursor, Codex и другим MCP-клиентам.

- **Инструменты**: `list_voices`, `preprocess_text`, `synthesize`, `get_job`, `cancel_job`, `export_audio`, `export_pipeline` (экспорт нарезанных реплик, `track.wav`, `subtitles.srt`, `script.rpy`, `manifest.csv` и `manifest.json` с опциональной нормализацией LUFS).
- **Ресурсы**: `Pronunciation Dictionary` и `Latest Synthesis Job`.

Запуск вручную для проверки:

```sh
.venv-mlx/bin/python scripts/ruvoice_mcp.py
```

### Подключение MCP к клиентам

Перед подключением запусти приложение **RuVoice** (оно поднимает локальный демон `voice_daemon.py`). Готовые пути к Python, скрипту и `RUVOICE_DATA_DIR` можно скопировать прямо в приложении через **Инструменты → Подключение MCP…**.

1. **Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "ruvoice": {
      "command": "/путь/к/venv/bin/python",
      "args": ["/путь/к/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/путь/к/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

2. **Claude Code CLI** (одной командой или через `.mcp.json` в проекте):

```sh
claude mcp add --transport stdio ruvoice \
  --env RUVOICE_DATA_DIR=/путь/к/RUVOICE_DATA_DIR \
  -- /путь/к/venv/bin/python /путь/к/scripts/ruvoice_mcp.py
```

3. **Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.ruvoice]
command = "/путь/к/venv/bin/python"
args = ["/путь/к/scripts/ruvoice_mcp.py"]

[mcp_servers.ruvoice.env]
RUVOICE_DATA_DIR = "/путь/к/RUVOICE_DATA_DIR"
```

4. **GitHub Copilot (VS Code)** — `.vscode/mcp.json` в проекте (или глобальный `mcp.json` через `MCP: Open User Configuration`):

```json
{
  "servers": {
    "ruvoice": {
      "type": "stdio",
      "command": "/путь/к/venv/bin/python",
      "args": ["/путь/к/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/путь/к/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

5. **Antigravity (AGY)** — добавь блок `mcpServers.ruvoice` в конфиг MCP (`~/.gemini/antigravity/mcp_config.json` или через настройки MCP в клиенте):

```json
{
  "mcpServers": {
    "ruvoice": {
      "command": "/путь/к/venv/bin/python",
      "args": ["/путь/к/scripts/ruvoice_mcp.py"],
      "env": {
        "RUVOICE_DATA_DIR": "/путь/к/RUVOICE_DATA_DIR"
      }
    }
  }
}
```

## CLI и тесты

```sh
# Юнит-тесты русского препроцессинга и сканера голосов
.venv-mlx/bin/python scripts/verify-voice-dehyphenator.py

# Интеграционные тесты HTTP/SSE-демона и MCP-экспорта (с mock-движками)
.venv-mlx/bin/python -m unittest -v scripts/test_voice_daemon.py scripts/test_model_downloads.py

# Тесты парсера разметки и маппинга голосов (UI)
cd app && npm test

# Rust-тесты Tauri-бэкенда
cargo test --manifest-path app/src-tauri/Cargo.toml

# Пакетная генерация по JSON-манифесту
.venv-mlx/bin/python scripts/voice-scenario-mlx.py --scenario tracks.json --engine qwen --out-dir ./out
```

## Справочники и лингвистические источники

- **Справочник по правописанию и литературной правке Д. Э. Розенталя** — правила однословной фонетической дедефисации в [dehyphenator.py](scripts/ruvoice/dehyphenator.py): все 8 сложных предлогов (*из-за, из-под, по-за, по-над, по-под, с-под, для-ради, за-ради*), наречия с приставкой *по-*, сложные прилагательные оттенков и вкусов с соединительной гласной *-о-/-е-*, названия румбов сторон света.
- **Словарь `e2yo/eyo-kernel` (MIT)** — безопасный словарь восстановления буквы `ё` (107 262 формы без омографов) в [yoficator.py](scripts/ruvoice/yoficator.py) и [scripts/data/eyo_safe.txt](scripts/data/eyo_safe.txt).
- **Словарь OpenCorpora / `pymorphy3`** — морфологический анализ и согласование падежей при разворачивании числительных, дат и порядковых номеров в [numerals.py](scripts/ruvoice/numerals.py).
- **Silero Stress (`snakers4/silero-stress`, MIT)** — нейросетевой акцентуатор и словарь ударений/омографов в [stress.py](scripts/ruvoice/stress.py).
- **ITU-R BS.1770 / EBU R128 (`pyloudnorm`)** — стандарт измерения интегрированной громкости для нормализации реплик (−16 LUFS, true peak ≤ −1.5 dBTP) при экспорте пакета в [lufs_normalize.py](scripts/ruvoice/lufs_normalize.py).

## Коммерческое использование и права

- Сгенерированное аудио можно использовать в коммерческих проектах (игры в Steam, видео, подкасты): RuVoice и все встроенные/скачиваемые модели распространяются под пермиссивными лицензиями (**MIT** для RuVoice, Chatterbox, Whisper, Silero Stress; **Apache-2.0** для Qwen3-TTS).
- **Упоминание RuVoice**: при публикации или коммерческом использовании сгенерированных аудиозаписей (в титрах игры, описании видео/подкаста или разделе благодарностей) необходимо указывать, что озвучка создана с помощью **RuVoice** (например: `Озвучено с помощью RuVoice` / `Voiceover generated with RuVoice`).
- Запрещено клонировать голос без прав или явного согласия владельца записи. Пользователь несёт полную ответственность за законность исходных сэмплов.
- Приложение и модели поставляются «как есть» (AS IS), без гарантий. Подробнее: [docs/legal.md](docs/legal.md) и [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Лицензия

[MIT](LICENSE)
