#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "🎙️  RuVoice — установка зависимостей для локального запуска"
echo ""

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [ "$OS_NAME" != "Darwin" ] || [ "$ARCH_NAME" != "arm64" ]; then
  echo "⚠ Внимание: RuVoice рассчитан на macOS Apple Silicon (arm64), обнаружено: $OS_NAME ($ARCH_NAME)."
fi

# 1. Find suitable Python >= 3.12 (requirements.lock pins networkx==3.7, which needs Python >= 3.12)
PYTHON_BIN=""
for candidate in python3.12 python3.13 python3.14 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.14 /opt/homebrew/bin/python3 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "✕ Не найден Python 3.12+."
  echo "  Установите через Homebrew: brew install python@3.12"
  exit 1
fi
echo "✓ Python: $PYTHON_BIN ($($PYTHON_BIN --version))"

# 2. Create/update .venv-mlx
if [ ! -x "$ROOT_DIR/.venv-mlx/bin/python" ]; then
  echo "📦 Создаю виртуальное окружение .venv-mlx..."
  "$PYTHON_BIN" -m venv "$ROOT_DIR/.venv-mlx"
else
  echo "✓ Окружение .venv-mlx уже существует."
fi

echo "📦 Устанавливаю Python/MLX зависимости из requirements.lock (--require-hashes)..."
"$ROOT_DIR/.venv-mlx/bin/pip" install --require-hashes -r "$ROOT_DIR/requirements.lock"
touch "$ROOT_DIR/.venv-mlx/.ready"

# 3. Check Rust/cargo
if ! command -v cargo >/dev/null 2>&1; then
  if [ -d "/opt/homebrew/bin" ]; then
    export PATH="/opt/homebrew/bin:$PATH"
  fi
  if [ -d "$HOME/.cargo/bin" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "✕ Не найден Rust/cargo. Установите через Homebrew: brew install rust"
  exit 1
fi
echo "✓ Rust: $(cargo --version)"

# 4. Check Node.js & npm
if ! command -v npm >/dev/null 2>&1; then
  echo "✕ Не найден Node.js/npm. Установите через Homebrew: brew install node"
  exit 1
fi
echo "✓ Node.js: $(node --version), npm: $(npm --version)"

echo "📦 Устанавливаю npm-зависимости в app/ (npm ci)..."
(cd "$ROOT_DIR/app" && npm ci)

# 5. Prepare local voice-samples directory
mkdir -p "$ROOT_DIR/.local/voice-samples"

echo ""
echo "✅ Установка завершена!"
echo "   1. Положите .wav/.mp3/.aac образцы голосов в .local/voice-samples/ (или выберите свою папку в приложении)."
echo "   2. Запустите приложение: ./run.sh"
echo "   3. При первой генерации TTS/Whisper модели скачаются автоматически с прогрессом."
