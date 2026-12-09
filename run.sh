#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -x "$ROOT_DIR/.venv-mlx/bin/python" ]; then
  echo "✕ Не найдено Python-окружение .venv-mlx."
  echo "  Создайте его командой:"
  echo "  python3.12 -m venv .venv-mlx && .venv-mlx/bin/pip install -r requirements.txt"
  exit 1
fi

if ! command -v cargo >/dev/null 2>&1; then
  if [ -d "/opt/homebrew/bin" ]; then
    export PATH="/opt/homebrew/bin:$PATH"
  fi
  if [ -d "$HOME/.cargo/bin" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "✕ Не найден Rust/cargo. Установите через 'brew install rust' или rustup."
  exit 1
fi

if [ ! -d "$ROOT_DIR/app/node_modules" ]; then
  echo "📦 Устанавливаю npm-зависимости в app/..."
  (cd "$ROOT_DIR/app" && npm install)
fi

echo "🚀 Запускаю RuVoice..."
cd "$ROOT_DIR/app"
exec npm run tauri dev -- "$@"
