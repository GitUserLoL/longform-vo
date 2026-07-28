#!/usr/bin/env bash
# One-time setup: creates .venv and installs dependencies.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "==> Creating virtualenv with $("$PY" --version)"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip

echo "==> Installing dependencies (this pulls ~2 GB of PyTorch, be patient)"
.venv/bin/pip install -r requirements.txt

# The `sox` Python package shells out to the SoX binary.
if ! command -v sox >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "==> Installing SoX via Homebrew"
    brew install sox
  else
    echo "!! SoX not found. Install it with your package manager (apt install sox)." >&2
  fi
fi

echo
echo "Setup complete. Start the app with:  ./run.sh"
echo "Model weights (~3.5 GB) download automatically on the first render."
