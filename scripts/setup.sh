#!/usr/bin/env bash
# Create .venv and install the project (CPU-only PyTorch) + dev tools.
# Usage: bash scripts/setup.sh        (override interpreter with PYTHON=python3.13)
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.12}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"

if [ ! -x .venv/bin/pip ]; then
  rm -rf .venv
  if ! "$PY" -m venv .venv 2>/dev/null; then
    # Some images ship Python without ensurepip; virtualenv bundles its own pip.
    rm -rf .venv
    python3 -m pip install --quiet --user virtualenv
    python3 -m virtualenv --quiet -p "$PY" .venv
  fi
fi

.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --quiet -e ".[app]" --group dev
echo "Done. Activate with: source .venv/bin/activate"
