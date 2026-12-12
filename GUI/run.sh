#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [[ -x ../.venv_gui/bin/python ]]; then PY=../.venv_gui/bin/python; else PY=python3; fi
exec "$PY" app.py "$@"
