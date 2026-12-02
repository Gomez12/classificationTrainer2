#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec ../../tools/runtime-python server.py "$@"
