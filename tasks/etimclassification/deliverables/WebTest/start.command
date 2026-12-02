#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
task="$(cd "$here/../.." && pwd)"
python_bin="${ETIM_PYTHON:-python3}"
if [[ "$(uname -s)" == Darwin ]]; then
    if [[ "$(uname -m)" != arm64 ]]; then
        echo "Run WebTest from a native Apple Silicon terminal." >&2
        exit 1
    fi
    uv_bin="$task/.artifacts/webtest-tools/macos-arm64/uv"
    python_root="$task/.artifacts/webtest-tools/macos-arm64/python"
    bundled_python="$python_root/bin/python3.12"
    wheels="$task/.artifacts/webtest-wheels/macos-arm64-py312"
    if [[ ! -x "$uv_bin" || ! -x "$bundled_python" || ! -d "$wheels" ]]; then
        echo "Copy the task's hidden .artifacts directory, including uv, Python and the Mac wheels." >&2
        exit 1
    fi
    export UV_CACHE_DIR="$task/.artifacts/webtest-uv-cache"
    venv="$task/.venv/WebTest-uv-py312"
    if [[ ! -x "$venv/bin/python" ]] || ! "$venv/bin/python" -c '
import sys
from pathlib import Path
sys.exit(Path(sys.base_prefix).resolve() != Path(sys.argv[1]).resolve())
' "$python_root"; then
        "$uv_bin" --no-config --offline venv --allow-existing --no-project --no-python-downloads \
            --python "$bundled_python" "$venv"
    fi
    python_bin="$venv/bin/python"
    "$uv_bin" --no-config --offline pip sync --python "$python_bin" --no-index --find-links "$wheels" \
        "$here/macos-arm64.requirements.txt"
else
    export PYTHONPATH="$task/.artifacts/etim-stack:$task/.artifacts/etim-compatible:$task/.artifacts/etim-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
export HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$task/.artifacts/hf-modules"
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$python_bin" -u "$here/server.py" "$@"
