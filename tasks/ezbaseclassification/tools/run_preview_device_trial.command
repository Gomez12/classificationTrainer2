#!/bin/bash
set -eu

if [[ $# -ne 2 ]]; then
    printf '%s\n' 'Usage: run_preview_device_trial.command SESSION CONFIG_PATH' >&2
    exit 2
fi

tools_dir=$(cd -- "$(dirname -- "$0")" && pwd)
task_dir=$(cd -- "$tools_dir/.." && pwd)
repo_dir=$(cd -- "$task_dir/../.." && pwd)
config=$2
if [[ "$config" != /* ]]; then
    config="$repo_dir/$config"
fi

export EZBASE_TEACHER_SESSION="$1"
export PYTHONPATH="$repo_dir:$tools_dir"
exec "$repo_dir/.venv/bin/python" -B "$tools_dir/teacher.py" launch "$config"
