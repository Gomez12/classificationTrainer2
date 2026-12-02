#!/bin/bash
set -eu

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    printf '%s\n' 'This probe is for Apple Silicon macOS.'
    exit 1
fi

probe_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(cd -- "$probe_dir/../../.." && pwd)
results="$repo_dir/.artifacts/ezbaseclassification/metal-probe"
mkdir -p -- "$results"
report="$results/terminal-result.txt"
build=$(mktemp -d "$results/build.XXXXXX")
binary="$build/metal-probe"
temp_report="$build/result.txt"

status=0
{
    printf 'Local Metal probe · %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    /usr/bin/sw_vers
    if /usr/bin/xcrun swiftc -module-cache-path "$build/cache" "$probe_dir/probe_macos_metal.swift" -o "$binary"; then
        "$binary" || status=$?
    else
        status=$?
    fi
} > "$temp_report" 2>&1
mv -- "$temp_report" "$report"
cat -- "$report"
exit "$status"
