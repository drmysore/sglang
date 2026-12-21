#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Backwards-compatible Docker ENTRYPOINT for SGLang engine images.
#
# Dispatch rules:
#   - No args: exec /bin/bash
#   - Legacy `python[3] -m sglang.launch_server ...`: log deprecation notice to
#     stderr and exec unchanged
#   - Server flags (`--*` / `-*`): exec python3 -m sglang.launch_server "$@"
#   - Executable command (on PATH or an executable file path): exec unchanged
#   - Anything else: treat $1 as a positional model path and exec
#     python3 -m sglang.launch_server --model-path "$1" "${@:2}"
set -euo pipefail

if [ "$#" -eq 0 ]; then
    exec /bin/bash
fi

first="$1"
first_base="${first##*/}"

# Preserve legacy `python3 -m sglang.launch_server ...` invocations with a
# deprecation warning on stderr so stdout stays clean.
if [ "$#" -ge 3 ] && [ "$2" = "-m" ] && [ "$3" = "sglang.launch_server" ]; then
    case "${first_base}" in
        python|python3|python3.*)
            echo "WARNING: Passing '${first} -m sglang.launch_server' explicitly is deprecated; pass server flags or a model path directly to the image entrypoint instead." >&2
            exec "$@"
            ;;
    esac
fi

# Server flags (e.g. --model-path ..., --help) launch the server directly.
case "${first}" in
    -*)
        exec python3 -m sglang.launch_server "$@"
        ;;
esac

# Pass through existing executable files (e.g. /bin/bash, ./script.sh) and
# commands resolvable on PATH (e.g. bash, pytest, python3, sglang).
if [[ "${first}" == */* ]]; then
    if [ -f "${first}" ] && [ -x "${first}" ]; then
        exec "$@"
    fi
elif type -P -- "${first}" >/dev/null 2>&1; then
    exec "$@"
fi

# Otherwise treat the first argument as a positional model path (vLLM-style).
shift
exec python3 -m sglang.launch_server --model-path "${first}" "$@"
