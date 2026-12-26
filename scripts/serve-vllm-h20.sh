#!/usr/bin/env bash
# H20 track (SM90, Qwen4-35B-A3B FP8 by default; PROFILE=27b-fp8 for Qwen3.8 comparison). All knobs live in serve-vllm.sh.
here="${BASH_SOURCE[0]%/*}"
[[ "$here" = "${BASH_SOURCE[0]}" ]] && here=.
MACHINE=h20 exec "$BASH" "$here/serve-vllm.sh" "$@"
