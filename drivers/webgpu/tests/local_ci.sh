#!/usr/bin/env bash
# Focused port checks; the compiler suite requires bin/tint_convert_cli (drivers/webgpu/tint_cli/build.sh).
set -euo pipefail
cd "$(dirname "$0")/../../.."

for tool in uv node; do
    command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
done

uv run --no-project python -m unittest discover -s drivers/webgpu/tests -p 'test_*.py' -v
node --test drivers/webgpu/tests/engine_boot.test.mjs
node drivers/webgpu/tests/preprocessing_tests/run_tests.mjs

if command -v glslangValidator >/dev/null; then
    bash drivers/webgpu/tests/shader_corpus/compile_fixtures.sh --check
else
    echo "Skipping the shader fixture drift check: glslangValidator is not installed."
fi

# Needs an Emscripten SDK; shader_portability and the other archive checks also need a built web archive.
if [[ -n "${WEBGPU_EMSCRIPTEN:-}" ]]; then
    archive_args=()
    [[ -n "${WEBGPU_PORT_ARCHIVE:-}" ]] && archive_args=(--archive "$WEBGPU_PORT_ARCHIVE")
    uv run --no-project python drivers/webgpu/tests/run_port_regressions.py --emscripten "$WEBGPU_EMSCRIPTEN" \
        ${archive_args[@]+"${archive_args[@]}"} --output "$(mktemp -d)"
else
    echo "Skipping texel_convert_test and shader_portability_test: set WEBGPU_EMSCRIPTEN (and WEBGPU_PORT_ARCHIVE)."
fi
