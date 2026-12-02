"""Build and run the 2dog port regressions; without --archive only the header-only checks run.

Works on a clean checkout: generated engine headers are written into the output directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--emscripten", type=Path, required=True)
parser.add_argument("--archive", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
subprocess.run([sys.executable, str(root / "drivers/webgpu/dependencies.py")], check=True)
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
compiler = args.emscripten.resolve() / "em++.py"
driver = root / "drivers/webgpu"
common = [
    f"-I{driver / 'tint_cli'}",
    f"-I{driver}",
    f"-I{root}",
    f"-I{root / 'thirdparty/tint'}",
    f"-I{root / 'thirdparty/spirv-tools/include'}",
    f"-I{root / 'thirdparty/spirv-headers-webgpu/include'}",
    "-std=c++20",
    "-fwasm-exceptions",
    "-sSTACK_SIZE=5242880",
    "-sALLOW_MEMORY_GROWTH=1",
    "-sENVIRONMENT=node",
    "-sASSERTIONS=1",
]
archive_tests = (
    "storage_access",
    "binding_array_literals",
    "tint_resource_usage",
    "tint_legacy_parse",
    "shader_edge_cases",
)
if not args.archive:
    print(f"Skipping the archive regressions without --archive: {', '.join(archive_tests)}")
for name in archive_tests if args.archive else ():
    sources = [str(root / f"drivers/webgpu/tests/{name}_test.cpp")]
    if name != "tint_legacy_parse":
        sources.append(str(driver / "spirv_preprocess.cpp"))
        sources.append(str(driver / "tint_wrapper.cpp"))
        sources.append(str(root / "thirdparty/tint/src/tint/lang/wgsl/inspector/inspector.cc"))
    target = output / f"{name}.js"
    subprocess.run(
        [sys.executable, str(compiler), *sources, str(args.archive.resolve()), *common, "-o", str(target)],
        check=True,
        env=os.environ.copy(),
    )
    subprocess.run(["node", str(target)], check=True)

# The portability checks include only their own header and need no web archive.
target = output / "shader_portability.js"
subprocess.run(
    [
        sys.executable,
        str(compiler),
        str(root / "drivers/webgpu/tests/shader_portability_test.cpp"),
        f"-I{root}",
        "-std=c++17",
        "-sENVIRONMENT=node",
        "-sASSERTIONS=1",
        "-o",
        str(target),
    ],
    check=True,
    env=os.environ.copy(),
)
subprocess.run(["node", str(target)], check=True)

# Header-only driver helpers build against the real engine headers instead of the converter shims. The engine
# headers include gdextension_interface.gen.h, which only an engine build generates. Regenerate it on every run, so a
# reused output directory never shadows the current interface.
generated = output / "gen"
sys.path[:0] = [str(root), str(root / "core/extension")]
import make_interface_header  # noqa: E402 (needs the sys.path entries above)

(generated / "core/extension").mkdir(parents=True, exist_ok=True)
make_interface_header.run(
    [str(generated / "core/extension/gdextension_interface.gen.h")],
    [str(root / "core/extension/gdextension_interface.json")],
    None,
)
target = output / "texel_convert.js"
port = root / "thirdparty/emdawnwebgpu/emdawnwebgpu.port.py"
subprocess.run(
    [
        sys.executable,
        str(compiler),
        str(root / "drivers/webgpu/tests/texel_convert_test.cpp"),
        f"-I{generated}",
        f"-I{root}",
        f"-I{root / 'platform/web'}",
        f"-I{driver}",
        f"--use-port={port}",
        "-std=c++17",
        "-DWEBGPU_ENABLED",
        "-sENVIRONMENT=node",
        "-sASSERTIONS=1",
        "-o",
        str(target),
    ],
    check=True,
    env=os.environ.copy(),
)
subprocess.run(["node", str(target)], check=True)
