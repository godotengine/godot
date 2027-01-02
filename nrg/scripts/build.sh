#!/usr/bin/env bash
# NRG Engine iOS build: Godot editor (target=editor) -> unsigned IPA.
# Run from the repository root by .github/workflows/nrg-build.yml.
set -euo pipefail

sw_vers
xcodebuild -version
xcrun --sdk iphoneos --show-sdk-path
python3 --version

python3 -m pip install --break-system-packages "scons>=4.8" zstandard

scons platform=ios target=editor arch=arm64 optimize=size \
  debug_symbols=no lto=none vulkan=no metal=yes opengl3=yes \
  accesskit=no module_text_server_fb_enabled=no \
  cache_path=.scons_cache -j"$(sysctl -n hw.ncpu)" 2>&1 | tee build.log

ls -lh bin/
LIB="$(ls bin/libgodot.ios.editor.arm64.a)"
chmod +x nrg/scripts/package_ipa.sh
nrg/scripts/package_ipa.sh "$LIB" dist 2>&1 | tee package.log
