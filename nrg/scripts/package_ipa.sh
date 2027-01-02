#!/usr/bin/env bash
# Package the Godot iOS editor static library into an unsigned IPA.
# Usage: scripts/package_ipa.sh <path-to-libgodot.ios.editor.arm64.a> [output-dir]
set -euo pipefail

LIB="${1:?usage: package_ipa.sh <libgodot.ios.editor.arm64.a> [output-dir]}"
OUT_DIR="${2:-dist}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="NRG Engine"
APP_DIR="$OUT_DIR/Payload/$APP_NAME.app"

SDK_PATH="$(xcrun --sdk iphoneos --show-sdk-path)"
echo "SDK: $SDK_PATH"
echo "Library: $LIB ($(du -h "$LIB" | cut -f1))"

rm -rf "$OUT_DIR/Payload"
mkdir -p "$APP_DIR/Frameworks"

# Frameworks used by drivers/apple_embedded, platform/ios, coreaudio,
# text_server and the Metal/GLES3 rendering drivers (from source imports).
FRAMEWORKS=(
  Foundation UIKit QuartzCore CoreGraphics CoreText
  Metal OpenGLES
  AVFoundation AVFAudio AudioToolbox CoreAudio
  CoreMotion CoreHaptics GameController
  Security SystemConfiguration
)
echo "Frameworks: ${FRAMEWORKS[*]}"
FW_FLAGS=()
for fw in "${FRAMEWORKS[@]}"; do
  FW_FLAGS+=(-framework "$fw")
done

# Swift runtime search path (app.swift @main lives in the static lib).
SWIFTC="$(xcrun --find swiftc)"
TOOLCHAIN_SWIFT_LIB="$(dirname "$SWIFTC")/../lib/swift/iphoneos"
echo "Swift lib dir: $TOOLCHAIN_SWIFT_LIB"

# -force_load: nothing references the SwiftUI @main object, so a normal
# static link would drop it (and most of the editor) as dead code.
clang++ -arch arm64 -isysroot "$SDK_PATH" -miphoneos-version-min=17.0 \
  -c "$ROOT/wrapper/plugins_stub.cpp" -o "$OUT_DIR/plugins_stub.o"

clang++ \
  -arch arm64 \
  -isysroot "$SDK_PATH" \
  -miphoneos-version-min=17.0 \
  -Wl,-force_load,"$LIB" \
  -Wl,-dead_strip \
  "$OUT_DIR/plugins_stub.o" \
  "${FW_FLAGS[@]}" \
  -L"$TOOLCHAIN_SWIFT_LIB" \
  -Wl,-rpath,@executable_path/Frameworks \
  -lc++ -lz -liconv -lsqlite3 \
  -o "$APP_DIR/$APP_NAME"

echo "Linked binary: $(du -h "$APP_DIR/$APP_NAME" | cut -f1)"
file "$APP_DIR/$APP_NAME" || true
echo "Linked libraries:"
otool -L "$APP_DIR/$APP_NAME" || true

# Embed Swift back-deployment dylibs if the binary references any.
if otool -L "$APP_DIR/$APP_NAME" | grep -q "@rpath/libswift"; then
  for dylib in "$TOOLCHAIN_SWIFT_LIB"/libswift*.dylib; do
    [ -e "$dylib" ] && cp "$dylib" "$APP_DIR/Frameworks/"
  done
  echo "Embedded Swift dylibs: $(ls "$APP_DIR/Frameworks" | wc -l | tr -d ' ')"
fi

cp "$ROOT/wrapper/Info.plist" "$APP_DIR/Info.plist"
# Icon is stored base64 in the repo (text-only pushes); decode + resize.
base64 -D -i "$ROOT/wrapper/AppIcon-1024.png.b64" -o "$APP_DIR/AppIcon-1024.png"
sips -z 120 120 "$APP_DIR/AppIcon-1024.png" --out "$APP_DIR/AppIcon60x60@2x.png" >/dev/null
sips -z 180 180 "$APP_DIR/AppIcon-1024.png" --out "$APP_DIR/AppIcon60x60@3x.png" >/dev/null
sips -z 152 152 "$APP_DIR/AppIcon-1024.png" --out "$APP_DIR/AppIcon76x76@2x.png" >/dev/null
sips -z 167 167 "$APP_DIR/AppIcon-1024.png" --out "$APP_DIR/AppIcon83.5x83.5@2x.png" >/dev/null
cp "$ROOT/../LICENSE.txt" "$APP_DIR/LICENSE.txt" 2>/dev/null || true
cp "$ROOT/NOTICE" "$APP_DIR/NOTICE.txt" 2>/dev/null || true

# Compile the launch storyboard if ibtool is available; the app also
# works without it (Godot view controller skips a missing overlay).
if xcrun --find ibtool >/dev/null 2>&1; then
  xcrun ibtool --compile "$APP_DIR/Launch Screen.storyboardc" \
    "$ROOT/wrapper/Launch Screen.storyboard" \
    --minimum-deployment-target 14.0 || echo "WARNING: ibtool failed, continuing without launch storyboard"
fi

# Ad-hoc sign so sideload tools accept the bundle structure; the IPA is
# still unsigned for distribution (ESign/GBox re-sign on install).
codesign --force --sign - --timestamp=none "$APP_DIR" || echo "WARNING: ad-hoc codesign failed"

mkdir -p "$OUT_DIR"
IPA="$OUT_DIR/NRG-Engine-unsigned.ipa"
rm -f "$IPA"
(cd "$OUT_DIR" && zip -qry "NRG-Engine-unsigned.ipa" Payload)
echo "IPA: $IPA ($(du -h "$IPA" | cut -f1))"
unzip -l "$IPA" | head -30
