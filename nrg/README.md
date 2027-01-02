# NRG Engine (iOS)

NRG Engine is an iOS game-engine app built from the Godot Engine source
(MIT, see `LICENSE.txt` in the repository root), version 4.9-dev
(upstream master), on the `nrg-engine-4.8` branch. Developer by NGI
Studio. NRG Engine is independently built from
Godot and is not an official Godot Foundation product.

## What is changed vs upstream Godot

- Single-process relaunch (`drivers/apple_embedded/`, `platform/ios/main_ios.mm`):
  iOS cannot spawn processes, so Project Manager -> Editor -> Play -> Editor
  transitions tear down and re-initialize Godot in the same process.
  Play mode shows a native Stop button; save before Play.
- iOS sandbox paths: editor data/config in `Library/Application Support`,
  projects default to `Documents/Projects` (visible in the Files app).
- Touch: long-press and two-finger tap act as right click; the virtual
  keyboard gets an accessory row (Tab, Esc, arrows, code symbols).

## Build

Codemagic workflow `nrg-engine-4.8` (see `codemagic.yaml`) runs
`nrg/scripts/build.sh` on a macOS instance and publishes
`dist/NRG-Engine-unsigned.ipa` (install with ESign/GBox or similar).

## v1 limits

- GDScript only (no C#/.NET on iOS).
- No dynamically loaded third-party native GDExtensions.
- Mobile (Metal) / Compatibility (GLES3) renderers; no Forward+.
- No in-app standalone export yet (planned via GitHub Actions later).
- No live debugger/breakpoints (editor and game run sequentially).
