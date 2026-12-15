# ArabScript - Stage 2: module registration smoke test

This stage adds a tiny RefCounted class and registers it in the SCENE initialization
phase. Its purpose is to verify that Godot discovers, compiles, and initializes the
`arabicscript` module.

## Files

- `register_types.h/.cpp`: module initialization entry points and ClassDB registration.
- `arabicscript_module_info.h/.cpp`: minimal test class exposed to Godot.
- `SCsub`: compiles module root C++ files and the lexer source folder.
- `config.py`: module build configuration.

## Important

The module folder name is `arabicscript`; therefore the entry-point names must be
`initialize_arabicscript_module` and `uninitialize_arabicscript_module`.

Godot's build system must discover the module from `modules/arabicscript`.
The source tree branch shown in the user's screenshot was `master` and its version
file indicated a development version, not a confirmed 4.7 stable checkout. Confirm
the exact branch/version before relying on version-specific APIs.

This stage does NOT yet register a ScriptLanguage, parse scripts, or execute `.ars`
files. It only verifies native module registration.
