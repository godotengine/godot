# ArabScript module (initial development scaffold)

This directory is the first native C++ module scaffold for the Godot source tree.

## Current contents

- `SCsub`: adds this module's C++ files to the module build.
- `config.py`: declares the module build configuration.
- `register_types.h/.cpp`: module initialization entry points.
- `compiler/lexer.h/.cpp`: an initial UTF-8 byte-oriented lexer prototype.

## Important integration status

This is **not yet a registered Godot scripting language**. The module entry points are placeholders.
The Godot source tree must also be wired to call these entry points from its module registration
code, following the exact conventions of the checked-out Godot branch. That integration is
intentionally a separate step so it can be matched to the repository's actual branch/API.

The lexer currently recognizes a starter set of Arabic keywords, identifiers, numbers, quoted
strings, basic operators, punctuation, newlines and indentation. It does not yet parse expressions,
compile scripts, execute code, or integrate with the Godot editor.

## Starter syntax

```text
متغير السرعة = 5
دالة ابدأ():
    اطبع("مرحبا")
```

## Next milestone

1. Confirm the exact Godot branch and module registration conventions.
2. Register the module in the engine.
3. Add lexer unit tests.
4. Implement parser and AST.
5. Implement a native `ScriptLanguage` and `Script`/`ScriptInstance` integration.
