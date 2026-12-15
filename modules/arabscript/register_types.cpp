#include "register_types.h"

void initialize_arabicscript_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }

    // The ArabScript runtime and ScriptLanguage registration will be added
    // in a later milestone, after the lexer/parser are tested.
}

void uninitialize_arabicscript_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }

    // Release module-owned resources here when they are introduced.
}
