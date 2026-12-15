#include "register_types.h"

#include "core/object/class_db.h"
#include "arabicscript_module_info.h"

void initialize_arabicscript_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }

    ClassDB::register_class<ArabScriptModuleInfo>();
}

void uninitialize_arabicscript_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
}
