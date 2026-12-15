#include "arabicscript_module_info.h"

#include "core/object/class_db.h"

void ArabScriptModuleInfo::_bind_methods() {
    ClassDB::bind_method(D_METHOD("get_language_name"),
            &ArabScriptModuleInfo::get_language_name);
}

String ArabScriptModuleInfo::get_language_name() const {
    return "ArabScript";
}
