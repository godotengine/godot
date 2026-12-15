#ifndef ARABICSCRIPT_MODULE_INFO_H
#define ARABICSCRIPT_MODULE_INFO_H

#include "core/object/ref_counted.h"

class ArabScriptModuleInfo : public RefCounted {
    GDCLASS(ArabScriptModuleInfo, RefCounted);

protected:
    static void _bind_methods();

public:
    String get_language_name() const;
};

#endif // ARABICSCRIPT_MODULE_INFO_H
