/**************************************************************************/
/*  register_types.cpp                                                    */
/**************************************************************************/

#include "register_types.h"

#ifdef TOOLS_ENABLED
#include "ai_coder_editor_plugin.h"
#endif

void initialize_ai_coder_module(ModuleInitializationLevel p_level) {
#ifdef TOOLS_ENABLED
	if (p_level == MODULE_INITIALIZATION_LEVEL_EDITOR) {
		EditorPlugins::add_by_type<AICoderEditorPlugin>();
	}
#endif
}

void uninitialize_ai_coder_module(ModuleInitializationLevel p_level) {
}
