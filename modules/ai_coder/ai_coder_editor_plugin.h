/**************************************************************************/
/*  ai_coder_editor_plugin.h                                              */
/**************************************************************************/

#pragma once

#include "editor/plugins/editor_plugin.h"

class Button;
class CheckBox;
class EditorDock;
class HTTPRequest;
class Label;
class LineEdit;
class TextEdit;
class VBoxContainer;

class AICoderEditorPlugin : public EditorPlugin {
	GDCLASS(AICoderEditorPlugin, EditorPlugin)

	enum Provider {
		PROVIDER_OPENAI,
		PROVIDER_GEMINI,
	};

	EditorDock *dock = nullptr;
	VBoxContainer *content = nullptr;
	LineEdit *provider_edit = nullptr;
	LineEdit *model_edit = nullptr;
	LineEdit *endpoint_edit = nullptr;
	LineEdit *api_key_edit = nullptr;
	TextEdit *prompt_edit = nullptr;
	TextEdit *response_edit = nullptr;
	Label *status_label = nullptr;
	CheckBox *shell_enabled = nullptr;
	HTTPRequest *http_request = nullptr;
	Button *approve_button = nullptr;
	Button *deny_button = nullptr;

	Dictionary pending_tool;
	bool has_pending_tool = false;
	String pending_summary;

	void _send_prompt();
	void _save_settings();
	void _set_shell_enabled(bool p_enabled);
	void _on_request_completed(int p_result, int p_code, const PackedStringArray &p_headers, const PackedByteArray &p_body);
	void _set_status(const String &p_status);
	void _show_tool_approval(const String &p_name, const Dictionary &p_arguments);
	void _approve_tool();
	void _deny_tool();
	void _execute_tool(const String &p_name, const Dictionary &p_arguments);
	void _run_test_runner();
	void _write_project_file(const String &p_path, const String &p_contents);
	void _remove_project_file(const String &p_path);
	void _add_scene_node(Node *p_parent, Node *p_node, Node *p_owner);
	void _remove_scene_node(Node *p_parent, Node *p_node);
	String _resolve_project_path(const String &p_path) const;
	String _tool_schema() const;

protected:
	static void _bind_methods();

public:
	String get_plugin_name() const override;
	AICoderEditorPlugin();
	~AICoderEditorPlugin();
};
