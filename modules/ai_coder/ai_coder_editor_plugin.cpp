/**************************************************************************/
/*  ai_coder_editor_plugin.cpp                                            */
/**************************************************************************/

#include "ai_coder_editor_plugin.h"

#include "core/io/dir_access.h"
#include "core/io/file_access.h"
#include "core/io/json.h"
#include "core/os/os.h"
#include "editor/docks/editor_dock.h"
#include "editor/editor_interface.h"
#include "editor/editor_undo_redo_manager.h"
#include "editor/settings/editor_settings.h"
#include "scene/gui/box_container.h"
#include "scene/gui/button.h"
#include "scene/gui/check_box.h"
#include "scene/gui/label.h"
#include "scene/gui/line_edit.h"
#include "scene/gui/separator.h"
#include "scene/gui/text_edit.h"
#include "scene/main/http_request.h"

namespace {

const char *SETTING_PROVIDER = "ai_coder/provider";
const char *SETTING_MODEL = "ai_coder/model";
const char *SETTING_ENDPOINT = "ai_coder/endpoint";
const char *SETTING_API_KEY = "ai_coder/api_key";
const char *SETTING_SHELL_ENABLED = "ai_coder/enable_shell_tool";

void define_setting(const String &p_name, const Variant &p_default) {
	_EDITOR_DEF(p_name, p_default);
}

String json_string(const Variant &p_value) {
	return JSON::stringify(p_value, "\t");
}

} // namespace

void AICoderEditorPlugin::_bind_methods() {
	ClassDB::bind_method(D_METHOD("_write_project_file", "path", "contents"), &AICoderEditorPlugin::_write_project_file);
	ClassDB::bind_method(D_METHOD("_remove_project_file", "path"), &AICoderEditorPlugin::_remove_project_file);
	ClassDB::bind_method(D_METHOD("_add_scene_node", "parent", "node", "owner"), &AICoderEditorPlugin::_add_scene_node);
	ClassDB::bind_method(D_METHOD("_remove_scene_node", "parent", "node"), &AICoderEditorPlugin::_remove_scene_node);
}

String AICoderEditorPlugin::get_plugin_name() const {
	return "AI Coder";
}

void AICoderEditorPlugin::_set_status(const String &p_status) {
	if (status_label != nullptr) {
		status_label->set_text(p_status);
	}
}

AICoderEditorPlugin::AICoderEditorPlugin() {
	define_setting(SETTING_PROVIDER, "openai");
	define_setting(SETTING_MODEL, "gpt-4o-mini");
	define_setting(SETTING_ENDPOINT, "https://api.openai.com/v1/chat/completions");
	define_setting(SETTING_API_KEY, "");
	define_setting(SETTING_SHELL_ENABLED, false);

	EditorSettings *settings = EditorSettings::get_singleton();
	dock = memnew(EditorDock);
	dock->set_name("AICoderDock");
	dock->set_title(TTR("AI Coder"));
	dock->set_default_slot(EditorDock::DOCK_SLOT_RIGHT_UL);
	content = memnew(VBoxContainer);
	content->set_custom_minimum_size(Size2(320, 0));
	content->add_theme_constant_override("separation", 6);
	dock->add_child(content);

	Label *heading = memnew(Label);
	heading->set_text(TTR("AI Coder"));
	content->add_child(heading);

	provider_edit = memnew(LineEdit);
	provider_edit->set_placeholder(TTR("Provider: openai or gemini"));
	provider_edit->set_text(settings->get_setting(SETTING_PROVIDER));
	content->add_child(provider_edit);

	model_edit = memnew(LineEdit);
	model_edit->set_placeholder(TTR("Model"));
	model_edit->set_text(settings->get_setting(SETTING_MODEL));
	content->add_child(model_edit);

	endpoint_edit = memnew(LineEdit);
	endpoint_edit->set_placeholder(TTR("OpenAI-compatible endpoint"));
	endpoint_edit->set_text(settings->get_setting(SETTING_ENDPOINT));
	content->add_child(endpoint_edit);

	api_key_edit = memnew(LineEdit);
	api_key_edit->set_placeholder(TTR("API key (stored in Editor Settings)"));
	api_key_edit->set_secret(true);
	api_key_edit->set_text(settings->get_setting(SETTING_API_KEY));
	content->add_child(api_key_edit);

	Button *save_settings = memnew(Button);
	save_settings->set_text(TTR("Save Provider Settings"));
	save_settings->connect(SceneStringName(pressed), callable_mp(this, &AICoderEditorPlugin::_save_settings));
	content->add_child(save_settings);

	prompt_edit = memnew(TextEdit);
	prompt_edit->set_placeholder(TTR("Ask about the open project..."));
	prompt_edit->set_custom_minimum_size(Size2(0, 100));
	content->add_child(prompt_edit);

	Button *send_button = memnew(Button);
	send_button->set_text(TTR("Send"));
	send_button->connect(SceneStringName(pressed), callable_mp(this, &AICoderEditorPlugin::_send_prompt));
	content->add_child(send_button);

	shell_enabled = memnew(CheckBox);
	shell_enabled->set_text(TTR("Allow shell tool (approval still required)"));
	shell_enabled->set_pressed(settings->get_setting(SETTING_SHELL_ENABLED));
	shell_enabled->connect(SceneStringName(toggled), callable_mp(this, &AICoderEditorPlugin::_set_shell_enabled));
	content->add_child(shell_enabled);

	Button *test_button = memnew(Button);
	test_button->set_text(TTR("Run Headless Editor/Test Startup"));
	test_button->connect(SceneStringName(pressed), callable_mp(this, &AICoderEditorPlugin::_run_test_runner));
	content->add_child(test_button);

	status_label = memnew(Label);
	status_label->set_text(TTR("Ready"));
	status_label->set_autowrap_mode(TextServer::AUTOWRAP_WORD_SMART);
	content->add_child(status_label);

	response_edit = memnew(TextEdit);
	response_edit->set_editable(false);
	response_edit->set_custom_minimum_size(Size2(0, 160));
	content->add_child(response_edit);

	approve_button = memnew(Button);
	approve_button->set_text(TTR("Approve Tool"));
	approve_button->connect(SceneStringName(pressed), callable_mp(this, &AICoderEditorPlugin::_approve_tool));
	approve_button->hide();
	content->add_child(approve_button);

	deny_button = memnew(Button);
	deny_button->set_text(TTR("Deny Tool"));
	deny_button->connect(SceneStringName(pressed), callable_mp(this, &AICoderEditorPlugin::_deny_tool));
	deny_button->hide();
	content->add_child(deny_button);

	http_request = memnew(HTTPRequest);
	http_request->set_use_threads(true);
	http_request->set_timeout(90);
	http_request->connect("request_completed", callable_mp(this, &AICoderEditorPlugin::_on_request_completed));
	add_child(http_request);
	add_dock(dock);
}

AICoderEditorPlugin::~AICoderEditorPlugin() {
	if (dock != nullptr) {
		remove_dock(dock);
		dock->queue_free();
	}
}

String AICoderEditorPlugin::_tool_schema() const {
	Array tools;
	Dictionary property;

	auto add_tool = [&tools](const String &p_name, const String &p_description, const Dictionary &p_properties, const Array &p_required) {
		Dictionary schema;
		schema["type"] = "object";
		schema["properties"] = p_properties;
		schema["required"] = p_required;
		Dictionary function;
		function["name"] = p_name;
		function["description"] = p_description;
		function["parameters"] = schema;
		Dictionary tool;
		tool["type"] = "function";
		tool["function"] = function;
		tools.push_back(tool);
	};

	Dictionary properties;
	Array required;
	property["type"] = "string";
	properties["path"] = property;
	required.push_back("path");
	add_tool("read_file", "Read a project text file.", properties, required);
	add_tool("list_files", "List files and directories under a project path.", properties, required);

	properties.clear();
	required.clear();
	properties["path"] = Dictionary();
	properties["path"]["type"] = "string";
	properties["content"] = Dictionary();
	properties["content"]["type"] = "string";
	required.push_back("path");
	required.push_back("content");
	add_tool("write_file", "Write a project text file; changes are undoable.", properties, required);

	add_tool("get_scene_tree", "Describe the currently edited scene tree.", Dictionary(), Array());

	properties.clear();
	required.clear();
	properties["parent_path"] = Dictionary();
	properties["parent_path"]["type"] = "string";
	properties["name"] = Dictionary();
	properties["name"]["type"] = "string";
	properties["type"] = Dictionary();
	properties["type"]["type"] = "string";
	required.push_back("parent_path");
	required.push_back("name");
	required.push_back("type");
	add_tool("create_node", "Create a Node-derived child in the edited scene; changes are undoable.", properties, required);

	properties.clear();
	required.clear();
	properties["command"] = Dictionary();
	properties["command"]["type"] = "string";
	required.push_back("command");
	add_tool("run_shell", "Run an explicitly approved shell command (disabled unless enabled in the dock).", properties, required);
	add_tool("run_tests", "Run the current project in headless editor mode after explicit approval.", Dictionary(), Array());

	return json_string(tools);
}

void AICoderEditorPlugin::_save_settings() {
	EditorSettings *settings = EditorSettings::get_singleton();
	settings->set_setting(SETTING_PROVIDER, provider_edit->get_text().strip_edges());
	settings->set_setting(SETTING_MODEL, model_edit->get_text().strip_edges());
	settings->set_setting(SETTING_ENDPOINT, endpoint_edit->get_text().strip_edges());
	settings->set_setting(SETTING_API_KEY, api_key_edit->get_text());
	_set_status(TTR("Provider settings saved."));
}

void AICoderEditorPlugin::_set_shell_enabled(bool p_enabled) {
	EditorSettings::get_singleton()->set_setting(SETTING_SHELL_ENABLED, p_enabled);
}

void AICoderEditorPlugin::_send_prompt() {
	_save_settings();
	EditorSettings *settings = EditorSettings::get_singleton();

	const String prompt = prompt_edit->get_text().strip_edges();
	if (prompt.is_empty()) {
		_set_status(TTR("Enter a prompt first."));
		return;
	}
	if (http_request->get_http_client_status() != HTTPClient::STATUS_DISCONNECTED) {
		_set_status(TTR("A request is already in progress."));
		return;
	}

	const String provider = String(settings->get_setting(SETTING_PROVIDER)).to_lower();
	const String model = settings->get_setting(SETTING_MODEL);
	const String api_key = settings->get_setting(SETTING_API_KEY);
	Dictionary payload;
	String url;
	Vector<String> headers;
	headers.push_back("Content-Type: application/json");

	if (api_key.is_empty() || model.is_empty()) {
		_set_status(TTR("Configure a model and API key."));
		return;
	}

	if (provider == "gemini") {
		url = vformat("https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s", model.uri_encode(), api_key.uri_encode());
		Array contents;
		Dictionary user_content;
		Array parts;
		Dictionary user_part;
		user_part["text"] = prompt;
		parts.push_back(user_part);
		user_content["role"] = "user";
		user_content["parts"] = parts;
		contents.push_back(user_content);
		payload["contents"] = contents;

		Array declarations;
		Dictionary declaration;
		Array function_declarations;
		JSON parser;
		parser.parse(_tool_schema());
		Array openai_tools = parser.get_data();
		for (int i = 0; i < openai_tools.size(); i++) {
			Dictionary function_tool = openai_tools[i];
			Dictionary fn = function_tool["function"];
			Dictionary gemini_fn;
			gemini_fn["name"] = fn["name"];
			gemini_fn["description"] = fn["description"];
			gemini_fn["parameters"] = fn["parameters"];
			function_declarations.push_back(gemini_fn);
		}
		declaration["functionDeclarations"] = function_declarations;
		declarations.push_back(declaration);
		payload["tools"] = declarations;
	} else if (provider == "openai" || provider == "openai-compatible") {
		url = settings->get_setting(SETTING_ENDPOINT);
		if (url.is_empty()) {
			_set_status(TTR("Set an OpenAI-compatible endpoint."));
			return;
		}
		headers.push_back("Authorization: Bearer " + api_key);
		Dictionary message;
		message["role"] = "user";
		message["content"] = prompt;
		Array messages;
		messages.push_back(message);
		payload["model"] = model;
		payload["messages"] = messages;
		JSON parser;
		parser.parse(_tool_schema());
		payload["tools"] = parser.get_data();
		payload["tool_choice"] = "auto";
	} else {
		_set_status(TTR("Provider must be openai or gemini."));
		return;
	}

	Error err = http_request->request(url, headers, HTTPClient::METHOD_POST, json_string(payload));
	if (err != OK) {
		_set_status(vformat(TTR("Could not start request (error %d)."), err));
		return;
	}
	response_edit->clear();
	_set_status(TTR("Waiting for provider response..."));
}

void AICoderEditorPlugin::_on_request_completed(int p_result, int p_code, const PackedStringArray &p_headers, const PackedByteArray &p_body) {
	if (p_result != HTTPRequest::RESULT_SUCCESS) {
		_set_status(vformat(TTR("Network request failed (result %d)."), p_result));
		return;
	}
	String body = p_body.get_string_from_utf8();
	if (p_code < 200 || p_code >= 300) {
		response_edit->set_text(body);
		_set_status(vformat(TTR("Provider returned HTTP %d."), p_code));
		return;
	}

	JSON json;
	Error parse_error = json.parse(body);
	if (parse_error != OK || !json.get_data().is_dictionary()) {
		response_edit->set_text(body);
		_set_status(TTR("Provider response was not valid JSON."));
		return;
	}
	Dictionary response = json.get_data();
	String provider = String(EditorSettings::get_singleton()->get_setting(SETTING_PROVIDER)).to_lower();

	if (provider == "gemini") {
		Array candidates = response.get("candidates", Array());
		if (candidates.is_empty()) {
			response_edit->set_text(body);
			_set_status(TTR("Provider returned no candidates."));
			return;
		}
		Dictionary candidate = candidates[0];
		Dictionary content = candidate.get("content", Dictionary());
		Array parts = content.get("parts", Array());
		String text;
		for (int i = 0; i < parts.size(); i++) {
			Dictionary part = parts[i];
			if (part.has("text")) {
				text += String(part["text"]);
			}
			if (part.has("functionCall")) {
				Dictionary call = part["functionCall"];
				_show_tool_approval(call.get("name", String()), call.get("args", Dictionary()));
				return;
			}
		}
		response_edit->set_text(text);
	} else {
		Array choices = response.get("choices", Array());
		if (choices.is_empty()) {
			response_edit->set_text(body);
			_set_status(TTR("Provider returned no choices."));
			return;
		}
		Dictionary choice = choices[0];
		Dictionary message = choice.get("message", Dictionary());
		if (message.has("content") && message["content"].get_type() == Variant::STRING) {
			response_edit->set_text(message["content"]);
		}
		Array calls = message.get("tool_calls", Array());
		if (!calls.is_empty()) {
			Dictionary call = calls[0];
			Dictionary function = call.get("function", Dictionary());
			JSON args_json;
			if (args_json.parse(function.get("arguments", "{}")) != OK || !args_json.get_data().is_dictionary()) {
				_set_status(TTR("Tool arguments were invalid JSON."));
				return;
			}
			_show_tool_approval(function.get("name", String()), args_json.get_data());
			return;
		}
	}
	_set_status(TTR("Response received."));
}

void AICoderEditorPlugin::_show_tool_approval(const String &p_name, const Dictionary &p_arguments) {
	pending_tool.clear();
	pending_tool["name"] = p_name;
	pending_tool["arguments"] = p_arguments;
	pending_summary = vformat("%s\n%s", p_name, json_string(p_arguments));
	has_pending_tool = true;
	response_edit->set_text(TTR("Proposed tool call:\n") + pending_summary);
	approve_button->show();
	deny_button->show();
	_set_status(TTR("Review the proposed action. No tool runs without approval."));
}

void AICoderEditorPlugin::_approve_tool() {
	if (!has_pending_tool) {
		return;
	}
	String name = pending_tool["name"];
	Dictionary arguments = pending_tool["arguments"];
	has_pending_tool = false;
	approve_button->hide();
	deny_button->hide();
	_execute_tool(name, arguments);
}

void AICoderEditorPlugin::_deny_tool() {
	has_pending_tool = false;
	pending_tool.clear();
	approve_button->hide();
	deny_button->hide();
	_set_status(TTR("Tool call denied."));
}

String AICoderEditorPlugin::_resolve_project_path(const String &p_path) const {
	String path = p_path.strip_edges();
	if (path.is_empty() || path.begins_with("/") || path.contains(":")) {
		return String();
	}
	if (path.begins_with("res://")) {
		path = path.substr(6);
	}
	path = path.simplify_path();
	if (path == ".." || path.begins_with("../") || path.contains("/../")) {
		return String();
	}
	return "res://" + path;
}

void AICoderEditorPlugin::_execute_tool(const String &p_name, const Dictionary &p_arguments) {
	const String project_path = _resolve_project_path(p_arguments.get("path", String()));
	if (p_name == "read_file") {
		if (project_path.is_empty()) {
			_set_status(TTR("Rejected path outside the project."));
			return;
		}
		Ref<FileAccess> file = FileAccess::open(project_path, FileAccess::READ);
		if (file.is_null()) {
			_set_status(TTR("Could not read the requested project file."));
			return;
		}
		response_edit->set_text(file->get_as_utf8_string());
		_set_status(TTR("File read."));
	} else if (p_name == "list_files") {
		String path = project_path.is_empty() ? "res://" : project_path;
		Ref<DirAccess> dir = DirAccess::open(path);
		if (dir.is_null()) {
			_set_status(TTR("Could not open project directory."));
			return;
		}
		PackedStringArray names;
		dir->list_dir_begin();
		String name = dir->get_next();
		while (!name.is_empty()) {
			if (name != "." && name != "..") {
				names.push_back(name + (dir->current_is_dir() ? "/" : ""));
			}
			name = dir->get_next();
		}
		dir->list_dir_end();
		response_edit->set_text(String("\n").join(names));
		_set_status(TTR("Directory listed."));
	} else if (p_name == "write_file") {
		if (project_path.is_empty()) {
			_set_status(TTR("Rejected path outside the project."));
			return;
		}
		String old_contents;
		bool existed = FileAccess::exists(project_path);
		if (existed) {
			Ref<FileAccess> file = FileAccess::open(project_path, FileAccess::READ);
			if (file.is_null()) {
				_set_status(TTR("Could not snapshot existing file."));
				return;
			}
			old_contents = file->get_as_utf8_string();
		}
		EditorUndoRedoManager *undo_redo = get_undo_redo();
		undo_redo->create_action(TTR("AI Coder: Write File"));
		undo_redo->add_do_method(this, "_write_project_file", project_path, String(p_arguments.get("content", String())));
		if (existed) {
			undo_redo->add_undo_method(this, "_write_project_file", project_path, old_contents);
		} else {
			undo_redo->add_undo_method(this, "_remove_project_file", project_path);
		}
		undo_redo->commit_action();
		if (existed) {
			_set_status(TTR("File updated. Previous contents are in editor undo history."));
		} else {
			_set_status(TTR("File created. Undo removes its contents."));
		}
	} else if (p_name == "get_scene_tree") {
		Node *root = get_editor_interface()->get_edited_scene_root();
		if (root == nullptr) {
			_set_status(TTR("There is no edited scene."));
			return;
		}
		PackedStringArray rows;
		Vector<Node *> stack;
		stack.push_back(root);
		while (!stack.is_empty()) {
			Node *node = stack[stack.size() - 1];
			stack.resize(stack.size() - 1);
			rows.push_back(String("  ").repeat(node->get_path_to(root).get_name_count()) + String(node->get_name()) + " (" + node->get_class() + ")");
			for (int i = node->get_child_count() - 1; i >= 0; i--) {
				stack.push_back(node->get_child(i));
			}
		}
		response_edit->set_text(String("\n").join(rows));
		_set_status(TTR("Scene tree inspected."));
	} else if (p_name == "create_node") {
		Node *root = get_editor_interface()->get_edited_scene_root();
		if (root == nullptr) {
			_set_status(TTR("There is no edited scene."));
			return;
		}
		String parent_path = p_arguments.get("parent_path", String("."));
		Node *parent = parent_path.is_empty() || parent_path == "." ? root : root->get_node_or_null(NodePath(parent_path));
		String type = p_arguments.get("type", String());
		if (parent == nullptr || !ClassDB::is_parent_class(type, "Node")) {
			_set_status(TTR("Invalid scene parent or non-Node class."));
			return;
		}
		Object *instance = ClassDB::instantiate(type);
		Node *node = Object::cast_to<Node>(instance);
		if (node == nullptr) {
			if (instance != nullptr) {
				memdelete(instance);
			}
			_set_status(TTR("Could not instantiate that node type."));
			return;
		}
		node->set_name(String(p_arguments.get("name", String("NewNode"))).validate_node_name());
		EditorUndoRedoManager *undo_redo = get_undo_redo();
		undo_redo->create_action(TTR("AI Coder: Create Scene Node"));
		undo_redo->add_do_method(this, "_add_scene_node", parent, node, root);
		undo_redo->add_undo_method(this, "_remove_scene_node", parent, node);
		undo_redo->add_do_reference(node);
		undo_redo->add_undo_reference(node);
		undo_redo->commit_action();
		_set_status(TTR("Node created and recorded in editor undo history."));
	} else if (p_name == "run_shell") {
		if (!shell_enabled->is_pressed() || !EditorSettings::get_singleton()->get_setting(SETTING_SHELL_ENABLED)) {
			_set_status(TTR("Shell tool is disabled. Enable it in the dock, then request approval again."));
			return;
		}
		String command = p_arguments.get("command", String()).strip_edges();
		if (command.is_empty()) {
			_set_status(TTR("Shell command is empty."));
			return;
		}
		List<String> args;
		args.push_back("-c");
		args.push_back(command);
		String output;
		int exit_code = 0;
		Error err = OS::get_singleton()->execute("sh", args, &output, &exit_code, true);
		response_edit->set_text(output);
		_set_status(err == OK ? vformat(TTR("Approved shell command finished with exit code %d."), exit_code) : vformat(TTR("Shell process failed to start (error %d)."), err));
	} else if (p_name == "run_tests") {
		List<String> args;
		args.push_back("--headless");
		args.push_back("--path");
		args.push_back(ProjectSettings::get_singleton()->get_resource_path());
		args.push_back("--editor");
		args.push_back("--quit");
		String output;
		int exit_code = 0;
		Error err = OS::get_singleton()->execute(OS::get_singleton()->get_executable_path(), args, &output, &exit_code, true);
		response_edit->set_text(output);
		_set_status(err == OK ? vformat(TTR("Headless editor/test startup finished with exit code %d."), exit_code) : vformat(TTR("Test runner failed to start (error %d)."), err));
	} else {
		_set_status(TTR("Unknown tool call."));
	}
}

void AICoderEditorPlugin::_run_test_runner() {
	has_pending_tool = true;
	pending_tool.clear();
	pending_tool["name"] = "run_tests";
	pending_tool["arguments"] = Dictionary();
	pending_summary = TTR("Run the current project in headless editor mode. This may execute project/editor startup code.");
	response_edit->set_text(TTR("Test runner approval required:\n") + pending_summary);
	approve_button->show();
	deny_button->show();
}

void AICoderEditorPlugin::_write_project_file(const String &p_path, const String &p_contents) {
	Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::WRITE);
	if (file.is_valid()) {
		file->store_string(p_contents);
	}
}

void AICoderEditorPlugin::_remove_project_file(const String &p_path) {
	if (FileAccess::exists(p_path)) {
		DirAccess::remove_file_or_error(ProjectSettings::get_singleton()->globalize_path(p_path));
	}
}

void AICoderEditorPlugin::_add_scene_node(Node *p_parent, Node *p_node, Node *p_owner) {
	if (p_parent == nullptr || p_node == nullptr || p_owner == nullptr) {
		return;
	}
	p_parent->add_child(p_node);
	p_node->set_owner(p_owner);
}

void AICoderEditorPlugin::_remove_scene_node(Node *p_parent, Node *p_node) {
	if (p_parent != nullptr && p_node != nullptr && p_node->get_parent() == p_parent) {
		p_parent->remove_child(p_node);
	}
}
