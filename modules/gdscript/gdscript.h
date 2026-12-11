/**************************************************************************/
/*  gdscript.h                                                            */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#pragma once

#include "gdscript_function.h"

#include "core/debugger/engine_debugger.h"
#include "core/debugger/script_debugger.h"
#include "core/doc_data.h"
#include "core/object/script_language.h"
#include "core/templates/local_vector.h"

class GDScriptNativeClass : public RefCounted {
	GDCLASS(GDScriptNativeClass, RefCounted);

	StringName name;

protected:
	bool _get(const StringName &p_name, Variant &r_ret) const;
	static void _bind_methods();

public:
	_FORCE_INLINE_ const StringName &get_name() const { return name; }
	Variant _new();
	Object *instantiate();
	virtual Variant callp(const StringName &p_method, const Variant **p_args, int p_argcount, Callable::CallError &r_error) override;
	GDScriptNativeClass(const StringName &p_name);
};

class GDScript : public Script {
	GDCLASS(GDScript, Script);
	bool tool = false;
	bool valid = false;
	bool reloading = false;
	bool _is_abstract = false;

	struct MemberInfo {
		int index = 0;
		StringName setter;
		StringName getter;
		GDScriptDataType data_type;
		PropertyInfo property_info;
	};

	friend class GDScriptInstance;
	friend class GDScriptFunction;
	friend class GDScriptAnalyzer;
	friend class GDScriptCompiler;
	friend class GDScriptDocGen;
	friend class GDScriptLambdaCallable;
	friend class GDScriptLambdaSelfCallable;
	friend class GDScriptLanguage;
	friend struct GDScriptUtilityFunctionsDefinitions;

	Ref<GDScriptNativeClass> native;
	Ref<GDScript> base;
	GDScript *_owner = nullptr; //for subclasses

	// Members are just indices to the instantiated script.
	HashMap<StringName, MemberInfo> member_indices; // Includes member info of all base GDScript classes.
	HashSet<StringName> members; // Only members of the current class.
#ifdef DEBUG_ENABLED
	HashMap<StringName, MemberInfo> old_member_indices; // Used for hot reloading. Empty while not compiling.
#endif // DEBUG_ENABLED

	// Only static variables of the current class.
	HashMap<StringName, MemberInfo> static_variables_indices;
	Vector<Variant> static_variables; // Static variable values.

	HashMap<StringName, Variant> constants;
	HashMap<StringName, GDScriptFunction *> member_functions;
	HashMap<StringName, Ref<GDScript>> subclasses;
	HashMap<StringName, MethodInfo> _signals;
	Dictionary rpc_config;

public:
	struct LambdaInfo {
		int capture_count;
		bool use_self;
	};

private:
	HashMap<GDScriptFunction *, LambdaInfo> lambda_info;

public:
	class UpdatableFuncPtr {
		friend class GDScript;

		GDScriptFunction *ptr = nullptr;
		GDScript *script = nullptr;
		List<UpdatableFuncPtr *>::Element *list_element = nullptr;

	public:
		GDScriptFunction *operator->() const { return ptr; }
		operator GDScriptFunction *() const { return ptr; }

		UpdatableFuncPtr(GDScriptFunction *p_function);
		~UpdatableFuncPtr();
	};

private:
	// List is used here because a ptr to elements are stored, so the memory locations need to be stable
	List<UpdatableFuncPtr *> func_ptrs_to_update;
	Mutex func_ptrs_to_update_mutex;

	void _recurse_replace_function_ptrs(const HashMap<GDScriptFunction *, GDScriptFunction *> &p_replacements) const;

#ifdef TOOLS_ENABLED
	// For static data storage during hot-reloading.
	HashMap<StringName, MemberInfo> old_static_variables_indices;
	Vector<Variant> old_static_variables;
	void _save_old_static_data();
	void _restore_old_static_data();

	HashMap<StringName, int> member_lines;
	HashMap<StringName, Variant> member_default_values;
	List<PropertyInfo> members_cache;
	HashMap<StringName, Variant> member_default_values_cache;
	Ref<GDScript> base_cache;
	HashSet<ObjectID> inheriters_cache;
	bool source_changed_cache = false;
	bool placeholder_fallback_enabled = false;
	void _update_exports_values(HashMap<StringName, Variant> &values, List<PropertyInfo> &propnames);

	StringName doc_class_name;
	DocData::ClassDoc doc;
	Vector<DocData::ClassDoc> docs;
	void _add_doc(const DocData::ClassDoc &p_doc);
	void _clear_doc();
#endif

	GDScriptFunction *initializer = nullptr; // Direct pointer to `new()`/`_init()` member function, faster to locate.

	GDScriptFunction *implicit_initializer = nullptr; // `@implicit_new()` special function.
	GDScriptFunction *implicit_ready = nullptr; // `@implicit_ready()` special function.
	GDScriptFunction *static_initializer = nullptr; // `@static_initializer()` special function.

	Error _static_init();
	void _static_default_init(); // Initialize static variables with default values based on their types.

	SelfList<GDScriptInstance>::List instances;
	bool destructing = false;
	bool clearing = false;
	//exported members
	String source;
	Vector<uint8_t> binary_tokens;
	String path;
	bool path_valid = false; // False if using default path.
	StringName local_name; // Inner class identifier or `class_name`.
	StringName global_name; // `class_name`.
	String fully_qualified_name;
	String simplified_icon_path;
	SelfList<GDScript> script_list;

	SelfList<GDScriptFunctionState>::List pending_func_states;

	GDScriptFunction *_super_constructor(GDScript *p_script);
	void _super_implicit_constructor(GDScript *p_script, GDScriptInstance *p_instance, Callable::CallError &r_error);
	GDScriptInstance *_create_instance(const Variant **p_args, int p_argcount, Object *p_owner, Callable::CallError &r_error);

	String _get_debug_path() const;

#ifdef TOOLS_ENABLED
	HashSet<PlaceHolderScriptInstance *> placeholders;
	//void _update_placeholder(PlaceHolderScriptInstance *p_placeholder);
	virtual void _placeholder_erased(PlaceHolderScriptInstance *p_placeholder) override;
	void _update_exports_down(bool p_base_exports_changed);
#endif

#ifdef DEBUG_ENABLED
	HashMap<ObjectID, List<Pair<StringName, Variant>>> pending_reload_state;
#endif

	bool _update_exports(bool *r_err = nullptr, bool p_recursive_call = false, PlaceHolderScriptInstance *p_instance_to_update = nullptr, bool p_base_exports_changed = false);

	void _save_orphaned_subclasses();

	void _get_script_property_list(List<PropertyInfo> *r_list, bool p_include_base) const;
	void _get_script_method_list(List<MethodInfo> *r_list, bool p_include_base) const;
	void _get_script_signal_list(List<MethodInfo> *r_list, bool p_include_base) const;

protected:
	bool _get(const StringName &p_name, Variant &r_ret) const;
	bool _set(const StringName &p_name, const Variant &p_value);
	void _get_property_list(List<PropertyInfo> *p_properties) const;

	Variant callp(const StringName &p_method, const Variant **p_args, int p_argcount, Callable::CallError &r_error) override;

	static void _bind_methods();

public:
#ifdef DEBUG_ENABLED
	static String debug_get_script_name(const Ref<Script> &p_script);
#endif

	static String canonicalize_path(const String &p_path);
	_FORCE_INLINE_ static bool is_canonically_equal_paths(const String &p_path_a, const String &p_path_b) {
		return canonicalize_path(p_path_a) == canonicalize_path(p_path_b);
	}

	_FORCE_INLINE_ StringName get_local_name() const { return local_name; }

	void clear();

	// Cancels all functions of the script that are are waiting to be resumed after using await.
	void cancel_pending_functions(bool warn);

	virtual bool is_script_valid() const override { return valid; }

	bool inherits_script(const Ref<Script> &p_script) const override;

	GDScript *find_class(const String &p_qualified_name);
	bool has_class(const GDScript *p_script);
	GDScript *get_root_script();
	bool is_root_script() const { return _owner == nullptr; }
	String get_fully_qualified_name() const { return fully_qualified_name; }
	const HashMap<StringName, Ref<GDScript>> &get_subclasses() const { return subclasses; }
	const HashMap<StringName, Variant> &get_constants() const { return constants; }
	const HashSet<StringName> &get_members() const { return members; }
	const GDScriptDataType &get_member_type(const StringName &p_member) const {
		CRASH_COND(!member_indices.has(p_member));
		return member_indices[p_member].data_type;
	}

	_FORCE_INLINE_ const HashMap<StringName, GDScriptFunction *> &get_member_functions() const { return member_functions; }
	_FORCE_INLINE_ const HashMap<GDScriptFunction *, LambdaInfo> &get_lambda_info() const { return lambda_info; }

	_FORCE_INLINE_ const GDScriptFunction *get_implicit_initializer() const { return implicit_initializer; }
	_FORCE_INLINE_ const GDScriptFunction *get_implicit_ready() const { return implicit_ready; }
	_FORCE_INLINE_ const GDScriptFunction *get_static_initializer() const { return static_initializer; }

	virtual bool has_script_signal(const StringName &p_signal) const override;
	virtual void get_script_signal_list(List<MethodInfo> *r_signals) const override;

	bool is_tool() const override { return tool; }
	bool is_abstract() const override { return _is_abstract; }
	Ref<GDScript> get_base() const;

	const HashMap<StringName, MemberInfo> &debug_get_member_indices() const { return member_indices; }
	const HashMap<StringName, GDScriptFunction *> &debug_get_member_functions() const; //this is debug only
	StringName debug_get_member_by_index(int p_idx) const;
	StringName debug_get_static_var_by_index(int p_idx) const;

	Variant _new(const Variant **p_args, int p_argcount, Callable::CallError &r_error);
	virtual bool can_instantiate() const override;

	virtual Ref<Script> get_base_script() const override;
	virtual StringName get_global_name() const override;

	virtual StringName get_instance_base_type() const override; // this may not work in all scripts, will return empty if so
	virtual ScriptInstance *instance_create(Object *p_this) override;
	virtual PlaceHolderScriptInstance *placeholder_instance_create(Object *p_this) override;

	virtual bool has_source_code() const override;
	virtual String get_source_code() const override;
	virtual void set_source_code(const String &p_code) override;
	virtual void update_exports() override;

#ifdef TOOLS_ENABLED
	virtual StringName get_doc_class_name() const override { return doc_class_name; }
	virtual Vector<DocData::ClassDoc> get_documentation() const override { return docs; }
	virtual String get_class_icon_path() const override;
#endif // TOOLS_ENABLED

	virtual Error reload(bool p_keep_state = false) override;

	virtual void set_path_cache(const String &p_path) override;
	virtual void set_path(const String &p_path, bool p_take_over = false) override;
	String get_script_path() const;
	Error load_source_code(const String &p_path);

	void set_binary_tokens_source(const Vector<uint8_t> &p_binary_tokens);
	const Vector<uint8_t> &get_binary_tokens_source() const;
	Vector<uint8_t> get_as_binary_tokens() const;

	bool get_property_default_value(const StringName &p_property, Variant &r_value) const override;

	virtual void get_script_method_list(List<MethodInfo> *p_list) const override;
	virtual bool has_method(const StringName &p_method) const override;
	virtual bool has_static_method(const StringName &p_method) const override;

	virtual int get_script_method_argument_count(const StringName &p_method, bool *r_is_valid = nullptr) const override;

	virtual MethodInfo get_method_info(const StringName &p_method) const override;

	virtual void get_script_property_list(List<PropertyInfo> *p_list) const override;

	virtual ScriptLanguage *get_language() const override;

	virtual int get_member_line(const StringName &p_member) const override {
#ifdef TOOLS_ENABLED
		if (member_lines.has(p_member)) {
			return member_lines[p_member];
		}
#endif
		return -1;
	}

	virtual void get_constants(HashMap<StringName, Variant> *r_constants) override;
	virtual void get_members(HashSet<StringName> *r_members) override;

	virtual const Variant get_rpc_config() const override;

#ifdef TOOLS_ENABLED
	virtual bool is_placeholder_fallback_enabled() const override { return placeholder_fallback_enabled; }
#endif

	GDScript();
	~GDScript();
};

class GDScriptInstance : public ScriptInstance {
	friend class GDScript;
	friend class GDScriptFunction;
	friend class GDScriptLambdaCallable;
	friend class GDScriptLambdaSelfCallable;
	friend class GDScriptCompiler;
	friend class GDScriptCache;
	friend struct GDScriptUtilityFunctionsDefinitions;

public:
	ObjectID owner_id;

private:
	Object *owner = nullptr;
	Ref<GDScript> script;
	TightLocalVector<Variant> members;

	SelfList<GDScriptFunctionState>::List pending_func_states;

	// Replacing `SelfList` with a better implementation could save 16bytes from the self and list pointer.
	SelfList<GDScriptInstance> script_instance_list; // Linked list of instances with the same script.

	void _call_implicit_ready_recursively(GDScript *p_script);

public:
	virtual Object *get_owner() override { return owner; }

	virtual bool set(const StringName &p_name, const Variant &p_value) override;
	virtual bool get(const StringName &p_name, Variant &r_ret) const override;
	virtual void get_property_list(List<PropertyInfo> *r_properties) const override;
	virtual Variant::Type get_property_type(const StringName &p_name, bool *r_is_valid = nullptr) const override;
	virtual void validate_property(PropertyInfo &p_property) const override;

	virtual bool property_can_revert(const StringName &p_name) const override;
	virtual bool property_get_revert(const StringName &p_name, Variant &r_ret) const override;

	virtual void get_method_list(List<MethodInfo> *r_list) const override;
	virtual bool has_method(const StringName &p_method) const override;

	virtual int get_method_argument_count(const StringName &p_method, bool *r_is_valid = nullptr) const override;

	virtual Variant callp(const StringName &p_method, const Variant **p_args, int p_argcount, Callable::CallError &r_error) override;

	Variant debug_get_member_by_index(int p_idx) const { return members[p_idx]; }

	virtual void notification(int p_notification, bool p_reversed = false) override;
	virtual String to_string(bool *r_valid) override;

	virtual Script *get_script() const override;

	virtual ScriptLanguage *get_language() override;

	void reload_members();

	virtual const Variant get_rpc_config() const override;

	GDScriptInstance() :
			script_instance_list(this) {}
	~GDScriptInstance();
};

class GDScriptLanguage : public ScriptLanguage {
	friend class GDScriptFunctionState;

	static GDScriptLanguage *singleton;

	bool finishing = false;

	Variant *_global_array = nullptr;
	Vector<Variant> global_array;
	HashMap<StringName, int> globals;
	HashMap<StringName, Variant> named_globals;
	Vector<int> global_array_empty_indexes;

	struct CallLevel {
		Variant *stack = nullptr;
		GDScriptFunction *function = nullptr;
		GDScriptInstance *instance = nullptr;
		int *ip = nullptr;
		int *line = nullptr;
		GDScriptFunctionState *fiber = nullptr;
		CallLevel *prev = nullptr; // Reverse linked list (stack).
	};

	static thread_local int _debug_parse_err_line;
	static thread_local String _debug_parse_err_file;
	static thread_local String _debug_error;

	static thread_local CallLevel *_call_stack;
	static thread_local uint32_t _call_stack_size;
	uint32_t _debug_max_call_stack = 0;

	bool track_call_stack = false;
	bool track_locals = false;

	static CallLevel *_get_stack_level(uint32_t p_level);

	void _add_global(const StringName &p_name, const Variant &p_value);
	void _remove_global(const StringName &p_name);

	String _get_global_class_name(const String &p_path, String *r_base_type, String *r_icon_path, bool *r_is_abstract, bool *r_is_tool, LocalVector<String> &r_visited) const;

	friend class GDScriptInstance;

	Mutex mutex;

	friend class GDScript;

	/**
	 * Linked list of all GDScripts.
	 * When clearing a script GDScript gives up ownership of that script to whoever is holding the reference alive, thus cleared scripts do not appear in this list.
	 */
	SelfList<GDScript>::List script_list;
	friend class GDScriptFunction;

	SelfList<GDScriptFunction>::List function_list;
#ifdef DEBUG_ENABLED
	bool profiling;
	bool profile_native_calls;
	uint64_t script_frame_time;
	void _prepare_script_for_reload(const Ref<GDScript> &p_script, HashMap<ObjectID, List<Pair<StringName, Variant>>> &p_map);
#endif

	HashMap<String, ObjectID> orphan_subclasses;

#ifdef TOOLS_ENABLED
	void _extension_loaded(const Ref<GDExtension> &p_extension);
	void _extension_unloading(const Ref<GDExtension> &p_extension);
#endif

public:
	bool debug_break(const String &p_error, bool p_allow_continue = true);
	bool debug_break_parse(const String &p_file, int p_line, const String &p_error);

	_FORCE_INLINE_ LocalVector<GDScriptFunctionState::FiberCallLevel> make_fiber_stack(CallLevel *p_level) {
		CallLevel *fiber_entry = p_level;
		uint32_t current_stack_count = 0;
		while (fiber_entry && fiber_entry->fiber == nullptr) {
			fiber_entry = fiber_entry->prev;
			current_stack_count += 1;
		}

		if (current_stack_count <= 1) {
			return LocalVector<GDScriptFunctionState::FiberCallLevel>();
		}

		const uint32_t previous_stack_size = fiber_entry == nullptr ? 0 : fiber_entry->fiber->fiber_call_stack.size();

		LocalVector<GDScriptFunctionState::FiberCallLevel> res;
		res.reserve(previous_stack_size + current_stack_count - 1);

		CallLevel *level = p_level->prev;
		for (uint32_t i = 1; i < current_stack_count; i++) {
			GDScriptFunctionState::FiberCallLevel l;
			l.instance = level->instance->owner_id;
			l.line = *level->line;
			l.name = level->function->get_name();
			l.source = level->function->get_source();
			res.push_back(l);

			level = level->prev;
		}

		for (uint32_t i = 0; i < previous_stack_size; i++) {
			res.push_back(fiber_entry->fiber->fiber_call_stack[i]);
		}

		return res;
	}

	_FORCE_INLINE_ void enter_function(CallLevel *call_level, GDScriptInstance *p_instance, GDScriptFunction *p_function, Variant *p_stack, int *p_ip, int *p_line, GDScriptFunctionState *p_state) {
		if (!track_call_stack) {
			return;
		}

#ifdef DEBUG_ENABLED
		ScriptDebugger *script_debugger = EngineDebugger::get_script_debugger();
		if (script_debugger != nullptr && script_debugger->get_lines_left() > 0 && script_debugger->get_depth() >= 0) {
			script_debugger->set_depth(script_debugger->get_depth() + 1);
		}
#endif

		if (unlikely(_call_stack_size >= _debug_max_call_stack)) {
			_debug_error = vformat("Stack overflow (stack size: %s). Check for infinite recursion in your script.", _debug_max_call_stack);

#ifdef DEBUG_ENABLED
			if (script_debugger != nullptr) {
				script_debugger->debug(this);
			}
#endif

			return;
		}

		call_level->prev = _call_stack;

#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
		GODOT_GCC_WARNING_PUSH_AND_IGNORE("-Wdangling-pointer") // The VM code ensures call_level is not freed while it is in use, so this warning is a false positive for GCC 12+.
#endif

		_call_stack = call_level;

#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
		GODOT_GCC_WARNING_POP
#endif

		call_level->stack = p_stack;
		call_level->instance = p_instance;
		call_level->function = p_function;
		call_level->ip = p_ip;
		call_level->line = p_line;
		call_level->fiber = p_state;
		_call_stack_size++;
	}

	_FORCE_INLINE_ void exit_function() {
		if (!track_call_stack) {
			return;
		}

#ifdef DEBUG_ENABLED
		ScriptDebugger *script_debugger = EngineDebugger::get_script_debugger();
		if (script_debugger && script_debugger->get_lines_left() > 0 && script_debugger->get_depth() >= 0) {
			script_debugger->set_depth(script_debugger->get_depth() - 1);
		}
#endif

		if (unlikely(_call_stack_size == 0)) {
#ifdef DEBUG_ENABLED
			if (script_debugger) {
				_debug_error = "Stack Underflow (Engine Bug)";
				script_debugger->debug(this);
			} else {
				ERR_PRINT("Stack underflow! (Engine Bug)");
			}
#else // !DEBUG_ENABLED
			ERR_PRINT("Stack underflow! (Engine Bug)");
#endif
			return;
		}

		_call_stack_size--;
		_call_stack = _call_stack->prev;
	}

	virtual Vector<StackLevel> debug_get_current_stack_info() override {
		LocalVector<GDScriptFunctionState::FiberCallLevel> fiber_stack = make_fiber_stack(_call_stack);
		Vector<StackLevel> csi;
		csi.reserve(fiber_stack.size());
		for (auto level : fiber_stack) {
			StackLevel info;
			info.file = level.source;
			info.func = level.name;
			info.line = level.line;

			csi.push_back(info);
		}
		return csi;

		/*Vector<StackInfo> csi;
		csi.resize(_call_stack_size);
		CallLevel *cl = _call_stack;
		uint32_t idx = 0;
		while (cl) {
			csi.write[idx].line = *cl->line;
			if (cl->function) {
				csi.write[idx].func = cl->function->get_name();
				csi.write[idx].file = cl->function->get_script()->get_script_path();
			}
			idx++;
			cl = cl->prev;
		}
		return csi;*/
	}

	struct {
		StringName _init;
		StringName _static_init;
		StringName _notification;
		StringName _set;
		StringName _get;
		StringName _get_property_list;
		StringName _validate_property;
		StringName _property_can_revert;
		StringName _property_get_revert;
		StringName _script_source;

	} strings;

	_FORCE_INLINE_ bool should_track_call_stack() const { return track_call_stack; }
	_FORCE_INLINE_ bool should_track_locals() const { return track_locals; }
	_FORCE_INLINE_ int get_global_array_size() const { return global_array.size(); }
	_FORCE_INLINE_ Variant *get_global_array() { return _global_array; }
	_FORCE_INLINE_ const HashMap<StringName, int> &get_global_map() const { return globals; }
	_FORCE_INLINE_ const HashMap<StringName, Variant> &get_named_globals_map() const { return named_globals; }
	// These two functions should be used when behavior needs to be consistent between in-editor and running the scene
	bool has_any_global_constant(const StringName &p_name) { return named_globals.has(p_name) || globals.has(p_name); }
	Variant get_any_global_constant(const StringName &p_name);

	_FORCE_INLINE_ static GDScriptLanguage *get_singleton() { return singleton; }

	virtual String get_name() const override;

	/* LANGUAGE FUNCTIONS */
	virtual void init() override;
	virtual String get_type() const override;
	virtual String get_extension() const override;
	virtual void finish() override;

	/* EDITOR FUNCTIONS */
#ifdef TOOLS_ENABLED
	virtual EditorLanguage *get_editor_language() override;
#endif // TOOLS_ENABLED

	virtual Vector<String> get_reserved_words() const override;
	virtual bool is_control_flow_keyword(const String &p_keywords) const override;
	virtual Vector<String> get_comment_delimiters() const override;
	virtual Vector<String> get_doc_comment_delimiters() const override;
	virtual Vector<String> get_string_delimiters() const override;
	virtual bool is_using_templates() override;
	virtual Ref<Script> make_template(const String &p_template, const String &p_class_name, const String &p_base_class_name) const override;
	virtual Vector<ScriptTemplate> get_built_in_templates(const StringName &p_object) override;
	virtual bool supports_builtin_mode() const override;
	virtual bool supports_documentation() const override;
	virtual bool can_inherit_from_file() const override { return true; }
	virtual String make_function(const String &p_class, const String &p_name, const PackedStringArray &p_args) const override;
	virtual void add_global_constant(const StringName &p_variable, const Variant &p_value) override;
	virtual void add_named_global_constant(const StringName &p_name, const Variant &p_value) override;
	virtual void remove_named_global_constant(const StringName &p_name) override;

	/* DEBUGGER FUNCTIONS */

	virtual String debug_get_error() const override;
	virtual StackCounts debug_get_stack_level_count() const override;
	virtual StackLevel debug_get_dispatch_level(int p_level) const override;
	virtual StackLevel debug_get_fiber_level(int p_level) const override;

	//virtual int debug_get_stack_level_line(int p_level) const override;
	//virtual String debug_get_stack_level_function(int p_level) const override;
	//virtual String debug_get_stack_level_source(int p_level) const override;
	virtual void debug_get_stack_level_locals(int p_level, List<String> *r_locals, List<Variant> *r_values, int p_max_subitems = -1, int p_max_depth = -1) override;
	virtual void debug_get_stack_level_members(int p_level, List<String> *r_members, List<Variant> *r_values, int p_max_subitems = -1, int p_max_depth = -1) override;
	virtual ScriptInstance *debug_get_stack_level_instance(int p_level) override;
	virtual void debug_get_globals(List<String> *r_globals, List<Variant> *r_values, int p_max_subitems = -1, int p_max_depth = -1) override;
	virtual String debug_parse_stack_level_expression(int p_level, const String &p_expression, int p_max_subitems = -1, int p_max_depth = -1) override;

	virtual void reload_all_scripts() override;
	virtual void reload_scripts(const Array &p_scripts) override;
	virtual void reload_tool_script(const Ref<Script> &p_script) override;

	virtual void frame() override;

	virtual void get_public_functions(List<MethodInfo> *r_functions) const override;
	virtual void get_public_constants(List<Pair<String, Variant>> *r_constants) const override;
	virtual void get_public_annotations(List<MethodInfo> *r_annotations) const override;

	virtual void profiling_start() override;
	virtual void profiling_stop() override;
	virtual void profiling_set_save_native_calls(bool p_enable) override;
	void profiling_collate_native_call_data(bool p_accumulated);

	virtual int profiling_get_accumulated_data(ProfilingInfo *r_info_arr, int p_info_max) override;
	virtual int profiling_get_frame_data(ProfilingInfo *r_info_arr, int p_info_max) override;

	/* GLOBAL CLASSES */

	virtual bool handles_global_class_type(const String &p_type) const override;
	virtual String get_global_class_name(const String &p_path, String *r_base_type = nullptr, String *r_icon_path = nullptr, bool *r_is_abstract = nullptr, bool *r_is_tool = nullptr) const override;

	void add_orphan_subclass(const String &p_qualified_name, const ObjectID &p_subclass);
	Ref<GDScript> get_orphan_subclass(const String &p_qualified_name);

	GDScriptLanguage();
	~GDScriptLanguage();
};
