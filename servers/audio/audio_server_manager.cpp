/**************************************************************************/
/*  audio_server_manager.cpp                                              */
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

#include "audio_server_manager.h"

#include "core/config/project_settings.h"
#include "core/object/class_db.h"
#include "servers/audio/audio_server.h"
#include "servers/audio/audio_server_dummy.h"

static AudioServer *audio_server = nullptr;

AudioServerManager *AudioServerManager::singleton = nullptr;
const String AudioServerManager::setting_property_name(PNAME("audio/general/audio_engine"));

void AudioServerManager::initialize_server_manager() {
	ERR_FAIL_COND(singleton != nullptr);
	singleton = memnew(AudioServerManager);
}

void AudioServerManager::finalize_server_manager() {
	ERR_FAIL_NULL(singleton);
	memdelete(singleton);
	singleton = nullptr;
}

void AudioServerManager::initialize_server() {
	ERR_FAIL_COND(audio_server != nullptr);
	ERR_FAIL_NULL(ProjectSettings::get_singleton());

	audio_server = AudioServerManager::get_singleton()->new_server(
			GLOBAL_GET(AudioServerManager::setting_property_name));
	if (!audio_server) {
		// Audio server not found, use the default.
		audio_server = AudioServerManager::get_singleton()->new_default_server();
	}

	// Fall back to dummy if no default server has been registered.
	if (!audio_server) {
		WARN_VERBOSE("Failed to initialize AudioServer. Fall back to dummy server.");
		audio_server = memnew(AudioServerDummy);
	}

	// Should be impossible, but make sure it's not null.
	ERR_FAIL_NULL_MSG(audio_server, "Failed to initialize AudioServer.");
	audio_server->init();
}

void AudioServerManager::finalize_server() {
	ERR_FAIL_NULL(audio_server);
	audio_server->finish();
	memdelete(audio_server);
	audio_server = nullptr;
}

void AudioServerManager::on_servers_changed() {
	String audio_servers_enum_str("DEFAULT");
	for (int i = get_servers_count() - 1; 0 <= i; --i) {
		audio_servers_enum_str += "," + get_server_name(i);
	}
	ProjectSettings::get_singleton()->set_custom_property_info(PropertyInfo(Variant::STRING, setting_property_name, PROPERTY_HINT_ENUM, audio_servers_enum_str));
	ProjectSettings::get_singleton()->set_restart_if_changed(setting_property_name, true);
	ProjectSettings::get_singleton()->set_as_basic(setting_property_name, true);
}

void AudioServerManager::_bind_methods() {
	ClassDB::bind_method(D_METHOD("register_server", "name", "create_callback"), &AudioServerManager::register_server);
	ClassDB::bind_method(D_METHOD("set_default_server", "name", "priority"), &AudioServerManager::set_default_server);
}

AudioServerManager *AudioServerManager::get_singleton() {
	return singleton;
}

void AudioServerManager::register_server(const String &p_name, const Callable &p_create_callback) {
	ERR_FAIL_COND(find_server_id(p_name) != -1);
	audio_servers.push_back(ClassInfo(p_name, p_create_callback));
	on_servers_changed();
}

void AudioServerManager::set_default_server(const String &p_name, int p_priority) {
	const int id = find_server_id(p_name);
	ERR_FAIL_COND(id == -1); // Not found
	if (default_server_priority < p_priority) {
		default_server_id = id;
		default_server_priority = p_priority;
	}
}

int AudioServerManager::find_server_id(const String &p_name) {
	for (int i = audio_servers.size() - 1; 0 <= i; --i) {
		if (p_name == audio_servers[i].name) {
			return i;
		}
	}
	return -1;
}

int AudioServerManager::get_servers_count() {
	return audio_servers.size();
}

String AudioServerManager::get_server_name(int p_id) {
	ERR_FAIL_INDEX_V(p_id, get_servers_count(), "");
	return audio_servers[p_id].name;
}

AudioServer *AudioServerManager::new_default_server() {
	if (default_server_id == -1) {
		return nullptr;
	}
	Variant ret;
	Callable::CallError ce;
	audio_servers[default_server_id].create_callback.callp(nullptr, 0, ret, ce);
	ERR_FAIL_COND_V(ce.error != Callable::CallError::CALL_OK, nullptr);
	return Object::cast_to<AudioServer>(ret.get_validated_object());
}

AudioServer *AudioServerManager::new_server(const String &p_name) {
	int id = find_server_id(p_name);
	if (id == -1) {
		return nullptr;
	} else {
		Variant ret;
		Callable::CallError ce;
		audio_servers[id].create_callback.callp(nullptr, 0, ret, ce);
		ERR_FAIL_COND_V(ce.error != Callable::CallError::CALL_OK, nullptr);
		return Object::cast_to<AudioServer>(ret.get_validated_object());
	}
}

AudioServer *AudioServerManager::create_dummy_server_callback() {
	return memnew(AudioServerDummy);
}
