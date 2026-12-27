/**************************************************************************/
/*  audio_bus_layout.h                                                    */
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

#include "core/io/resource.h"

class AudioEffect;

class AudioBusLayout : public Resource {
	GDCLASS(AudioBusLayout, Resource);

	struct Bus {
		uint64_t uid = 0;
		StringName name;
		bool solo = false;
		bool mute = false;
		bool bypass = false;

		struct Effect {
			Ref<AudioEffect> effect;
			bool enabled = false;
		};

		Vector<Effect> effects;

		float volume_db = 0.0f;
		StringName send;
		uint64_t send_uid = 0;

		Bus() {}
	};

	Vector<Bus> buses;

protected:
	bool _set(const StringName &p_name, const Variant &p_value);
	bool _get(const StringName &p_name, Variant &r_ret) const;
	void _get_property_list(List<PropertyInfo> *p_list) const;

	static void _bind_methods();

public:
	void add_bus(int p_at_pos = -1);
	void remove_bus(int p_bus);
	void move_bus(int p_bus, int p_to_index);
	int get_bus_count() const;
	int get_bus_effect_count(int p_bus) const;

	void set_bus_name(int p_bus, const String &p_name);
	void set_bus_send(int p_bus, const StringName &p_send);
	void set_bus_mute(int p_bus, bool p_mute);
	void set_bus_solo(int p_bus, bool p_solo);
	void set_bus_bypass_effects(int p_bus, bool p_enabled);
	void set_bus_volume_db(int p_bus, float p_volume_db);

	String get_bus_name(int p_bus) const;
	StringName get_bus_send(int p_bus) const;
	bool is_bus_mute(int p_bus) const;
	bool is_bus_solo(int p_bus) const;
	bool is_bus_bypassing_effects(int p_bus) const;
	float get_bus_volume_db(int p_bus) const;

	void set_bus_uid(int p_bus, uint64_t p_uid);
	void set_bus_send_uid(int p_bus, uint64_t p_send_uid);
	uint64_t get_bus_uid(int p_bus) const;
	uint64_t get_bus_send_uid(int p_bus) const;

	void add_bus_effect(int p_bus, const Ref<AudioEffect> &p_effect, int p_at_pos = -1);
	void remove_bus_effect(int p_bus, int p_effect);

	void set_bus_effect_enabled(int p_bus, int p_effect, bool p_enabled);

	Ref<AudioEffect> get_bus_effect(int p_bus, int p_effect);
	bool is_bus_effect_enabled(int p_bus, int p_effect) const;

	void generate_from_server_bus_layout();
	void set_server_bus_layout();

	AudioBusLayout();
};
