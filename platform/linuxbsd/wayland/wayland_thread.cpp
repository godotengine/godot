/**************************************************************************/
/*  wayland_thread.cpp                                                    */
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

#include "wayland_thread.h"

#ifdef WAYLAND_ENABLED

#include "core/config/engine.h"
#include "core/io/image.h"
#include "core/math/geometry_2d.h"
#include "core/os/os.h"

#ifdef __FreeBSD__
#include <dev/evdev/input-event-codes.h>
#else
// Assume Linux.
#include <linux/input-event-codes.h>
#endif

// For the actual polling thread.
#include <poll.h>

// For shared memory buffer creation.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

// For clipboard data transfers.
#include <csignal>

// Fix the wl_array_for_each macro to work with C++. This is based on the
// original from `wayland-util.h` in the Wayland client library.
#undef wl_array_for_each
#define wl_array_for_each(pos, array) \
	for (pos = (decltype(pos))(array)->data; (const char *)pos < ((const char *)(array)->data + (array)->size); (pos)++)

#define WAYLAND_THREAD_DEBUG_LOGS_ENABLED
#ifdef WAYLAND_THREAD_DEBUG_LOGS_ENABLED
#define DEBUG_LOG_WAYLAND_THREAD(...) print_verbose(__VA_ARGS__)
#else
#define DEBUG_LOG_WAYLAND_THREAD(...)
#endif

// Since we're never going to use this interface directly, it's not worth
// generating the whole deal.
#define FIFO_INTERFACE_NAME "wp_fifo_manager_v1"

// Read the content pointed by fd into a Vector<uint8_t>.
Vector<uint8_t> WaylandThread::_read_fd(int fd) {
	// This is pretty much an arbitrary size.
	uint32_t chunk_size = 2048;

	LocalVector<uint8_t> data;
	data.resize(chunk_size);

	uint32_t bytes_read = 0;

	while (true) {
		ssize_t last_bytes_read = read(fd, data.ptr() + bytes_read, chunk_size);
		if (last_bytes_read < 0) {
			ERR_PRINT(vformat("Read error %d.", errno));

			data.clear();
			break;
		}

		if (last_bytes_read == 0) {
			// We're done, we've reached the EOF.
			DEBUG_LOG_WAYLAND_THREAD(vformat("Done reading %d bytes.", bytes_read));

			close(fd);

			data.resize(bytes_read);
			break;
		}

		DEBUG_LOG_WAYLAND_THREAD(vformat("Read chunk of %d bytes.", last_bytes_read));

		bytes_read += last_bytes_read;

		// Increase the buffer size by one chunk in preparation of the next read.
		data.resize(bytes_read + chunk_size);
	}

	return Vector<uint8_t>(data);
}

// Based on the wayland book's shared memory boilerplate (PD/CC0).
// See: https://wayland-book.com/surfaces/shared-memory.html
int WaylandThread::_allocate_shm_file(size_t size) {
	int retries = 100;

	do {
		// Generate a random name.
		char name[] = "/wl_shm-godot-XXXXXX";
		for (long unsigned int i = sizeof(name) - 7; i < sizeof(name) - 1; i++) {
			name[i] = Math::random('A', 'Z');
		}

		// Try to open a shared memory object with that name.
		int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
		if (fd >= 0) {
			// Success, unlink its name as we just need the file descriptor.
			shm_unlink(name);

			// Resize the file to the requested length.
			int ret;
			do {
				ret = ftruncate(fd, size);
			} while (ret < 0 && errno == EINTR);

			if (ret < 0) {
				close(fd);
				return -1;
			}

			return fd;
		}

		retries--;
	} while (retries > 0 && errno == EEXIST);

	return -1;
}

// Return the content of a wl_data_offer.
Vector<uint8_t> WaylandThread::_wl_data_offer_read(struct wl_display *p_display, const char *p_mime, struct wl_data_offer *p_offer) {
	if (!p_offer) {
		return Vector<uint8_t>();
	}

	int fds[2];
	if (pipe(fds) == 0) {
		wl_data_offer_receive(p_offer, p_mime, fds[1]);

		// Let the compositor know about the pipe.
		// NOTE: It's important to just flush and not roundtrip here as we would risk
		// running some cleanup event, like for example `wl_data_device::leave`. We're
		// going to wait for the message anyways as the read will probably block if
		// the compositor doesn't read from the other end of the pipe.
		wl_display_flush(p_display);

		// Close the write end of the pipe, which we don't need and would otherwise
		// just stall our next `read`s.
		close(fds[1]);

		return _read_fd(fds[0]);
	}

	return Vector<uint8_t>();
}

// Read the content of a wp_primary_selection_offer.
Vector<uint8_t> WaylandThread::_wp_primary_selection_offer_read(struct wl_display *p_display, const char *p_mime, struct zwp_primary_selection_offer_v1 *p_offer) {
	if (!p_offer) {
		return Vector<uint8_t>();
	}

	int fds[2];
	if (pipe(fds) == 0) {
		zwp_primary_selection_offer_v1_receive(p_offer, p_mime, fds[1]);

		// NOTE: It's important to just flush and not roundtrip here as we would risk
		// running some cleanup event, like for example `wl_data_device::leave`. We're
		// going to wait for the message anyways as the read will probably block if
		// the compositor doesn't read from the other end of the pipe.
		wl_display_flush(p_display);

		// Close the write end of the pipe, which we don't need and would otherwise
		// just stall our next `read`s.
		close(fds[1]);

		return _read_fd(fds[0]);
	}

	return Vector<uint8_t>();
}

void WaylandThread::_wl_display_check_error(struct wl_display *wl_display) {
	int werror = wl_display_get_error(wl_display);
	if (werror) {
		if (werror == EPROTO) {
			struct wl_interface *wl_interface = nullptr;
			uint32_t id = 0;

			int error_code = wl_display_get_protocol_error(wl_display, (const struct wl_interface **)&wl_interface, &id);
			CRASH_NOW_MSG(vformat("Wayland protocol error %d on interface %s@%d.", error_code, wl_interface ? wl_interface->name : "unknown", id));
		} else {
			CRASH_NOW_MSG(vformat("Wayland client error code %d.", werror));
		}
	}
}

Ref<InputEventKey> WaylandThread::_seat_state_get_key_event(SeatState *p_ss, xkb_keycode_t p_keycode, bool p_pressed) {
	Ref<InputEventKey> event;

	ERR_FAIL_NULL_V(p_ss, event);

	Key shifted_key = KeyMappingXKB::get_keycode(xkb_state_key_get_one_sym(p_ss->xkb_state, p_keycode));

	Key plain_key = Key::NONE;
	// NOTE: xkbcommon's API really encourages to apply the modifier state but we
	// only want a "plain" symbol so that we can convert it into a godot keycode.
	const xkb_keysym_t *syms = nullptr;
	int num_sys = xkb_keymap_key_get_syms_by_level(p_ss->xkb_keymap, p_keycode, p_ss->current_layout_index, 0, &syms);
	if (num_sys > 0 && syms) {
		plain_key = KeyMappingXKB::get_keycode(syms[0]);
	}

	Key physical_keycode = KeyMappingXKB::get_scancode(p_keycode);
	KeyLocation key_location = KeyMappingXKB::get_location(p_keycode);
	uint32_t unicode = xkb_state_key_get_utf32(p_ss->xkb_state, p_keycode);

	Key keycode = Key::NONE;

	if ((shifted_key & Key::SPECIAL) != Key::NONE || (plain_key & Key::SPECIAL) != Key::NONE) {
		keycode = shifted_key;
	}

	if (keycode == Key::NONE) {
		keycode = plain_key;
	}

	if (keycode == Key::NONE) {
		keycode = physical_keycode;
	}

	if (keycode >= Key::A + 32 && keycode <= Key::Z + 32) {
		keycode -= 'a' - 'A';
	}

	if (physical_keycode == Key::NONE && keycode == Key::NONE && unicode == 0) {
		return event;
	}

	event.instantiate();

	event->set_window_id(p_ss->focused_id);

	// Set all pressed modifiers.
	event->set_shift_pressed(p_ss->shift_pressed);
	event->set_ctrl_pressed(p_ss->ctrl_pressed);
	event->set_alt_pressed(p_ss->alt_pressed);
	event->set_meta_pressed(p_ss->meta_pressed);

	event->set_pressed(p_pressed);
	event->set_keycode(keycode);
	event->set_physical_keycode(physical_keycode);
	event->set_location(key_location);

	if (unicode != 0) {
		event->set_key_label(fix_key_label(unicode, keycode));
	} else {
		event->set_key_label(keycode);
	}

	if (p_pressed) {
		event->set_unicode(fix_unicode(unicode));
	}

	// Taken from DisplayServerX11.
	if (event->get_keycode() == Key::BACKTAB) {
		// Make it consistent across platforms.
		event->set_keycode(Key::TAB);
		event->set_physical_keycode(Key::TAB);
		event->set_shift_pressed(true);
	}

	return event;
}

// NOTE: Due to the nature of the way keys are encoded, there's an ambiguity
// regarding "special" keys. In other words: there's no reliable way of
// switching between a special key and a character key if not marking a
// different Godot keycode, even if we're actually using the same XKB raw
// keycode. This means that, during this switch, the old key will get "stuck",
// as it will never receive a release event. This method returns the necessary
// event to fix this if needed.
Ref<InputEventKey> WaylandThread::_seat_state_get_unstuck_key_event(SeatState *p_ss, xkb_keycode_t p_keycode, bool p_pressed, Key p_key) {
	Ref<InputEventKey> event;

	if (p_pressed) {
		Key *old_key = p_ss->pressed_keycodes.getptr(p_keycode);
		if (old_key != nullptr && *old_key != p_key) {
			print_verbose(vformat("%s and %s have same keycode. Generating release event for %s", keycode_get_string(*old_key), keycode_get_string(p_key), keycode_get_string(*old_key)));
			event = _seat_state_get_key_event(p_ss, p_keycode, false);
			if (event.is_valid()) {
				event->set_keycode(*old_key);
			}
		}
		p_ss->pressed_keycodes[p_keycode] = p_key;
	} else {
		p_ss->pressed_keycodes.erase(p_keycode);
	}

	return event;
}

void WaylandThread::_seat_state_handle_xkb_keycode(SeatState *p_ss, xkb_keycode_t p_xkb_keycode, bool p_pressed, bool p_echo) {
	ERR_FAIL_NULL(p_ss);

	WaylandThread *wayland_thread = p_ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	Key last_key = Key::NONE;
	xkb_compose_status compose_status = XKB_COMPOSE_NOTHING;
	if (p_ss->xkb_compose_state) {
		compose_status = xkb_compose_state_get_status(p_ss->xkb_compose_state);
		if (p_pressed) {
			xkb_keysym_t keysym = xkb_state_key_get_one_sym(p_ss->xkb_state, p_xkb_keycode);
			xkb_compose_feed_result compose_result = xkb_compose_state_feed(p_ss->xkb_compose_state, keysym);
			compose_status = xkb_compose_state_get_status(p_ss->xkb_compose_state);

			if (compose_result == XKB_COMPOSE_FEED_ACCEPTED && compose_status == XKB_COMPOSE_COMPOSED) {
				// We need to generate multiple key events to report the composed result, One
				// per character.
				char str_xkb[256] = {};
				int str_xkb_size = xkb_compose_state_get_utf8(p_ss->xkb_compose_state, str_xkb, 255);

				String decoded_str = String::utf8(str_xkb, str_xkb_size);
				for (int i = 0; i < decoded_str.length(); ++i) {
					Ref<InputEventKey> k = _seat_state_get_key_event(p_ss, p_xkb_keycode, p_pressed);
					if (k.is_null()) {
						continue;
					}

					k->set_unicode(decoded_str[i]);
					k->set_echo(p_echo);

					Ref<InputEventMessage> msg;
					msg.instantiate();
					msg->event = k;
					wayland_thread->push_message(msg);

					last_key = k->get_keycode();
				}
			}
		}
	}

	if (last_key == Key::NONE && compose_status == XKB_COMPOSE_NOTHING) {
		// If we continued with other compose status (e.g. XKB_COMPOSE_COMPOSING) we
		// would get the composing keys _and_ the result.
		Ref<InputEventKey> k = _seat_state_get_key_event(p_ss, p_xkb_keycode, p_pressed);
		if (k.is_valid()) {
			k->set_echo(p_echo);

			Ref<InputEventMessage> msg;
			msg.instantiate();
			msg->event = k;
			wayland_thread->push_message(msg);

			last_key = k->get_keycode();
		}
	}

	if (last_key != Key::NONE) {
		Ref<InputEventKey> uk = _seat_state_get_unstuck_key_event(p_ss, p_xkb_keycode, p_pressed, last_key);
		if (uk.is_valid()) {
			Ref<InputEventMessage> u_msg;
			u_msg.instantiate();
			u_msg->event = uk;
			wayland_thread->push_message(u_msg);
		}
	}
}

void WaylandThread::_set_current_seat(struct wl_seat *p_seat) {
	if (p_seat == wl_seat_current) {
		return;
	}

	SeatState *old_state = wl_seat_get_seat_state(wl_seat_current);

	if (old_state) {
		seat_state_unlock_pointer(old_state);
	}

	SeatState *new_state = wl_seat_get_seat_state(p_seat);
	seat_state_unlock_pointer(new_state);

	wl_seat_current = p_seat;
}

void WaylandThread::_window_hover(DisplayServerEnums::WindowID p_window_id) {
	if (hovered_window_id == p_window_id) {
		return;
	}

	Ref<WindowHoverMessage> winhov_msg;
	winhov_msg.instantiate();
	winhov_msg->id = p_window_id;

	push_message(winhov_msg);

	hovered_window_id = p_window_id;
}

// Most of the times we just want to update the hover to the currently pointed
// window. Making this the default helps with enforcing the correct behavior.
void WaylandThread::_window_hover() {
	DisplayServerEnums::WindowID pointed_id = pointer_get_pointed_window_id();
	if (window_exists(pointed_id)) {
		_window_hover(pointed_id);
	} else {
		_window_hover(DisplayServerEnums::INVALID_WINDOW_ID);
	}
}

// Returns whether it loaded the theme or not.
bool WaylandThread::_load_cursor_theme(int p_cursor_size) {
	if (wl_cursor_theme) {
		wl_cursor_theme_destroy(wl_cursor_theme);
		wl_cursor_theme = nullptr;
	}

	if (cursor_theme_name.is_empty()) {
		cursor_theme_name = "default";
	}

	print_verbose(vformat("Loading cursor theme \"%s\" size %d.", cursor_theme_name, p_cursor_size));

	wl_cursor_theme = wl_cursor_theme_load(cursor_theme_name.utf8().get_data(), p_cursor_size, registry.wl_shm);

	ERR_FAIL_NULL_V_MSG(wl_cursor_theme, false, "Can't load any cursor theme.");

	static const char *cursor_names[] = {
		"left_ptr",
		"xterm",
		"hand2",
		"cross",
		"watch",
		"left_ptr_watch",
		"fleur",
		"dnd-move",
		"crossed_circle",
		"v_double_arrow",
		"h_double_arrow",
		"size_bdiag",
		"size_fdiag",
		"move",
		"row_resize",
		"col_resize",
		"question_arrow"
	};

	static const char *cursor_names_fallback[] = {
		nullptr,
		nullptr,
		"pointer",
		"cross",
		"wait",
		"progress",
		"grabbing",
		"hand1",
		"forbidden",
		"ns-resize",
		"ew-resize",
		"fd_double_arrow",
		"bd_double_arrow",
		"fleur",
		"sb_v_double_arrow",
		"sb_h_double_arrow",
		"help"
	};

	for (int i = 0; i < DisplayServerEnums::CURSOR_MAX; i++) {
		struct wl_cursor *cursor = wl_cursor_theme_get_cursor(wl_cursor_theme, cursor_names[i]);

		if (!cursor && cursor_names_fallback[i]) {
			cursor = wl_cursor_theme_get_cursor(wl_cursor_theme, cursor_names_fallback[i]);
		}

		if (cursor && cursor->image_count > 0) {
			wl_cursors[i] = cursor;
		} else {
			wl_cursors[i] = nullptr;
			print_verbose("Failed loading cursor: " + String(cursor_names[i]));
		}
	}

	return true;
}

void WaylandThread::_update_scale(int p_scale) {
	if (p_scale <= cursor_scale) {
		return;
	}

	print_verbose(vformat("Bumping cursor scale to %d", p_scale));

	// There's some display that's bigger than the cache, let's update it.
	cursor_scale = p_scale;

	if (wl_cursor_theme == nullptr) {
		// Ugh. Either we're still initializing (this must've been called from the
		// first roundtrips) or we had some error while doing so. We'll trust that it
		// will be updated for us if needed.
		return;
	}

	int cursor_size = unscaled_cursor_size * p_scale;

	if (_load_cursor_theme(cursor_size)) {
		for (struct wl_seat *wl_seat : registry.wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			seat_state_update_cursor(ss);
		}
	}
}

void WaylandThread::_wl_registry_on_global(void *data, struct wl_registry *wl_registry, uint32_t name, const char *interface, uint32_t version) {
	RegistryState *registry = (RegistryState *)data;
	ERR_FAIL_NULL(registry);

	if (registry->global_names.has(name)) {
		WARN_PRINT("Received duplicate Wayland global announcement!");
	}

	registry->global_names.insert(name);

	if (strcmp(interface, wl_shm_interface.name) == 0) {
		registry->wl_shm = (struct wl_shm *)wl_registry_bind(wl_registry, name, &wl_shm_interface, 1);
		registry->wl_shm_name = name;
		return;
	}

	// NOTE: Deprecated.
	if (strcmp(interface, zxdg_exporter_v1_interface.name) == 0) {
		registry->xdg_exporter_v1 = (struct zxdg_exporter_v1 *)wl_registry_bind(wl_registry, name, &zxdg_exporter_v1_interface, 1);
		registry->xdg_exporter_v1_name = name;
		return;
	}

	if (strcmp(interface, zxdg_exporter_v2_interface.name) == 0) {
		registry->xdg_exporter_v2 = (struct zxdg_exporter_v2 *)wl_registry_bind(wl_registry, name, &zxdg_exporter_v2_interface, 1);
		registry->xdg_exporter_v2_name = name;
		return;
	}

	if (strcmp(interface, wl_compositor_interface.name) == 0) {
		registry->wl_compositor = (struct wl_compositor *)wl_registry_bind(wl_registry, name, &wl_compositor_interface, CLAMP((int)version, 1, 6));
		registry->wl_compositor_name = name;
		return;
	}

	if (strcmp(interface, wl_data_device_manager_interface.name) == 0) {
		registry->wl_data_device_manager = (struct wl_data_device_manager *)wl_registry_bind(wl_registry, name, &wl_data_device_manager_interface, CLAMP((int)version, 1, 3));
		registry->wl_data_device_manager_name = name;

		// This global creates some seat data. Let's do that for the ones already available.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wl_data_device == nullptr) {
				ss->wl_data_device = wl_data_device_manager_get_data_device(registry->wl_data_device_manager, wl_seat);
				wl_data_device_add_listener(ss->wl_data_device, &wl_data_device_listener, ss);
			}
		}
		return;
	}

	if (strcmp(interface, wl_output_interface.name) == 0) {
		struct wl_output *wl_output = (struct wl_output *)wl_registry_bind(wl_registry, name, &wl_output_interface, CLAMP((int)version, 1, 4));
		wl_proxy_tag_godot((struct wl_proxy *)wl_output);

		registry->wl_outputs.push_back(wl_output);

		ScreenState *ss = memnew(ScreenState);
		ss->wl_output_name = name;
		ss->wayland_thread = registry->wayland_thread;

		wl_proxy_tag_godot((struct wl_proxy *)wl_output);
		wl_output_add_listener(wl_output, &wl_output_listener, ss);
		return;
	}

	if (strcmp(interface, wl_seat_interface.name) == 0) {
		struct wl_seat *wl_seat = (struct wl_seat *)wl_registry_bind(wl_registry, name, &wl_seat_interface, CLAMP((int)version, 1, 9));
		wl_proxy_tag_godot((struct wl_proxy *)wl_seat);

		SeatState *ss = memnew(SeatState);
		ss->wl_seat = wl_seat;
		ss->wl_seat_name = name;

		ss->registry = registry;
		ss->wayland_thread = registry->wayland_thread;

		// Some extra stuff depends on other globals. We'll initialize them if the
		// globals are already there, otherwise we'll have to do that once and if they
		// get announced.
		//
		// NOTE: Don't forget to also bind/destroy with the respective global.
		if (!ss->wl_data_device && registry->wl_data_device_manager) {
			// Clipboard & DnD.
			ss->wl_data_device = wl_data_device_manager_get_data_device(registry->wl_data_device_manager, wl_seat);
			wl_data_device_add_listener(ss->wl_data_device, &wl_data_device_listener, ss);
		}

		if (!ss->wp_primary_selection_device && registry->wp_primary_selection_device_manager) {
			// Primary selection.
			ss->wp_primary_selection_device = zwp_primary_selection_device_manager_v1_get_device(registry->wp_primary_selection_device_manager, wl_seat);
			zwp_primary_selection_device_v1_add_listener(ss->wp_primary_selection_device, &wp_primary_selection_device_listener, ss);
		}

		if (!ss->wp_tablet_seat && registry->wp_tablet_manager) {
			// Tablet.
			ss->wp_tablet_seat = zwp_tablet_manager_v2_get_tablet_seat(registry->wp_tablet_manager, wl_seat);
			zwp_tablet_seat_v2_add_listener(ss->wp_tablet_seat, &wp_tablet_seat_listener, ss);
		}

		if (!ss->wp_text_input && registry->wp_text_input_manager) {
			// IME.
			ss->wp_text_input = zwp_text_input_manager_v3_get_text_input(registry->wp_text_input_manager, wl_seat);
			zwp_text_input_v3_add_listener(ss->wp_text_input, &wp_text_input_listener, ss);
		}

		registry->wl_seats.push_back(wl_seat);

		wl_seat_add_listener(wl_seat, &wl_seat_listener, ss);

		if (registry->wayland_thread->wl_seat_current == nullptr) {
			registry->wayland_thread->_set_current_seat(wl_seat);
		}

		return;
	}

	if (strcmp(interface, xdg_wm_base_interface.name) == 0) {
		registry->xdg_wm_base = (struct xdg_wm_base *)wl_registry_bind(wl_registry, name, &xdg_wm_base_interface, CLAMP((int)version, 1, 6));
		registry->xdg_wm_base_name = name;

		xdg_wm_base_add_listener(registry->xdg_wm_base, &xdg_wm_base_listener, nullptr);
		return;
	}

	if (strcmp(interface, wp_viewporter_interface.name) == 0) {
		registry->wp_viewporter = (struct wp_viewporter *)wl_registry_bind(wl_registry, name, &wp_viewporter_interface, 1);
		registry->wp_viewporter_name = name;
	}

	if (strcmp(interface, wp_color_manager_v1_interface.name) == 0) {
		registry->wp_color_manager = (struct wp_color_manager_v1 *)wl_registry_bind(wl_registry, name, &wp_color_manager_v1_interface, 1);
		registry->wp_color_manager_name = name;
		wl_proxy_tag_godot((struct wl_proxy *)registry->wp_color_manager);

		WaylandThread::ColorManagementState *color_state = memnew(WaylandThread::ColorManagementState);
		wp_color_manager_v1_add_listener(registry->wp_color_manager, &wp_color_manager_listener, color_state);
		return;
	}

	if (strcmp(interface, wp_cursor_shape_manager_v1_interface.name) == 0) {
		registry->wp_cursor_shape_manager = (struct wp_cursor_shape_manager_v1 *)wl_registry_bind(wl_registry, name, &wp_cursor_shape_manager_v1_interface, 1);
		registry->wp_cursor_shape_manager_name = name;
		return;
	}

	if (strcmp(interface, wp_fractional_scale_manager_v1_interface.name) == 0) {
		registry->wp_fractional_scale_manager = (struct wp_fractional_scale_manager_v1 *)wl_registry_bind(wl_registry, name, &wp_fractional_scale_manager_v1_interface, 1);
		registry->wp_fractional_scale_manager_name = name;

		// NOTE: We're not mapping the fractional scale object here because this is
		// supposed to be a "startup global". If for some reason this isn't true (who
		// knows), add a conditional branch for creating the add-on object.
	}

	if (strcmp(interface, zxdg_decoration_manager_v1_interface.name) == 0) {
		registry->xdg_decoration_manager = (struct zxdg_decoration_manager_v1 *)wl_registry_bind(wl_registry, name, &zxdg_decoration_manager_v1_interface, 1);
		registry->xdg_decoration_manager_name = name;
		return;
	}

	if (strcmp(interface, xdg_system_bell_v1_interface.name) == 0) {
		registry->xdg_system_bell = (struct xdg_system_bell_v1 *)wl_registry_bind(wl_registry, name, &xdg_system_bell_v1_interface, 1);
		registry->xdg_system_bell_name = name;
		return;
	}

	if (strcmp(interface, xdg_toplevel_icon_manager_v1_interface.name) == 0) {
		registry->xdg_toplevel_icon_manager = (struct xdg_toplevel_icon_manager_v1 *)wl_registry_bind(wl_registry, name, &xdg_toplevel_icon_manager_v1_interface, 1);
		registry->xdg_toplevel_icon_manager_name = name;

		if (registry->wayland_thread->xdg_icon) {
			xdg_toplevel_icon_v1_destroy(registry->wayland_thread->xdg_icon);
			registry->wayland_thread->xdg_icon = nullptr;
		}

		if (registry->wayland_thread->icon_buffer) {
			wl_buffer_destroy(registry->wayland_thread->icon_buffer);
			registry->wayland_thread->icon_buffer = nullptr;
		}

		return;
	}

	if (strcmp(interface, xdg_activation_v1_interface.name) == 0) {
		registry->xdg_activation = (struct xdg_activation_v1 *)wl_registry_bind(wl_registry, name, &xdg_activation_v1_interface, 1);
		registry->xdg_activation_name = name;
		return;
	}

	if (strcmp(interface, zwp_primary_selection_device_manager_v1_interface.name) == 0) {
		registry->wp_primary_selection_device_manager = (struct zwp_primary_selection_device_manager_v1 *)wl_registry_bind(wl_registry, name, &zwp_primary_selection_device_manager_v1_interface, 1);

		// This global creates some seat data. Let's do that for the ones already available.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (!ss->wp_primary_selection_device && registry->wp_primary_selection_device_manager) {
				ss->wp_primary_selection_device = zwp_primary_selection_device_manager_v1_get_device(registry->wp_primary_selection_device_manager, wl_seat);
				zwp_primary_selection_device_v1_add_listener(ss->wp_primary_selection_device, &wp_primary_selection_device_listener, ss);
			}
		}
	}

	if (strcmp(interface, zwp_relative_pointer_manager_v1_interface.name) == 0) {
		registry->wp_relative_pointer_manager = (struct zwp_relative_pointer_manager_v1 *)wl_registry_bind(wl_registry, name, &zwp_relative_pointer_manager_v1_interface, 1);
		registry->wp_relative_pointer_manager_name = name;
		return;
	}

	if (strcmp(interface, zwp_pointer_constraints_v1_interface.name) == 0) {
		registry->wp_pointer_constraints = (struct zwp_pointer_constraints_v1 *)wl_registry_bind(wl_registry, name, &zwp_pointer_constraints_v1_interface, 1);
		registry->wp_pointer_constraints_name = name;
		return;
	}

	if (strcmp(interface, zwp_pointer_gestures_v1_interface.name) == 0) {
		registry->wp_pointer_gestures = (struct zwp_pointer_gestures_v1 *)wl_registry_bind(wl_registry, name, &zwp_pointer_gestures_v1_interface, 1);
		registry->wp_pointer_gestures_name = name;
		return;
	}

	if (strcmp(interface, zwp_idle_inhibit_manager_v1_interface.name) == 0) {
		registry->wp_idle_inhibit_manager = (struct zwp_idle_inhibit_manager_v1 *)wl_registry_bind(wl_registry, name, &zwp_idle_inhibit_manager_v1_interface, 1);
		registry->wp_idle_inhibit_manager_name = name;
		return;
	}

	if (strcmp(interface, zwp_tablet_manager_v2_interface.name) == 0) {
		registry->wp_tablet_manager = (struct zwp_tablet_manager_v2 *)wl_registry_bind(wl_registry, name, &zwp_tablet_manager_v2_interface, 1);
		registry->wp_tablet_manager_name = name;

		// This global creates some seat data. Let's do that for the ones already available.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			ss->wp_tablet_seat = zwp_tablet_manager_v2_get_tablet_seat(registry->wp_tablet_manager, wl_seat);
			zwp_tablet_seat_v2_add_listener(ss->wp_tablet_seat, &wp_tablet_seat_listener, ss);
		}

		return;
	}

	if (strcmp(interface, zwp_text_input_manager_v3_interface.name) == 0) {
		registry->wp_text_input_manager = (struct zwp_text_input_manager_v3 *)wl_registry_bind(wl_registry, name, &zwp_text_input_manager_v3_interface, 1);
		registry->wp_text_input_manager_name = name;

		// This global creates some seat data. Let's do that for the ones already available.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			ss->wp_text_input = zwp_text_input_manager_v3_get_text_input(registry->wp_text_input_manager, wl_seat);
			zwp_text_input_v3_add_listener(ss->wp_text_input, &wp_text_input_listener, ss);
		}

		return;
	}

	if (strcmp(interface, wp_pointer_warp_v1_interface.name) == 0) {
		registry->wp_pointer_warp = (struct wp_pointer_warp_v1 *)wl_registry_bind(wl_registry, name, &wp_pointer_warp_v1_interface, 1);
		registry->wp_pointer_warp_name = name;
		return;
	}

	if (strcmp(interface, FIFO_INTERFACE_NAME) == 0) {
		registry->wp_fifo_manager_name = name;
	}

	if (strcmp(interface, godot_embedding_compositor_interface.name) == 0) {
		registry->godot_embedding_compositor = (struct godot_embedding_compositor *)wl_registry_bind(wl_registry, name, &godot_embedding_compositor_interface, 1);
		registry->godot_embedding_compositor_name = name;

		godot_embedding_compositor_add_listener(registry->godot_embedding_compositor, &godot_embedding_compositor_listener, memnew(EmbeddingCompositorState));
	}
}

void WaylandThread::_wl_registry_on_global_remove(void *data, struct wl_registry *wl_registry, uint32_t name) {
	RegistryState *registry = (RegistryState *)data;
	ERR_FAIL_NULL(registry);

	if (!registry->global_names.erase(name)) {
		WARN_PRINT("Received remove event for unknown Wayland global!");
	}

	if (name == registry->wl_shm_name) {
		if (registry->wl_shm) {
			wl_shm_destroy(registry->wl_shm);
			registry->wl_shm = nullptr;
		}

		registry->wl_shm_name = 0;

		return;
	}

	// NOTE: Deprecated.
	if (name == registry->xdg_exporter_v1_name) {
		if (registry->xdg_exporter_v1) {
			zxdg_exporter_v1_destroy(registry->xdg_exporter_v1);
			registry->xdg_exporter_v1 = nullptr;
		}

		registry->xdg_exporter_v1_name = 0;

		return;
	}

	if (name == registry->xdg_exporter_v2_name) {
		if (registry->xdg_exporter_v2) {
			zxdg_exporter_v2_destroy(registry->xdg_exporter_v2);
			registry->xdg_exporter_v2 = nullptr;
		}

		registry->xdg_exporter_v2_name = 0;

		return;
	}

	if (name == registry->wl_compositor_name) {
		if (registry->wl_compositor) {
			wl_compositor_destroy(registry->wl_compositor);
			registry->wl_compositor = nullptr;
		}

		registry->wl_compositor_name = 0;

		return;
	}

	if (name == registry->wl_data_device_manager_name) {
		if (registry->wl_data_device_manager) {
			wl_data_device_manager_destroy(registry->wl_data_device_manager);
			registry->wl_data_device_manager = nullptr;
		}

		registry->wl_data_device_manager_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wl_data_device) {
				wl_data_device_destroy(ss->wl_data_device);
				ss->wl_data_device = nullptr;
			}

			ss->wl_data_device = nullptr;
		}

		return;
	}

	if (name == registry->xdg_wm_base_name) {
		if (registry->xdg_wm_base) {
			xdg_wm_base_destroy(registry->xdg_wm_base);
			registry->xdg_wm_base = nullptr;
		}

		registry->xdg_wm_base_name = 0;

		return;
	}

	if (name == registry->wp_viewporter_name) {
		for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : registry->wayland_thread->windows) {
			WindowState &ws = pair.value;
			if (registry->wp_viewporter) {
				wp_viewporter_destroy(registry->wp_viewporter);
				registry->wp_viewporter = nullptr;
			}

			if (ws.wp_viewport) {
				wp_viewport_destroy(ws.wp_viewport);
				ws.wp_viewport = nullptr;
			}
		}

		registry->wp_viewporter_name = 0;

		return;
	}

	if (name == registry->wp_color_manager_name) {
		for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : registry->wayland_thread->windows) {
			WindowState ws = pair.value;

			if (ws.wp_color_management_surface) {
				wp_color_management_surface_v1_destroy(ws.wp_color_management_surface);
				ws.wp_color_management_surface = nullptr;
			}

			if (ws.wp_color_management_surface_feedback) {
				wp_color_management_surface_feedback_v1_destroy(ws.wp_color_management_surface_feedback);
				ws.wp_color_management_surface_feedback = nullptr;
			}
		}

		if (registry->wp_color_manager) {
			ColorManagementState *color_state = wp_color_manager_get_state(registry->wp_color_manager);
			memdelete(color_state);

			wp_color_manager_v1_destroy(registry->wp_color_manager);
			registry->wp_color_manager = nullptr;
		}

		registry->wp_color_manager_name = 0;
	}

	if (name == registry->wp_cursor_shape_manager_name) {
		if (registry->wp_cursor_shape_manager) {
			wp_cursor_shape_manager_v1_destroy(registry->wp_cursor_shape_manager);
			registry->wp_cursor_shape_manager = nullptr;
		}

		registry->wp_cursor_shape_manager_name = 0;

		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wp_cursor_shape_device) {
				wp_cursor_shape_device_v1_destroy(ss->wp_cursor_shape_device);
				ss->wp_cursor_shape_device = nullptr;
			}
		}
	}

	if (name == registry->wp_fractional_scale_manager_name) {
		for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : registry->wayland_thread->windows) {
			WindowState &ws = pair.value;

			if (registry->wp_fractional_scale_manager) {
				wp_fractional_scale_manager_v1_destroy(registry->wp_fractional_scale_manager);
				registry->wp_fractional_scale_manager = nullptr;
			}

			if (ws.wp_fractional_scale) {
				wp_fractional_scale_v1_destroy(ws.wp_fractional_scale);
				ws.wp_fractional_scale = nullptr;
			}
		}

		registry->wp_fractional_scale_manager_name = 0;
	}

	if (name == registry->xdg_decoration_manager_name) {
		if (registry->xdg_decoration_manager) {
			zxdg_decoration_manager_v1_destroy(registry->xdg_decoration_manager);
			registry->xdg_decoration_manager = nullptr;
		}

		registry->xdg_decoration_manager_name = 0;

		return;
	}

	if (name == registry->xdg_system_bell_name) {
		if (registry->xdg_system_bell) {
			xdg_system_bell_v1_destroy(registry->xdg_system_bell);
			registry->xdg_system_bell = nullptr;
		}

		registry->xdg_system_bell_name = 0;

		return;
	}

	if (name == registry->xdg_toplevel_icon_manager_name) {
		if (registry->xdg_toplevel_icon_manager) {
			xdg_toplevel_icon_manager_v1_destroy(registry->xdg_toplevel_icon_manager);
			registry->xdg_toplevel_icon_manager = nullptr;
		}

		if (registry->wayland_thread->xdg_icon) {
			xdg_toplevel_icon_v1_destroy(registry->wayland_thread->xdg_icon);
		}

		if (registry->wayland_thread->icon_buffer) {
			wl_buffer_destroy(registry->wayland_thread->icon_buffer);
		}

		registry->xdg_toplevel_icon_manager_name = 0;

		return;
	}

	if (name == registry->xdg_activation_name) {
		if (registry->xdg_activation) {
			xdg_activation_v1_destroy(registry->xdg_activation);
			registry->xdg_activation = nullptr;
		}

		registry->xdg_activation_name = 0;

		return;
	}

	if (name == registry->wp_primary_selection_device_manager_name) {
		if (registry->wp_primary_selection_device_manager) {
			zwp_primary_selection_device_manager_v1_destroy(registry->wp_primary_selection_device_manager);
			registry->wp_primary_selection_device_manager = nullptr;
		}

		registry->wp_primary_selection_device_manager_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wp_primary_selection_device) {
				zwp_primary_selection_device_v1_destroy(ss->wp_primary_selection_device);
				ss->wp_primary_selection_device = nullptr;
			}

			if (ss->wp_primary_selection_source) {
				zwp_primary_selection_source_v1_destroy(ss->wp_primary_selection_source);
				ss->wp_primary_selection_source = nullptr;
			}

			if (ss->wp_primary_selection_offer) {
				memfree(wp_primary_selection_offer_get_offer_state(ss->wp_primary_selection_offer));
				zwp_primary_selection_offer_v1_destroy(ss->wp_primary_selection_offer);
				ss->wp_primary_selection_offer = nullptr;
			}
		}

		return;
	}

	if (name == registry->wp_relative_pointer_manager_name) {
		if (registry->wp_relative_pointer_manager) {
			zwp_relative_pointer_manager_v1_destroy(registry->wp_relative_pointer_manager);
			registry->wp_relative_pointer_manager = nullptr;
		}

		registry->wp_relative_pointer_manager_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wp_relative_pointer) {
				zwp_relative_pointer_v1_destroy(ss->wp_relative_pointer);
				ss->wp_relative_pointer = nullptr;
			}
		}

		return;
	}

	if (name == registry->wp_pointer_constraints_name) {
		if (registry->wp_pointer_constraints) {
			zwp_pointer_constraints_v1_destroy(registry->wp_pointer_constraints);
			registry->wp_pointer_constraints = nullptr;
		}

		registry->wp_pointer_constraints_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wp_relative_pointer) {
				zwp_relative_pointer_v1_destroy(ss->wp_relative_pointer);
				ss->wp_relative_pointer = nullptr;
			}

			if (ss->wp_locked_pointer) {
				zwp_locked_pointer_v1_destroy(ss->wp_locked_pointer);
				ss->wp_locked_pointer = nullptr;
			}

			if (ss->wp_confined_pointer) {
				zwp_confined_pointer_v1_destroy(ss->wp_confined_pointer);
				ss->wp_confined_pointer = nullptr;
			}
		}

		return;
	}

	if (name == registry->wp_pointer_gestures_name) {
		if (registry->wp_pointer_gestures) {
			zwp_pointer_gestures_v1_destroy(registry->wp_pointer_gestures);
		}

		registry->wp_pointer_gestures = nullptr;
		registry->wp_pointer_gestures_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wp_pointer_gesture_pinch) {
				zwp_pointer_gesture_pinch_v1_destroy(ss->wp_pointer_gesture_pinch);
				ss->wp_pointer_gesture_pinch = nullptr;
			}
		}

		return;
	}

	if (name == registry->wp_idle_inhibit_manager_name) {
		if (registry->wp_idle_inhibit_manager) {
			zwp_idle_inhibit_manager_v1_destroy(registry->wp_idle_inhibit_manager);
			registry->wp_idle_inhibit_manager = nullptr;
		}

		registry->wp_idle_inhibit_manager_name = 0;

		return;
	}

	if (name == registry->wp_tablet_manager_name) {
		if (registry->wp_tablet_manager) {
			zwp_tablet_manager_v2_destroy(registry->wp_tablet_manager);
			registry->wp_tablet_manager = nullptr;
		}

		registry->wp_tablet_manager_name = 0;

		// This global is used to create some seat data. Let's clean it.
		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			for (struct zwp_tablet_tool_v2 *tool : ss->tablet_tools) {
				TabletToolState *state = wp_tablet_tool_get_state(tool);
				memdelete(state);

				zwp_tablet_tool_v2_destroy(tool);
			}

			ss->tablet_tools.clear();
		}

		return;
	}

	if (name == registry->wp_text_input_manager_name) {
		if (registry->wp_text_input_manager) {
			zwp_text_input_manager_v3_destroy(registry->wp_text_input_manager);
			registry->wp_text_input_manager = nullptr;
		}

		registry->wp_text_input_manager_name = 0;

		for (struct wl_seat *wl_seat : registry->wl_seats) {
			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			zwp_text_input_v3_destroy(ss->wp_text_input);
			ss->wp_text_input = nullptr;
		}

		return;
	}

	if (name == registry->wp_pointer_warp_name) {
		if (registry->wp_pointer_warp) {
			wp_pointer_warp_v1_destroy(registry->wp_pointer_warp);
			registry->wp_pointer_warp = nullptr;
		}

		registry->wp_pointer_warp_name = 0;

		return;
	}

	{
		// Iterate through all of the seats to find if any got removed.
		List<struct wl_seat *>::Element *E = registry->wl_seats.front();
		while (E) {
			struct wl_seat *wl_seat = E->get();
			List<struct wl_seat *>::Element *N = E->next();

			SeatState *ss = wl_seat_get_seat_state(wl_seat);
			ERR_FAIL_NULL(ss);

			if (ss->wl_seat_name == name) {
				if (wl_seat) {
					wl_seat_destroy(wl_seat);
				}

				if (ss->wl_data_device) {
					wl_data_device_destroy(ss->wl_data_device);
				}

				if (ss->wp_tablet_seat) {
					zwp_tablet_seat_v2_destroy(ss->wp_tablet_seat);

					for (struct zwp_tablet_tool_v2 *tool : ss->tablet_tools) {
						TabletToolState *state = wp_tablet_tool_get_state(tool);
						memdelete(state);

						zwp_tablet_tool_v2_destroy(tool);
					}
				}

				memdelete(ss);

				registry->wl_seats.erase(E);
				return;
			}

			E = N;
		}
	}

	{
		// Iterate through all of the outputs to find if any got removed.
		// FIXME: This is a very bruteforce approach.
		List<struct wl_output *>::Element *it = registry->wl_outputs.front();
		while (it) {
			// Iterate through all of the screens to find if any got removed.
			struct wl_output *wl_output = it->get();
			ERR_FAIL_NULL(wl_output);

			ScreenState *ss = wl_output_get_screen_state(wl_output);

			if (ss->wl_output_name == name) {
				registry->wl_outputs.erase(it);

				memdelete(ss);
				wl_output_destroy(wl_output);

				return;
			}

			it = it->next();
		}
	}

	if (name == registry->wp_fifo_manager_name) {
		registry->wp_fifo_manager_name = 0;
	}

	if (name == registry->godot_embedding_compositor_name) {
		registry->godot_embedding_compositor_name = 0;

		EmbeddingCompositorState *es = godot_embedding_compositor_get_state(registry->godot_embedding_compositor);
		ERR_FAIL_NULL(es);

		es->mapped_clients.clear();

		for (struct godot_embedded_client *client : es->clients) {
			godot_embedded_client_destroy(client);
		}
		es->clients.clear();

		memdelete(es);

		godot_embedding_compositor_destroy(registry->godot_embedding_compositor);
		registry->godot_embedding_compositor = nullptr;
	}
}

void WaylandThread::_wl_surface_on_enter(void *data, struct wl_surface *wl_surface, struct wl_output *wl_output) {
	if (!wl_output || !wl_proxy_is_godot((struct wl_proxy *)wl_output)) {
		// This won't have the right data bound to it. Not worth it and would probably
		// just break everything.
		return;
	}

	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Window entered output %x.", (size_t)wl_output));

	ws->wl_outputs.insert(wl_output);

	// Workaround for buffer scaling as there's no guaranteed way of knowing the
	// preferred scale.
	// TODO: Skip this branch for newer `wl_surface`s once we add support for
	// `wl_surface::preferred_buffer_scale`
	if (ws->preferred_fractional_scale == 0) {
		window_state_update_size(ws, ws->rect.size.width, ws->rect.size.height);
	}
}

void WaylandThread::_frame_wl_callback_on_done(void *data, struct wl_callback *wl_callback, uint32_t callback_data) {
	wl_callback_destroy(wl_callback);

	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);
	ERR_FAIL_NULL(ws->wayland_thread);
	ERR_FAIL_NULL(ws->wl_surface);

	ws->last_frame_time = OS::get_singleton()->get_ticks_usec();
	ws->wayland_thread->set_frame();

	ws->frame_callback = wl_surface_frame(ws->wl_surface);
	wl_callback_add_listener(ws->frame_callback, &frame_wl_callback_listener, ws);
}

void WaylandThread::_wl_surface_on_leave(void *data, struct wl_surface *wl_surface, struct wl_output *wl_output) {
	if (!wl_output || !wl_proxy_is_godot((struct wl_proxy *)wl_output)) {
		// This won't have the right data bound to it. Not worth it and would probably
		// just break everything.
		return;
	}

	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->wl_outputs.erase(wl_output);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Window left output %x.\n", (size_t)wl_output));
}

// TODO: Add support to this event.
void WaylandThread::_wl_surface_on_preferred_buffer_scale(void *data, struct wl_surface *wl_surface, int32_t factor) {
}

// TODO: Add support to this event.
void WaylandThread::_wl_surface_on_preferred_buffer_transform(void *data, struct wl_surface *wl_surface, uint32_t transform) {
}

void WaylandThread::_wl_output_on_geometry(void *data, struct wl_output *wl_output, int32_t x, int32_t y, int32_t physical_width, int32_t physical_height, int32_t subpixel, const char *make, const char *model, int32_t transform) {
	ScreenState *ss = (ScreenState *)data;
	ERR_FAIL_NULL(ss);

	ss->pending_data.position.x = x;

	ss->pending_data.position.x = x;
	ss->pending_data.position.y = y;

	ss->pending_data.physical_size.width = physical_width;
	ss->pending_data.physical_size.height = physical_height;

	ss->pending_data.make.clear();
	ss->pending_data.make.append_utf8(make);
	ss->pending_data.model.clear();
	ss->pending_data.model.append_utf8(model);

	// `wl_output::done` is a version 2 addition. We'll directly update the data
	// for compatibility.
	if (wl_output_get_version(wl_output) == 1) {
		ss->data = ss->pending_data;
	}
}

void WaylandThread::_wl_output_on_mode(void *data, struct wl_output *wl_output, uint32_t flags, int32_t width, int32_t height, int32_t refresh) {
	ScreenState *ss = (ScreenState *)data;
	ERR_FAIL_NULL(ss);

	if (!(flags & WL_OUTPUT_MODE_CURRENT)) {
		return;
	}

	ss->pending_data.size.width = width;
	ss->pending_data.size.height = height;

	ss->pending_data.refresh_rate = refresh ? refresh / 1000.0f : -1;

	// `wl_output::done` is a version 2 addition. We'll directly update the data
	// for compatibility.
	if (wl_output_get_version(wl_output) == 1) {
		ss->data = ss->pending_data;
	}
}

// NOTE: The following `wl_output` events are only for version 2 onwards, so we
// can assume that they're "atomic" (i.e. rely on the `wl_output::done` event).

void WaylandThread::_wl_output_on_done(void *data, struct wl_output *wl_output) {
	ScreenState *ss = (ScreenState *)data;
	ERR_FAIL_NULL(ss);

	ss->data = ss->pending_data;

	ss->wayland_thread->_update_scale(ss->data.scale);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Output %x done.", (size_t)wl_output));
}

void WaylandThread::_wl_output_on_scale(void *data, struct wl_output *wl_output, int32_t factor) {
	ScreenState *ss = (ScreenState *)data;
	ERR_FAIL_NULL(ss);

	ss->pending_data.scale = factor;

	DEBUG_LOG_WAYLAND_THREAD(vformat("Output %x scale %d", (size_t)wl_output, factor));
}

void WaylandThread::_wl_output_on_name(void *data, struct wl_output *wl_output, const char *name) {
}

void WaylandThread::_wl_output_on_description(void *data, struct wl_output *wl_output, const char *description) {
}

void WaylandThread::_xdg_wm_base_on_ping(void *data, struct xdg_wm_base *xdg_wm_base, uint32_t serial) {
	xdg_wm_base_pong(xdg_wm_base, serial);
}

void WaylandThread::_xdg_surface_on_configure(void *data, struct xdg_surface *xdg_surface, uint32_t serial) {
	xdg_surface_ack_configure(xdg_surface, serial);

	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->ready = true;

	DEBUG_LOG_WAYLAND_THREAD(vformat("xdg surface on configure rect %s", ws->rect));
}

void WaylandThread::_xdg_toplevel_on_configure(void *data, struct xdg_toplevel *xdg_toplevel, int32_t width, int32_t height, struct wl_array *states) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	if (width == 0) {
		width = ws->rect.size.width;
	}

	if (height == 0) {
		height = ws->rect.size.height;
	}

	// Expect the window to be in a plain state. It will get properly set if the
	// compositor reports otherwise below.
	ws->mode = DisplayServerEnums::WINDOW_MODE_WINDOWED;
	ws->maximized = false;
	ws->fullscreen = false;
	ws->resizing = false;
	ws->tiled_left = false;
	ws->tiled_right = false;
	ws->tiled_top = false;
	ws->tiled_bottom = false;
	ws->suspended = false;

	uint32_t *state = nullptr;
	wl_array_for_each(state, states) {
		switch (*state) {
			case XDG_TOPLEVEL_STATE_MAXIMIZED: {
				ws->mode = DisplayServerEnums::WINDOW_MODE_MAXIMIZED;
				ws->maximized = true;
			} break;

			case XDG_TOPLEVEL_STATE_FULLSCREEN: {
				ws->mode = DisplayServerEnums::WINDOW_MODE_FULLSCREEN;
				ws->fullscreen = true;
			} break;

			case XDG_TOPLEVEL_STATE_RESIZING: {
				ws->resizing = true;
			} break;

			case XDG_TOPLEVEL_STATE_TILED_LEFT: {
				ws->tiled_left = true;
			} break;

			case XDG_TOPLEVEL_STATE_TILED_RIGHT: {
				ws->tiled_right = true;
			} break;

			case XDG_TOPLEVEL_STATE_TILED_TOP: {
				ws->tiled_top = true;
			} break;

			case XDG_TOPLEVEL_STATE_TILED_BOTTOM: {
				ws->tiled_bottom = true;
			} break;

			case XDG_TOPLEVEL_STATE_SUSPENDED: {
				ws->suspended = true;
			} break;

			default: {
				// We don't care about the other states (for now).
			} break;
		}
	}

	window_state_update_size(ws, width, height);

	DEBUG_LOG_WAYLAND_THREAD(vformat("XDG toplevel on configure width %d height %d.", width, height));
}

void WaylandThread::_xdg_toplevel_on_close(void *data, struct xdg_toplevel *xdg_toplevel) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	Ref<WindowEventMessage> msg;
	msg.instantiate();
	msg->id = ws->id;
	msg->event = DisplayServerEnums::WINDOW_EVENT_CLOSE_REQUEST;
	ws->wayland_thread->push_message(msg);
}

void WaylandThread::_xdg_toplevel_on_configure_bounds(void *data, struct xdg_toplevel *xdg_toplevel, int32_t width, int32_t height) {
}

void WaylandThread::_xdg_toplevel_on_wm_capabilities(void *data, struct xdg_toplevel *xdg_toplevel, struct wl_array *capabilities) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->can_maximize = false;
	ws->can_fullscreen = false;
	ws->can_minimize = false;

	uint32_t *capability = nullptr;
	wl_array_for_each(capability, capabilities) {
		switch (*capability) {
			case XDG_TOPLEVEL_WM_CAPABILITIES_MAXIMIZE: {
				ws->can_maximize = true;
			} break;
			case XDG_TOPLEVEL_WM_CAPABILITIES_FULLSCREEN: {
				ws->can_fullscreen = true;
			} break;

			case XDG_TOPLEVEL_WM_CAPABILITIES_MINIMIZE: {
				ws->can_minimize = true;
			} break;

			default: {
			} break;
		}
	}
}

void WaylandThread::_xdg_popup_on_configure(void *data, struct xdg_popup *xdg_popup, int32_t x, int32_t y, int32_t width, int32_t height) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	if (width == 0) {
		width = ws->rect.size.width;
	}

	if (height == 0) {
		height = ws->rect.size.height;
	}

	window_state_update_size(ws, width, height);

	WindowState *parent = ws->wayland_thread->window_get_state(ws->parent_id);
	ERR_FAIL_NULL(parent);

	Point2i pos = Point2i(x, y);
#ifdef LIBDECOR_ENABLED
	if (parent->libdecor_frame) {
		int translated_x = x;
		int translated_y = y;
		libdecor_frame_translate_coordinate(parent->libdecor_frame, x, y, &translated_x, &translated_y);

		pos.x = translated_x;
		pos.y = translated_y;
	}
#endif

	// Looks like the position returned here is relative to the parent. We have to
	// accumulate it or there's gonna be a lot of confusion godot-side.
	pos += parent->rect.position;

	if (ws->rect.position != pos) {
		DEBUG_LOG_WAYLAND_THREAD(vformat("Repositioning popup %d from %s to %s", ws->id, ws->rect.position, pos));

		double parent_scale = window_state_get_scale_factor(parent);

		ws->rect.position = pos;

		Ref<WindowRectMessage> rect_msg;
		rect_msg.instantiate();
		rect_msg->id = ws->id;
		rect_msg->rect.position = scale_vector2i(ws->rect.position, parent_scale);
		rect_msg->rect.size = scale_vector2i(ws->rect.size, parent_scale);
		rect_msg->buffer_scale = window_state_get_preferred_buffer_scale(ws);

		ws->wayland_thread->push_message(rect_msg);
	}

	DEBUG_LOG_WAYLAND_THREAD(vformat("xdg popup on configure x%d y%d w%d h%d", x, y, width, height));
}

void WaylandThread::_xdg_popup_on_popup_done(void *data, struct xdg_popup *xdg_popup) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	Ref<WindowEventMessage> ev_msg;
	ev_msg.instantiate();
	ev_msg->id = ws->id;
	ev_msg->event = DisplayServerEnums::WINDOW_EVENT_FORCE_CLOSE;

	ws->wayland_thread->push_message(ev_msg);
}

void WaylandThread::_xdg_popup_on_repositioned(void *data, struct xdg_popup *xdg_popup, uint32_t token) {
	DEBUG_LOG_WAYLAND_THREAD(vformat("stub xdg popup repositioned %x", token));
}

// NOTE: Deprecated.
void WaylandThread::_xdg_exported_v1_on_handle(void *data, zxdg_exported_v1 *exported, const char *handle) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->exported_handle = vformat("wayland:%s", String::utf8(handle));
}

void WaylandThread::_xdg_exported_v2_on_handle(void *data, zxdg_exported_v2 *exported, const char *handle) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->exported_handle = vformat("wayland:%s", String::utf8(handle));
}

void WaylandThread::_xdg_toplevel_decoration_on_configure(void *data, struct zxdg_toplevel_decoration_v1 *xdg_toplevel_decoration, uint32_t mode) {
	if (mode == ZXDG_TOPLEVEL_DECORATION_V1_MODE_CLIENT_SIDE) {
#ifdef LIBDECOR_ENABLED
		WARN_PRINT_ONCE("Native client side decorations are not yet supported without libdecor!");
#else
		WARN_PRINT_ONCE("Native client side decorations are not yet supported!");
#endif // LIBDECOR_ENABLED
	}
}

#ifdef LIBDECOR_ENABLED
void WaylandThread::libdecor_on_error(struct libdecor *context, enum libdecor_error error, const char *message) {
	ERR_PRINT(vformat("libdecor error %d: %s", error, message));
}

// NOTE: This is pretty much a reimplementation of _xdg_surface_on_configure
// and _xdg_toplevel_on_configure. Libdecor really likes wrapping everything,
// forcing us to do stuff like this.
void WaylandThread::libdecor_frame_on_configure(struct libdecor_frame *frame, struct libdecor_configuration *configuration, void *user_data) {
	WindowState *ws = (WindowState *)user_data;
	ERR_FAIL_NULL(ws);

	ws->ready = true;

	int width = 0;
	int height = 0;

	ws->pending_libdecor_configuration = configuration;

	if (!libdecor_configuration_get_content_size(configuration, frame, &width, &height)) {
		// The configuration doesn't have a size. We'll use the one already set in the window.
		width = ws->rect.size.width;
		height = ws->rect.size.height;
	}

	ERR_FAIL_COND_MSG(width == 0 || height == 0, "Window has invalid size.");

	libdecor_window_state window_state = LIBDECOR_WINDOW_STATE_NONE;

	// Expect the window to be in a plain state. It will get properly set if the
	// compositor reports otherwise below.
	ws->mode = DisplayServerEnums::WINDOW_MODE_WINDOWED;
	ws->maximized = false;
	ws->fullscreen = false;
	ws->resizing = false;
	ws->tiled_left = false;
	ws->tiled_right = false;
	ws->tiled_top = false;
	ws->tiled_bottom = false;
	ws->suspended = false;

	if (libdecor_configuration_get_window_state(configuration, &window_state)) {
		if (window_state & LIBDECOR_WINDOW_STATE_MAXIMIZED) {
			ws->mode = DisplayServerEnums::WINDOW_MODE_MAXIMIZED;
			ws->maximized = true;
		}

		if (window_state & LIBDECOR_WINDOW_STATE_FULLSCREEN) {
			ws->mode = DisplayServerEnums::WINDOW_MODE_FULLSCREEN;
			ws->fullscreen = true;
		}

		// libdecor doesn't have the resizing state for whatever reason.

		if (window_state & LIBDECOR_WINDOW_STATE_TILED_LEFT) {
			ws->tiled_left = true;
		}

		if (window_state & LIBDECOR_WINDOW_STATE_TILED_RIGHT) {
			ws->tiled_right = true;
		}

		if (window_state & LIBDECOR_WINDOW_STATE_TILED_TOP) {
			ws->tiled_top = true;
		}

		if (window_state & LIBDECOR_WINDOW_STATE_TILED_BOTTOM) {
			ws->tiled_bottom = true;
		}

		if (window_state & LIBDECOR_WINDOW_STATE_SUSPENDED) {
			ws->suspended = true;
		}
	}

	window_state_update_size(ws, width, height);

	DEBUG_LOG_WAYLAND_THREAD(vformat("libdecor frame on configure rect %s", ws->rect));
}

void WaylandThread::libdecor_frame_on_close(struct libdecor_frame *frame, void *user_data) {
	WindowState *ws = (WindowState *)user_data;
	ERR_FAIL_NULL(ws);

	Ref<WindowEventMessage> winevent_msg;
	winevent_msg.instantiate();
	winevent_msg->id = ws->id;
	winevent_msg->event = DisplayServerEnums::WINDOW_EVENT_CLOSE_REQUEST;

	ws->wayland_thread->push_message(winevent_msg);

	DEBUG_LOG_WAYLAND_THREAD("libdecor frame on close");
}

void WaylandThread::libdecor_frame_on_commit(struct libdecor_frame *frame, void *user_data) {
	// We're skipping this as we don't really care about libdecor's commit for
	// atomicity reasons. See `_frame_wl_callback_on_done` for more info.

	DEBUG_LOG_WAYLAND_THREAD("libdecor frame on commit");
}

void WaylandThread::libdecor_frame_on_dismiss_popup(struct libdecor_frame *frame, const char *seat_name, void *user_data) {
}
#endif // LIBDECOR_ENABLED

void WaylandThread::_wl_seat_on_capabilities(void *data, struct wl_seat *wl_seat, uint32_t capabilities) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	// Pointer handling.
	if (capabilities & WL_SEAT_CAPABILITY_POINTER) {
		if (!ss->wl_pointer) {
			ss->cursor_surface = wl_compositor_create_surface(ss->registry->wl_compositor);
			wl_surface_commit(ss->cursor_surface);

			ss->wl_pointer = wl_seat_get_pointer(wl_seat);
			wl_pointer_add_listener(ss->wl_pointer, &wl_pointer_listener, ss);

			if (ss->registry->wp_cursor_shape_manager) {
				ss->wp_cursor_shape_device = wp_cursor_shape_manager_v1_get_pointer(ss->registry->wp_cursor_shape_manager, ss->wl_pointer);
			}

			if (ss->registry->wp_relative_pointer_manager) {
				ss->wp_relative_pointer = zwp_relative_pointer_manager_v1_get_relative_pointer(ss->registry->wp_relative_pointer_manager, ss->wl_pointer);
				zwp_relative_pointer_v1_add_listener(ss->wp_relative_pointer, &wp_relative_pointer_listener, ss);
			}

			if (ss->registry->wp_pointer_gestures) {
				ss->wp_pointer_gesture_pinch = zwp_pointer_gestures_v1_get_pinch_gesture(ss->registry->wp_pointer_gestures, ss->wl_pointer);
				zwp_pointer_gesture_pinch_v1_add_listener(ss->wp_pointer_gesture_pinch, &wp_pointer_gesture_pinch_listener, ss);
			}

			// TODO: Constrain new pointers if the global mouse mode is constrained.
		}
	} else {
		if (ss->cursor_frame_callback) {
			// Just in case. I got bitten by weird race-like conditions already.
			wl_callback_set_user_data(ss->cursor_frame_callback, nullptr);

			wl_callback_destroy(ss->cursor_frame_callback);
			ss->cursor_frame_callback = nullptr;
		}

		if (ss->cursor_surface) {
			wl_surface_destroy(ss->cursor_surface);
			ss->cursor_surface = nullptr;
		}

		if (ss->wl_pointer) {
			wl_pointer_destroy(ss->wl_pointer);
			ss->wl_pointer = nullptr;
		}

		if (ss->wp_cursor_shape_device) {
			wp_cursor_shape_device_v1_destroy(ss->wp_cursor_shape_device);
			ss->wp_cursor_shape_device = nullptr;
		}

		if (ss->wp_relative_pointer) {
			zwp_relative_pointer_v1_destroy(ss->wp_relative_pointer);
			ss->wp_relative_pointer = nullptr;
		}

		if (ss->wp_confined_pointer) {
			zwp_confined_pointer_v1_destroy(ss->wp_confined_pointer);
			ss->wp_confined_pointer = nullptr;
		}

		if (ss->wp_locked_pointer) {
			zwp_locked_pointer_v1_destroy(ss->wp_locked_pointer);
			ss->wp_locked_pointer = nullptr;
		}
	}

	// Keyboard handling.
	if (capabilities & WL_SEAT_CAPABILITY_KEYBOARD) {
		if (!ss->wl_keyboard) {
			ss->xkb_context = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
			ERR_FAIL_NULL(ss->xkb_context);

			ss->wl_keyboard = wl_seat_get_keyboard(wl_seat);
			wl_keyboard_add_listener(ss->wl_keyboard, &wl_keyboard_listener, ss);
		}
	} else {
		if (ss->xkb_context) {
			xkb_context_unref(ss->xkb_context);
			ss->xkb_context = nullptr;
		}

		if (ss->xkb_compose_table) {
			xkb_compose_table_unref(ss->xkb_compose_table);
			ss->xkb_compose_table = nullptr;
		}

		if (ss->xkb_compose_state) {
			xkb_compose_state_unref(ss->xkb_compose_state);
			ss->xkb_compose_state = nullptr;
		}

		if (ss->xkb_keymap) {
			xkb_keymap_unref(ss->xkb_keymap);
			ss->xkb_keymap = nullptr;
		}

		if (ss->xkb_state) {
			xkb_state_unref(ss->xkb_state);
			ss->xkb_state = nullptr;
		}

		if (ss->wl_keyboard) {
			wl_keyboard_destroy(ss->wl_keyboard);
			ss->wl_keyboard = nullptr;
		}
	}

	if (capabilities & WL_SEAT_CAPABILITY_TOUCH) {
		if (!ss->wl_touch) {
			ss->wl_touch = wl_seat_get_touch(wl_seat);
			wl_touch_add_listener(ss->wl_touch, &wl_touch_listener, ss);
		}

		wayland_thread->has_touch = true;
	} else {
		if (ss->wl_touch) {
			wl_touch_destroy(ss->wl_touch);
			ss->wl_touch = nullptr;
		}

		wayland_thread->has_touch = false;
		for (struct wl_seat *i : wayland_thread->registry.wl_seats) {
			SeatState *i_ss = wl_seat_get_seat_state(i);
			ERR_CONTINUE(i_ss == nullptr);

			if (i_ss->wl_touch != nullptr) {
				wayland_thread->has_touch = true;
				break;
			}
		}
	}
}

void WaylandThread::_wl_seat_on_name(void *data, struct wl_seat *wl_seat, const char *name) {
}

void WaylandThread::_cursor_frame_callback_on_done(void *data, struct wl_callback *wl_callback, uint32_t time_ms) {
	wl_callback_destroy(wl_callback);

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->cursor_frame_callback = nullptr;

	ss->cursor_time_ms = time_ms;

	seat_state_update_cursor(ss);
}

void WaylandThread::_wl_pointer_on_enter(void *data, struct wl_pointer *wl_pointer, uint32_t serial, struct wl_surface *surface, wl_fixed_t surface_x, wl_fixed_t surface_y) {
	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ERR_FAIL_NULL(ss->cursor_surface);

	PointerData &pd = ss->pointer_data_buffer;

	ss->pointer_enter_serial = serial;
	pd.pointed_id = ws->id;
	pd.last_pointed_id = ws->id;
	pd.position.x = wl_fixed_to_double(surface_x);
	pd.position.y = wl_fixed_to_double(surface_y);

	seat_state_update_cursor(ss);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Pointer entered window %d.", ws->id));

	if (wl_pointer_get_version(wl_pointer) < WL_POINTER_FRAME_SINCE_VERSION) {
		_wl_pointer_on_frame(data, wl_pointer);
	}
}

void WaylandThread::_wl_pointer_on_leave(void *data, struct wl_pointer *wl_pointer, uint32_t serial, struct wl_surface *surface) {
	// NOTE: `surface` will probably be null when the surface is destroyed.
	// See: https://gitlab.freedesktop.org/wayland/wayland/-/issues/366
	// See: https://gitlab.freedesktop.org/wayland/wayland/-/issues/465

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	if (pd.pointed_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		// We're probably on a decoration or some other third-party thing.
		return;
	}

	DisplayServerEnums::WindowID id = pd.pointed_id;

	pd.pointed_id = DisplayServerEnums::INVALID_WINDOW_ID;

	DEBUG_LOG_WAYLAND_THREAD(vformat("Pointer left window %d.", id));

	if (wl_pointer_get_version(wl_pointer) < WL_POINTER_FRAME_SINCE_VERSION) {
		_wl_pointer_on_frame(data, wl_pointer);
	}
}

void WaylandThread::_wl_pointer_on_motion(void *data, struct wl_pointer *wl_pointer, uint32_t time, wl_fixed_t surface_x, wl_fixed_t surface_y) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	pd.position.x = wl_fixed_to_double(surface_x);
	pd.position.y = wl_fixed_to_double(surface_y);

	pd.motion_time = time;

	if (wl_pointer_get_version(wl_pointer) < WL_POINTER_FRAME_SINCE_VERSION) {
		_wl_pointer_on_frame(data, wl_pointer);
	}
}

void WaylandThread::_wl_pointer_on_button(void *data, struct wl_pointer *wl_pointer, uint32_t serial, uint32_t time, uint32_t button, uint32_t state) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	MouseButton button_pressed = MouseButton::NONE;

	switch (button) {
		case BTN_LEFT:
			button_pressed = MouseButton::LEFT;
			break;

		case BTN_RIGHT:
			button_pressed = MouseButton::RIGHT;
			break;

		case BTN_MIDDLE:
			button_pressed = MouseButton::MIDDLE;
			break;

		case BTN_SIDE:
			button_pressed = MouseButton::MB_XBUTTON1;
			break;

		case BTN_EXTRA:
			button_pressed = MouseButton::MB_XBUTTON2;
			break;

		default: {
		}
	}

	MouseButtonMask mask = mouse_button_to_mask(button_pressed);

	if (state & WL_POINTER_BUTTON_STATE_PRESSED) {
		pd.pressed_button_mask.set_flag(mask);
		pd.last_button_pressed = button_pressed;
		pd.double_click_begun = true;
	} else {
		pd.pressed_button_mask.clear_flag(mask);
	}

	pd.button_time = time;
	pd.button_serial = serial;

	if (wl_pointer_get_version(wl_pointer) < WL_POINTER_FRAME_SINCE_VERSION) {
		_wl_pointer_on_frame(data, wl_pointer);
	}
}

void WaylandThread::_wl_pointer_on_axis(void *data, struct wl_pointer *wl_pointer, uint32_t time, uint32_t axis, wl_fixed_t value) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	switch (axis) {
		case WL_POINTER_AXIS_VERTICAL_SCROLL: {
			pd.scroll_vector.y = wl_fixed_to_double(value);
		} break;

		case WL_POINTER_AXIS_HORIZONTAL_SCROLL: {
			pd.scroll_vector.x = wl_fixed_to_double(value);
		} break;
	}

	pd.button_time = time;

	if (wl_pointer_get_version(wl_pointer) < WL_POINTER_FRAME_SINCE_VERSION) {
		_wl_pointer_on_frame(data, wl_pointer);
	}
}

void WaylandThread::_wl_pointer_on_frame(void *data, struct wl_pointer *wl_pointer) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	PointerData &old_pd = ss->pointer_data;
	PointerData &pd = ss->pointer_data_buffer;

	bool hover_changed = false;

	WindowState *ws = nullptr;

	if (pd.pointed_id != old_pd.pointed_id) {
		if (old_pd.pointed_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			// We left a window. Let's release all buttons to not confuse it.
			pd.pressed_button_mask.clear();
		}

		hover_changed = true;

		// According to the spec, compositors SHOULD emit both leave and enter events
		// in one frame. Given that the frame event groups logically related events,
		// it makes sense that all other events outside `enter` are related to the OLD
		// surface. Additionally, some compositors (e.g. sway) emit other events
		// alongside a leave event in one single frame, further confirming this
		// behavior.
		if (wayland_thread->window_exists(old_pd.pointed_id)) {
			ws = wayland_thread->window_get_state(old_pd.pointed_id);
			if (ws == nullptr) {
				// Not ERR_FAIL_* as we still want to fall through.
				ERR_PRINT("Invalid window userdata.");
			}
		}
	}

	if (ws == nullptr && wayland_thread->window_exists(pd.pointed_id)) {
		ws = wayland_thread->window_get_state(pd.pointed_id);
		if (ws == nullptr) {
			// Not ERR_FAIL_* as we still want to fall through.
			ERR_PRINT("Invalid window userdata.");
		}
	}

	if (ws != nullptr) {
		if (hover_changed && pd.pointed_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			// We update the constraint only on enter.

			wayland_thread->seat_state_unlock_pointer(ss);
			if (wayland_thread->pointer_constraint == PointerConstraint::LOCKED) {
				wayland_thread->seat_state_lock_pointer(ss, ws->wl_surface);
				// Godot always expects a centered pointer when locked.
				wayland_thread->seat_state_set_hint(ss, ws->rect.size.x / 2, ws->rect.size.y / 2);
			} else if (wayland_thread->pointer_constraint == PointerConstraint::CONFINED) {
				wayland_thread->seat_state_confine_pointer(ss, ws->wl_surface);
			}
		}

		double scale = window_state_get_scale_factor(ws);

		wayland_thread->_set_current_seat(ss->wl_seat);

		if (old_pd.motion_time != pd.motion_time || old_pd.relative_motion_time != pd.relative_motion_time) {
			Ref<InputEventMouseMotion> mm;
			mm.instantiate();

			// Set all pressed modifiers.
			mm->set_shift_pressed(ss->shift_pressed);
			mm->set_ctrl_pressed(ss->ctrl_pressed);
			mm->set_alt_pressed(ss->alt_pressed);
			mm->set_meta_pressed(ss->meta_pressed);

			mm->set_window_id(ws->id);

			mm->set_button_mask(pd.pressed_button_mask);

			mm->set_position(pd.position * scale);
			mm->set_global_position(pd.position * scale);

			Vector2 pos_delta = (pd.position - old_pd.position) * scale;

			if (old_pd.relative_motion_time != pd.relative_motion_time) {
				uint32_t time_delta = pd.relative_motion_time - old_pd.relative_motion_time;

				mm->set_relative(pd.relative_motion * scale);
				mm->set_velocity((Vector2)pos_delta / time_delta);
			} else {
				// The spec includes the possibility of having motion events without an
				// associated relative motion event. If that's the case, fallback to a
				// simple delta of the position. The captured mouse won't report the
				// relative speed anymore though.
				uint32_t time_delta = pd.motion_time - old_pd.motion_time;

				mm->set_relative(pos_delta);
				mm->set_velocity((Vector2)pos_delta / time_delta);
			}
			mm->set_relative_screen_position(mm->get_relative());
			mm->set_screen_velocity(mm->get_velocity());

			Ref<InputEventMessage> msg;
			msg.instantiate();

			msg->event = mm;

			wayland_thread->push_message(msg);
		}

		if (pd.discrete_scroll_vector_120 - old_pd.discrete_scroll_vector_120 != Vector2i()) {
			// This is a discrete scroll (eg. from a scroll wheel), so we'll just emit
			// scroll wheel buttons.
			if (pd.scroll_vector.y != 0) {
				MouseButton button = pd.scroll_vector.y > 0 ? MouseButton::WHEEL_DOWN : MouseButton::WHEEL_UP;
				pd.pressed_button_mask.set_flag(mouse_button_to_mask(button));
			}

			if (pd.scroll_vector.x != 0) {
				MouseButton button = pd.scroll_vector.x > 0 ? MouseButton::WHEEL_RIGHT : MouseButton::WHEEL_LEFT;
				pd.pressed_button_mask.set_flag(mouse_button_to_mask(button));
			}
		} else {
			if (pd.scroll_vector - old_pd.scroll_vector != Vector2()) {
				// This is a continuous scroll, so we'll emit a pan gesture.
				Ref<InputEventPanGesture> pg;
				pg.instantiate();

				// Set all pressed modifiers.
				pg->set_shift_pressed(ss->shift_pressed);
				pg->set_ctrl_pressed(ss->ctrl_pressed);
				pg->set_alt_pressed(ss->alt_pressed);
				pg->set_meta_pressed(ss->meta_pressed);

				pg->set_position(pd.position * scale);

				pg->set_window_id(ws->id);

				pg->set_delta(pd.scroll_vector);

				Ref<InputEventMessage> msg;
				msg.instantiate();

				msg->event = pg;

				wayland_thread->push_message(msg);
			}
		}

		if (old_pd.pressed_button_mask != pd.pressed_button_mask) {
			BitField<MouseButtonMask> pressed_mask_delta = old_pd.pressed_button_mask.get_different(pd.pressed_button_mask);

			const MouseButton buttons_to_test[] = {
				MouseButton::LEFT,
				MouseButton::MIDDLE,
				MouseButton::RIGHT,
				MouseButton::WHEEL_UP,
				MouseButton::WHEEL_DOWN,
				MouseButton::WHEEL_LEFT,
				MouseButton::WHEEL_RIGHT,
				MouseButton::MB_XBUTTON1,
				MouseButton::MB_XBUTTON2,
			};

			for (MouseButton test_button : buttons_to_test) {
				MouseButtonMask test_button_mask = mouse_button_to_mask(test_button);
				if (pressed_mask_delta.has_flag(test_button_mask)) {
					Ref<InputEventMouseButton> mb;
					mb.instantiate();

					// Set all pressed modifiers.
					mb->set_shift_pressed(ss->shift_pressed);
					mb->set_ctrl_pressed(ss->ctrl_pressed);
					mb->set_alt_pressed(ss->alt_pressed);
					mb->set_meta_pressed(ss->meta_pressed);

					mb->set_window_id(ws->id);
					mb->set_position(pd.position * scale);
					mb->set_global_position(pd.position * scale);

					if (test_button == MouseButton::WHEEL_UP || test_button == MouseButton::WHEEL_DOWN) {
						// If this is a discrete scroll, specify how many "clicks" it did for this
						// pointer frame.
						mb->set_factor(Math::abs(pd.discrete_scroll_vector_120.y / (float)120));
					}

					if (test_button == MouseButton::WHEEL_RIGHT || test_button == MouseButton::WHEEL_LEFT) {
						// If this is a discrete scroll, specify how many "clicks" it did for this
						// pointer frame.
						mb->set_factor(Math::abs(pd.discrete_scroll_vector_120.x / (float)120));
					}

					mb->set_button_mask(pd.pressed_button_mask);

					mb->set_button_index(test_button);
					mb->set_pressed(pd.pressed_button_mask.has_flag(test_button_mask));

					// We have to set the last position pressed here as we can't take for
					// granted what the individual events might have seen due to them not having
					// a guaranteed order.
					if (mb->is_pressed()) {
						pd.last_pressed_position = pd.position;
					}

					if (old_pd.double_click_begun && mb->is_pressed() && pd.last_button_pressed == old_pd.last_button_pressed && (pd.button_time - old_pd.button_time) < 400 && Vector2(old_pd.last_pressed_position * scale).distance_to(Vector2(pd.last_pressed_position * scale)) < 5) {
						pd.double_click_begun = false;
						mb->set_double_click(true);
					}

					Ref<InputEventMessage> msg;
					msg.instantiate();

					msg->event = mb;

					wayland_thread->push_message(msg);

					// Send an event resetting immediately the wheel key.
					// Wayland specification defines axis_stop events as optional and says to
					// treat all axis events as unterminated. As such, we have to manually do
					// it ourselves.
					if (test_button == MouseButton::WHEEL_UP || test_button == MouseButton::WHEEL_DOWN || test_button == MouseButton::WHEEL_LEFT || test_button == MouseButton::WHEEL_RIGHT) {
						// FIXME: This is ugly, I can't find a clean way to clone an InputEvent.
						// This works for now, despite being horrible.
						Ref<InputEventMouseButton> wh_up;
						wh_up.instantiate();

						wh_up->set_window_id(ws->id);
						wh_up->set_position(pd.position * scale);
						wh_up->set_global_position(pd.position * scale);

						// We have to unset the button to avoid it getting stuck.
						pd.pressed_button_mask.clear_flag(test_button_mask);
						wh_up->set_button_mask(pd.pressed_button_mask);

						wh_up->set_button_index(test_button);
						wh_up->set_pressed(false);

						Ref<InputEventMessage> msg_up;
						msg_up.instantiate();
						msg_up->event = wh_up;
						wayland_thread->push_message(msg_up);
					}
				}
			}
		}
	}

	pd.scroll_vector = Vector2();
	pd.discrete_scroll_vector_120 = Vector2i();

	// Update the data all getters read. Wayland's specification requires us to do
	// this, since all pointer actions are sent in individual events.
	old_pd = pd;

	if (hover_changed) {
		wayland_thread->_window_hover();
	}
}

void WaylandThread::_wl_pointer_on_axis_source(void *data, struct wl_pointer *wl_pointer, uint32_t axis_source) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->pointer_data_buffer.scroll_type = axis_source;
}

void WaylandThread::_wl_pointer_on_axis_stop(void *data, struct wl_pointer *wl_pointer, uint32_t time, uint32_t axis) {
}

// NOTE: This event is deprecated since version 8 and superseded by
// `wl_pointer::axis_value120`. This thus converts the data to its
// fraction-of-120 format.
void WaylandThread::_wl_pointer_on_axis_discrete(void *data, struct wl_pointer *wl_pointer, uint32_t axis, int32_t discrete) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	// NOTE: We can allow ourselves to not accumulate this data (and thus just
	// assign it) as the spec guarantees only one event per axis type.

	if (axis == WL_POINTER_AXIS_VERTICAL_SCROLL) {
		pd.discrete_scroll_vector_120.y = discrete * 120;
	}

	if (axis == WL_POINTER_AXIS_HORIZONTAL_SCROLL) {
		pd.discrete_scroll_vector_120.x = discrete * 120;
	}
}

// Supersedes `wl_pointer::axis_discrete` Since version 8.
void WaylandThread::_wl_pointer_on_axis_value120(void *data, struct wl_pointer *wl_pointer, uint32_t axis, int32_t value120) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	if (axis == WL_POINTER_AXIS_VERTICAL_SCROLL) {
		pd.discrete_scroll_vector_120.y += value120;
	}

	if (axis == WL_POINTER_AXIS_HORIZONTAL_SCROLL) {
		pd.discrete_scroll_vector_120.x += value120;
	}
}

// TODO: Add support to this event.
void WaylandThread::_wl_pointer_on_axis_relative_direction(void *data, struct wl_pointer *wl_pointer, uint32_t axis, uint32_t direction) {
}

void WaylandThread::_wl_keyboard_on_keymap(void *data, struct wl_keyboard *wl_keyboard, uint32_t format, int32_t fd, uint32_t size) {
	ERR_FAIL_COND_MSG(format != WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, "Unsupported keymap format announced from the Wayland compositor.");

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (ss->keymap_buffer) {
		// We have already a mapped buffer, so we unmap it. There's no need to reset
		// its pointer or size, as we're gonna set them below.
		munmap((void *)ss->keymap_buffer, ss->keymap_buffer_size);
		ss->keymap_buffer = nullptr;
	}

	ss->keymap_buffer = (const char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
	ss->keymap_buffer_size = size;

	xkb_keymap_unref(ss->xkb_keymap);
	ss->xkb_keymap = xkb_keymap_new_from_string(ss->xkb_context, ss->keymap_buffer,
			XKB_KEYMAP_FORMAT_TEXT_V1, XKB_KEYMAP_COMPILE_NO_FLAGS);

	xkb_state_unref(ss->xkb_state);
	ss->xkb_state = xkb_state_new(ss->xkb_keymap);

	xkb_compose_table_unref(ss->xkb_compose_table);
	const char *locale = getenv("LC_ALL");
	if (!locale || !*locale) {
		locale = getenv("LC_CTYPE");
	}
	if (!locale || !*locale) {
		locale = getenv("LANG");
	}
	if (!locale || !*locale) {
		locale = "C";
	}
	ss->xkb_compose_table = xkb_compose_table_new_from_locale(ss->xkb_context, locale, XKB_COMPOSE_COMPILE_NO_FLAGS);

	xkb_compose_state_unref(ss->xkb_compose_state);
	if (ss->xkb_compose_table) {
		ss->xkb_compose_state = xkb_compose_state_new(ss->xkb_compose_table, XKB_COMPOSE_STATE_NO_FLAGS);
	} else {
		ss->xkb_compose_state = nullptr;
	}

	xkb_state_update_mask(ss->xkb_state, ss->mods_depressed, ss->mods_latched, ss->mods_locked, 0, 0, ss->current_layout_index);
}

void WaylandThread::_wl_keyboard_on_enter(void *data, struct wl_keyboard *wl_keyboard, uint32_t serial, struct wl_surface *surface, struct wl_array *keys) {
	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	ss->focused_id = ws->id;

	wayland_thread->_set_current_seat(ss->wl_seat);

	Ref<WindowEventMessage> msg;
	msg.instantiate();
	msg->id = ws->id;
	msg->event = DisplayServerEnums::WINDOW_EVENT_FOCUS_IN;
	wayland_thread->push_message(msg);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Keyboard focused window %d.", ws->id));
}

void WaylandThread::_wl_keyboard_on_leave(void *data, struct wl_keyboard *wl_keyboard, uint32_t serial, struct wl_surface *surface) {
	// NOTE: `surface` will probably be null when the surface is destroyed.
	// See: https://gitlab.freedesktop.org/wayland/wayland/-/issues/366
	// See: https://gitlab.freedesktop.org/wayland/wayland/-/issues/465

	if (surface && !wl_proxy_is_godot((struct wl_proxy *)surface)) {
		return;
	}

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	ss->repeating_keycode = XKB_KEYCODE_INVALID;

	if (ss->focused_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		// We're probably on a decoration or some other third-party thing.
		return;
	}

	WindowState *ws = wayland_thread->window_get_state(ss->focused_id);
	ERR_FAIL_NULL(ws);

	ss->focused_id = DisplayServerEnums::INVALID_WINDOW_ID;

	Ref<WindowEventMessage> msg;
	msg.instantiate();
	msg->id = ws->id;
	msg->event = DisplayServerEnums::WINDOW_EVENT_FOCUS_OUT;
	wayland_thread->push_message(msg);

	ss->shift_pressed = false;
	ss->ctrl_pressed = false;
	ss->alt_pressed = false;
	ss->meta_pressed = false;

	if (ss->xkb_state != nullptr) {
		xkb_state_update_mask(ss->xkb_state, 0, 0, 0, 0, 0, 0);
	}

	DEBUG_LOG_WAYLAND_THREAD(vformat("Keyboard unfocused window %d.", ws->id));
}

void WaylandThread::_wl_keyboard_on_key(void *data, struct wl_keyboard *wl_keyboard, uint32_t serial, uint32_t time, uint32_t key, uint32_t state) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (ss->focused_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	// We have to add 8 to the scancode to get an XKB-compatible keycode.
	xkb_keycode_t xkb_keycode = key + 8;

	bool pressed = state & WL_KEYBOARD_KEY_STATE_PRESSED;

	if (pressed) {
		if (xkb_keymap_key_repeats(ss->xkb_keymap, xkb_keycode)) {
			ss->last_repeat_start_msec = OS::get_singleton()->get_ticks_msec();
			ss->repeating_keycode = xkb_keycode;
		}

		ss->last_key_pressed_serial = serial;
	} else if (ss->repeating_keycode == xkb_keycode) {
		ss->repeating_keycode = XKB_KEYCODE_INVALID;
	}

	_seat_state_handle_xkb_keycode(ss, xkb_keycode, pressed);
}

void WaylandThread::_wl_keyboard_on_modifiers(void *data, struct wl_keyboard *wl_keyboard, uint32_t serial, uint32_t mods_depressed, uint32_t mods_latched, uint32_t mods_locked, uint32_t group) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->mods_depressed = mods_depressed;
	ss->mods_latched = mods_latched;
	ss->mods_locked = mods_locked;
	ss->current_layout_index = group;

	if (ss->xkb_state == nullptr) {
		return;
	}

	xkb_state_update_mask(ss->xkb_state, mods_depressed, mods_latched, mods_locked, 0, 0, group);

	ss->shift_pressed = xkb_state_mod_name_is_active(ss->xkb_state, XKB_MOD_NAME_SHIFT, XKB_STATE_MODS_EFFECTIVE);
	ss->ctrl_pressed = xkb_state_mod_name_is_active(ss->xkb_state, XKB_MOD_NAME_CTRL, XKB_STATE_MODS_EFFECTIVE);
	ss->alt_pressed = xkb_state_mod_name_is_active(ss->xkb_state, XKB_MOD_NAME_ALT, XKB_STATE_MODS_EFFECTIVE);
	ss->meta_pressed = xkb_state_mod_name_is_active(ss->xkb_state, XKB_MOD_NAME_LOGO, XKB_STATE_MODS_EFFECTIVE);
}

void WaylandThread::_wl_keyboard_on_repeat_info(void *data, struct wl_keyboard *wl_keyboard, int32_t rate, int32_t delay) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->repeat_key_delay_msec = rate ? 1000 / rate : 0;
	ss->repeat_start_delay_msec = delay;
}

void WaylandThread::_wl_touch_on_down(void *data, struct wl_touch *wl_touch, uint32_t serial, uint32_t time, struct wl_surface *surface, int32_t id, wl_fixed_t x, wl_fixed_t y) {
	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->last_touch_id = id;

	TouchPoint &tp = ss->touch_points_buffer[id];

	tp.down_time = time;

	tp.touched_id = ws->id;

	tp.position.x = wl_fixed_to_double(x);
	tp.position.y = wl_fixed_to_double(y);
}

void WaylandThread::_wl_touch_on_up(void *data, struct wl_touch *wl_touch, uint32_t serial, uint32_t time, int32_t id) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (!ss->touch_points_buffer.has(id)) {
		return;
	}

	TouchPoint &tp = ss->touch_points_buffer[id];

	tp.touched_id = DisplayServerEnums::INVALID_WINDOW_ID;
	ss->touch_points_buffer.erase(id);

	// Some compositors (e.g. mutter) do not send a frame event after "up" events.
	// AFAICT, this is an acceptable interpretation of the protocol ("No further
	// events will be sent for this touch point[...]"). Let's just emulate it here.
	_wl_touch_on_frame(data, wl_touch);
}

void WaylandThread::_wl_touch_on_motion(void *data, struct wl_touch *wl_touch, uint32_t time, int32_t id, wl_fixed_t x, wl_fixed_t y) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->last_touch_id = id;

	TouchPoint &tp = ss->touch_points_buffer[id];

	tp.motion_time = time;

	tp.position.x = wl_fixed_to_double(x);
	tp.position.y = wl_fixed_to_double(y);
}

void WaylandThread::_wl_touch_on_frame(void *data, struct wl_touch *wl_touch) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	bool hover_changed = false;

	// Release handling.
	for (KeyValue<int32_t, TouchPoint> &pair : ss->touch_points) {
		int32_t id = pair.key;
		TouchPoint &tp = pair.value;

		WindowState *ws = wayland_thread->window_get_state(tp.touched_id);
		if (tp.touched_id == DisplayServerEnums::INVALID_WINDOW_ID || ws == nullptr) {
			continue;
		}

		double scale = window_state_get_scale_factor(ws);

		if (!ss->touch_points_buffer.has(id)) {
			hover_changed = true;

			Ref<InputEventScreenTouch> st;
			st.instantiate();
			st->set_index(id);
			st->set_position(tp.position * scale);
			st->set_window_id(tp.touched_id);
			st->set_pressed(false);

			Ref<InputEventMessage> iev_msg;
			iev_msg.instantiate();
			iev_msg->event = st;

			wayland_thread->push_message(iev_msg);
		}
	}

	for (KeyValue<int32_t, TouchPoint> &pair : ss->touch_points_buffer) {
		int32_t id = pair.key;
		TouchPoint &tp = pair.value;

		WindowState *ws = wayland_thread->window_get_state(tp.touched_id);
		if (tp.touched_id == DisplayServerEnums::INVALID_WINDOW_ID || ws == nullptr) {
			continue;
		}

		double scale = window_state_get_scale_factor(ws);

		// Press handling.
		if (!ss->touch_points.has(id)) {
			hover_changed = true;

			Ref<InputEventScreenTouch> st;
			st.instantiate();
			st->set_index(id);
			st->set_position(tp.position * scale);
			st->set_window_id(tp.touched_id);
			st->set_pressed(true);

			Ref<InputEventMessage> iev_msg;
			iev_msg.instantiate();
			iev_msg->event = st;

			wayland_thread->push_message(iev_msg);

			continue;
		}

		TouchPoint &tp_old = ss->touch_points[id];

		if (tp.touched_id == DisplayServerEnums::INVALID_WINDOW_ID) {
			ws = wayland_thread->window_get_state(tp.touched_id);
		}

		if (wayland_thread->window_get_state(tp.touched_id) == nullptr) {
			continue;
		}

		if (tp.position != tp_old.position) {
			Ref<InputEventScreenDrag> sd;
			sd.instantiate();
			sd->set_index(id);
			sd->set_window_id(tp.touched_id);
			sd->set_position(tp.position * scale);
			sd->set_relative((tp.position - tp_old.position) * scale);
			sd->set_relative_screen_position(sd->get_relative());

			Ref<InputEventMessage> iev_msg;
			iev_msg.instantiate();
			iev_msg->event = sd;

			wayland_thread->push_message(iev_msg);
		}
	}

	ss->touch_points = ss->touch_points_buffer;

	if (hover_changed) {
		wayland_thread->_window_hover();
	}
}

// NOTE: Per the spec, a frame event is not required after this event, so let's
// assume that it's not going to happen.
void WaylandThread::_wl_touch_on_cancel(void *data, struct wl_touch *wl_touch) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	for (KeyValue<int32_t, TouchPoint> &pair : ss->touch_points_buffer) {
		int32_t id = pair.key;
		TouchPoint &tp = pair.value;

		WindowState *ws = wayland_thread->window_get_state(tp.touched_id);
		double scale = window_state_get_scale_factor(ws);

		Ref<InputEventScreenTouch> st;
		st.instantiate();
		st->set_index(id);
		st->set_position(tp.position * scale);
		st->set_window_id(tp.touched_id);
		st->set_pressed(false);
		st->set_canceled(true);

		Ref<InputEventMessage> cancel_msg;
		cancel_msg.instantiate();
		cancel_msg->event = st;

		wayland_thread->push_message(cancel_msg);

		wayland_thread->_window_hover(DisplayServerEnums::INVALID_WINDOW_ID);
	}

	ss->touch_points_buffer.clear();
	ss->touch_points.clear();
}

void WaylandThread::_wl_touch_on_shape(void *data, struct wl_touch *wl_touch, int32_t id, wl_fixed_t major, wl_fixed_t minor) {
}

void WaylandThread::_wl_touch_on_orientation(void *data, struct wl_touch *wl_touch, int32_t id, wl_fixed_t orientation) {
}

// NOTE: Don't forget to `memfree` the offer's state.
void WaylandThread::_wl_data_device_on_data_offer(void *data, struct wl_data_device *wl_data_device, struct wl_data_offer *id) {
	wl_proxy_tag_godot((struct wl_proxy *)id);
	wl_data_offer_add_listener(id, &wl_data_offer_listener, memnew(OfferState));
}

void WaylandThread::_wl_data_device_on_enter(void *data, struct wl_data_device *wl_data_device, uint32_t serial, struct wl_surface *surface, wl_fixed_t x, wl_fixed_t y, struct wl_data_offer *id) {
	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->dnd_id = ws->id;

	ss->dnd_enter_serial = serial;
	ss->wl_data_offer_dnd = id;

	// Godot only supports DnD file copying for now.
	wl_data_offer_accept(id, serial, "text/uri-list");
	wl_data_offer_set_actions(id, WL_DATA_DEVICE_MANAGER_DND_ACTION_COPY, WL_DATA_DEVICE_MANAGER_DND_ACTION_COPY);
}

void WaylandThread::_wl_data_device_on_leave(void *data, struct wl_data_device *wl_data_device) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (ss->wl_data_offer_dnd) {
		memdelete(wl_data_offer_get_offer_state(ss->wl_data_offer_dnd));
		wl_data_offer_destroy(ss->wl_data_offer_dnd);
		ss->wl_data_offer_dnd = nullptr;
		ss->dnd_id = DisplayServerEnums::INVALID_WINDOW_ID;
	}
}

void WaylandThread::_wl_data_device_on_motion(void *data, struct wl_data_device *wl_data_device, uint32_t time, wl_fixed_t x, wl_fixed_t y) {
}

void WaylandThread::_wl_data_device_on_drop(void *data, struct wl_data_device *wl_data_device) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	OfferState *os = wl_data_offer_get_offer_state(ss->wl_data_offer_dnd);
	ERR_FAIL_NULL(os);

	if (os) {
		Ref<DropFilesEventMessage> msg;
		msg.instantiate();
		msg->id = ss->dnd_id;

		Vector<uint8_t> list_data = _wl_data_offer_read(wayland_thread->wl_display, "text/uri-list", ss->wl_data_offer_dnd);

		msg->files = String::utf8((const char *)list_data.ptr(), list_data.size()).split("\r\n", false);
		for (int i = 0; i < msg->files.size(); i++) {
			msg->files.write[i] = msg->files[i].replace("file://", "").uri_file_decode();
		}

		wayland_thread->push_message(msg);

		wl_data_offer_finish(ss->wl_data_offer_dnd);
	}

	memdelete(wl_data_offer_get_offer_state(ss->wl_data_offer_dnd));
	wl_data_offer_destroy(ss->wl_data_offer_dnd);
	ss->wl_data_offer_dnd = nullptr;
	ss->dnd_id = DisplayServerEnums::INVALID_WINDOW_ID;
}

void WaylandThread::_wl_data_device_on_selection(void *data, struct wl_data_device *wl_data_device, struct wl_data_offer *id) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (ss->wl_data_offer_selection) {
		memdelete(wl_data_offer_get_offer_state(ss->wl_data_offer_selection));
		wl_data_offer_destroy(ss->wl_data_offer_selection);
	}

	ss->wl_data_offer_selection = id;
}

void WaylandThread::_wl_data_offer_on_offer(void *data, struct wl_data_offer *wl_data_offer, const char *mime_type) {
	OfferState *os = (OfferState *)data;
	ERR_FAIL_NULL(os);

	if (os) {
		os->mime_types.insert(String::utf8(mime_type));
	}
}

void WaylandThread::_wl_data_offer_on_source_actions(void *data, struct wl_data_offer *wl_data_offer, uint32_t source_actions) {
}

void WaylandThread::_wl_data_offer_on_action(void *data, struct wl_data_offer *wl_data_offer, uint32_t dnd_action) {
}

void WaylandThread::_wl_data_source_on_target(void *data, struct wl_data_source *wl_data_source, const char *mime_type) {
}

void WaylandThread::_wl_data_source_on_send(void *data, struct wl_data_source *wl_data_source, const char *mime_type, int32_t fd) {
	SeatState *ss = (SeatState *)data;
	if (ss == nullptr) {
		ERR_PRINT("Seat state not set.");
		close(fd);
		return;
	}

	if (wl_data_source == ss->wl_data_source_selection) {
		DEBUG_LOG_WAYLAND_THREAD("Clipboard: requested selection.");
		_clipboard_send(ss->selection_data, mime_type, fd, ss->selection_data_is_image);
	}

	close(fd);
}

void WaylandThread::_wl_data_source_on_cancelled(void *data, struct wl_data_source *wl_data_source) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	wl_data_source_destroy(wl_data_source);

	if (wl_data_source == ss->wl_data_source_selection) {
		ss->wl_data_source_selection = nullptr;
		ss->selection_data.clear();
		ss->selection_data_is_image = false;

		DEBUG_LOG_WAYLAND_THREAD("Clipboard: selection set by another program.");
		return;
	}
}

void WaylandThread::_wl_data_source_on_dnd_drop_performed(void *data, struct wl_data_source *wl_data_source) {
}

void WaylandThread::_wl_data_source_on_dnd_finished(void *data, struct wl_data_source *wl_data_source) {
}

void WaylandThread::_wl_data_source_on_action(void *data, struct wl_data_source *wl_data_source, uint32_t dnd_action) {
}

void WaylandThread::_zwp_locked_pointer_v1_on_locked(void *data, struct zwp_locked_pointer_v1 *zwp_locked_pointer_v1) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->pointer_locked = true;

	// Maybe by the time we lock the legacy constraint warp has already been
	// committed. Let's give it a shot.
	if (ss->constraint_warp_committed) {
		PointerConstraint old_constraint = ss->wayland_thread->pointer_constraint;
		ss->wayland_thread->pointer_set_constraint(PointerConstraint::NONE);
		ss->wayland_thread->pointer_set_constraint(old_constraint);

		ss->pointer_locked = false;
		ss->constraint_warping = false;
		ss->constraint_warp_committed = false;
	}
}

void WaylandThread::_zwp_locked_pointer_v1_on_unlocked(void *data, struct zwp_locked_pointer_v1 *zwp_locked_pointer_v1) {
}

void WaylandThread::_wp_color_manager_on_supported_intent(void *data, struct wp_color_manager_v1 *wp_color_manager_v1, uint32_t render_intent) {
	ColorManagementState *cms = (ColorManagementState *)data;
	ERR_FAIL_NULL(cms);

	cms->supported_render_intents |= 1 << render_intent;
}

void WaylandThread::_wp_color_manager_on_supported_feature(void *data, struct wp_color_manager_v1 *wp_color_manager_v1, uint32_t feature) {
	ColorManagementState *cms = (ColorManagementState *)data;
	ERR_FAIL_NULL(cms);

	cms->supported_render_feature |= 1 << feature;
}

void WaylandThread::_wp_color_manager_on_supported_tf_named(void *data, struct wp_color_manager_v1 *wp_color_manager_v1, uint32_t tf) {
	ColorManagementState *cms = (ColorManagementState *)data;
	ERR_FAIL_NULL(cms);

	cms->supported_transfer_function |= 1 << tf;
}

void WaylandThread::_wp_color_manager_on_supported_primaries_named(void *data, struct wp_color_manager_v1 *wp_color_manager_v1, uint32_t primaries) {
	ColorManagementState *cms = (ColorManagementState *)data;
	ERR_FAIL_NULL(cms);

	cms->supported_primaries |= 1 << primaries;
}

void WaylandThread::_wp_color_manager_on_done(void *data, struct wp_color_manager_v1 *wp_color_manager_v1) {
	ColorManagementState *cms = (ColorManagementState *)data;
	ERR_FAIL_NULL(cms);

	// We require parametric profiles until we can support reading ICC files.
	if ((cms->supported_render_feature & (1 << WP_COLOR_MANAGER_V1_FEATURE_PARAMETRIC)) == 0) {
		return;
	}

	// We require the compositor to support extended linear sRGB.
	// sRGB primaries support is assumed.
	cms->supports_hdr = cms->supported_transfer_function & (1 << WP_COLOR_MANAGER_V1_TRANSFER_FUNCTION_EXT_LINEAR);
}

void WaylandThread::_wp_color_management_surface_feedback_on_preferred_changed(void *data, struct wp_color_management_surface_feedback_v1 *wp_color_management_surface_feedback_v1, uint32_t identity) {
	_wp_color_management_surface_feedback_on_preferred_changed2(data, wp_color_management_surface_feedback_v1, 0, identity);
}

void WaylandThread::_wp_color_management_surface_feedback_on_preferred_changed2(void *data, struct wp_color_management_surface_feedback_v1 *wp_color_management_surface_feedback_v1, uint32_t identity_high, uint32_t identity_low) {
	struct wp_image_description_v1 *image_description = wp_color_management_surface_feedback_v1_get_preferred_parametric(wp_color_management_surface_feedback_v1);

	wp_image_description_v1_add_listener(image_description, &wp_image_description_listener, data);
}

void WaylandThread::_wp_image_description_on_failed(void *data, struct wp_image_description_v1 *image_descrptor, uint32_t cause, const char *msg) {
	WARN_PRINT(msg);
}

void WaylandThread::_wp_image_description_on_ready(void *data, struct wp_image_description_v1 *image_descriptor, uint32_t identity) {
	_wp_image_description_on_ready2(data, image_descriptor, 0, identity);
}

void WaylandThread::_wp_image_description_on_ready2(void *data, struct wp_image_description_v1 *image_descriptor, uint32_t identity_high, uint32_t identity_low) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	struct wp_image_description_info_v1 *image_info = wp_image_description_v1_get_information(image_descriptor);
	if (image_info != nullptr) {
		// The wp_image_description_info_v1 listener takes ownership of this msg.
		// We need to add a virtual reference so this msg is not freed when we leave the scope.
		Ref<ColorProfileMessage> msg = memnew(ColorProfileMessage);
		msg->reference();
		msg->id = ws->id;
		msg->wayland_thread = ws->wayland_thread;

		wp_image_description_info_v1_add_listener(image_info, &wp_image_description_info_listener, msg.ptr());
		wp_image_description_v1_destroy(image_descriptor);
	}
}

void WaylandThread::_wp_image_description_info_on_done(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1) {
	wp_image_description_info_v1_destroy(wp_image_description_info_v1);

	ERR_FAIL_NULL(data);
	// Now that we have claimed ownership of the msg, remove the virtual reference.
	Ref<ColorProfileMessage> msg = (ColorProfileMessage *)data;
	msg->unreference();

	msg->wayland_thread->push_message(msg);
}

void WaylandThread::_wp_image_description_info_on_icc_file(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, int32_t icc, uint32_t icc_size) {
	::close(icc);
}

void WaylandThread::_wp_image_description_info_on_primaries(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, int32_t r_x, int32_t r_y, int32_t g_x, int32_t g_y, int32_t b_x, int32_t b_y, int32_t w_x, int32_t w_y) {
}

void WaylandThread::_wp_image_description_info_on_primaries_named(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t primaries) {
	ColorProfileMessage *msg = (ColorProfileMessage *)data;
	ERR_FAIL_NULL(msg);

	msg->color_profile.named_primary = primaries;
}

void WaylandThread::_wp_image_description_info_on_tf_power(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t eexp) {
}

void WaylandThread::_wp_image_description_info_on_tf_named(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t tf) {
	ColorProfileMessage *msg = (ColorProfileMessage *)data;
	ERR_FAIL_NULL(msg);

	msg->color_profile.named_transfer_function = tf;
}

void WaylandThread::_wp_image_description_info_on_luminances(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t min_lum, uint32_t max_lum, uint32_t reference_lum) {
	ColorProfileMessage *msg = (ColorProfileMessage *)data;
	ERR_FAIL_NULL(msg);

	msg->color_profile.reference_luminance = reference_lum;
}

void WaylandThread::_wp_image_description_info_on_target_primaries(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, int32_t r_x, int32_t r_y, int32_t g_x, int32_t g_y, int32_t b_x, int32_t b_y, int32_t w_x, int32_t w_y) {
}

void WaylandThread::_wp_image_description_info_on_target_luminance(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t min_lum, uint32_t max_lum) {
	ColorProfileMessage *msg = (ColorProfileMessage *)data;
	ERR_FAIL_NULL(msg);

	// The uint32 is multiplied by 10000 for precision.
	msg->color_profile.target_min_luminance = static_cast<float>(min_lum) / 10000;
	msg->color_profile.target_max_luminance = max_lum;
}

void WaylandThread::_wp_image_description_info_on_target_max_cll(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t max_cll) {
}

void WaylandThread::_wp_image_description_info_on_target_max_fall(void *data, struct wp_image_description_info_v1 *wp_image_description_info_v1, uint32_t max_fall) {
}

void WaylandThread::_wp_fractional_scale_on_preferred_scale(void *data, struct wp_fractional_scale_v1 *wp_fractional_scale_v1, uint32_t scale) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);

	ws->preferred_fractional_scale = (double)scale / 120;

	window_state_update_size(ws, ws->rect.size.width, ws->rect.size.height);
}

void WaylandThread::_wp_relative_pointer_on_relative_motion(void *data, struct zwp_relative_pointer_v1 *wp_relative_pointer, uint32_t uptime_hi, uint32_t uptime_lo, wl_fixed_t dx, wl_fixed_t dy, wl_fixed_t dx_unaccel, wl_fixed_t dy_unaccel) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	PointerData &pd = ss->pointer_data_buffer;

	pd.relative_motion.x = wl_fixed_to_double(dx);
	pd.relative_motion.y = wl_fixed_to_double(dy);

	pd.relative_motion_time = uptime_lo;
}

void WaylandThread::_wp_pointer_gesture_pinch_on_begin(void *data, struct zwp_pointer_gesture_pinch_v1 *wp_pointer_gesture_pinch_v1, uint32_t serial, uint32_t time, struct wl_surface *surface, uint32_t fingers) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (fingers == 2) {
		ss->old_pinch_scale = wl_fixed_from_int(1);
		ss->active_gesture = Gesture::MAGNIFY;
	}
}

void WaylandThread::_wp_pointer_gesture_pinch_on_update(void *data, struct zwp_pointer_gesture_pinch_v1 *wp_pointer_gesture_pinch_v1, uint32_t time, wl_fixed_t dx, wl_fixed_t dy, wl_fixed_t scale, wl_fixed_t rotation) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	// NOTE: From what I can tell, this and all other pointer gestures are separate
	// from the "frame" mechanism of regular pointers. Thus, let's just assume we
	// can read from the "committed" state.
	const PointerData &pd = ss->pointer_data;

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	WindowState *ws = wayland_thread->window_get_state(pd.pointed_id);
	ERR_FAIL_NULL(ws);

	double win_scale = window_state_get_scale_factor(ws);

	if (ss->active_gesture == Gesture::MAGNIFY) {
		Ref<InputEventMagnifyGesture> mg;
		mg.instantiate();

		mg->set_window_id(pd.pointed_id);

		if (ws) {
			mg->set_window_id(ws->id);
		}

		// Set all pressed modifiers.
		mg->set_shift_pressed(ss->shift_pressed);
		mg->set_ctrl_pressed(ss->ctrl_pressed);
		mg->set_alt_pressed(ss->alt_pressed);
		mg->set_meta_pressed(ss->meta_pressed);

		mg->set_position(pd.position * win_scale);

		wl_fixed_t scale_delta = scale - ss->old_pinch_scale;
		mg->set_factor(1 + wl_fixed_to_double(scale_delta));

		Ref<InputEventMessage> magnify_msg;
		magnify_msg.instantiate();
		magnify_msg->event = mg;

		// Since Wayland allows only one gesture at a time and godot instead expects
		// both of them, we'll have to create two separate input events: one for
		// magnification and one for panning.

		Ref<InputEventPanGesture> pg;
		pg.instantiate();

		// Set all pressed modifiers.
		pg->set_shift_pressed(ss->shift_pressed);
		pg->set_ctrl_pressed(ss->ctrl_pressed);
		pg->set_alt_pressed(ss->alt_pressed);
		pg->set_meta_pressed(ss->meta_pressed);

		pg->set_position(pd.position * win_scale);
		pg->set_delta(Vector2(wl_fixed_to_double(dx), wl_fixed_to_double(dy)));

		Ref<InputEventMessage> pan_msg;
		pan_msg.instantiate();
		pan_msg->event = pg;

		wayland_thread->push_message(magnify_msg);
		wayland_thread->push_message(pan_msg);

		ss->old_pinch_scale = scale;
	}
}

void WaylandThread::_wp_pointer_gesture_pinch_on_end(void *data, struct zwp_pointer_gesture_pinch_v1 *wp_pointer_gesture_pinch_v1, uint32_t serial, uint32_t time, int32_t cancelled) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	ss->active_gesture = Gesture::NONE;
}

// NOTE: Don't forget to `memfree` the offer's state.
void WaylandThread::_wp_primary_selection_device_on_data_offer(void *data, struct zwp_primary_selection_device_v1 *wp_primary_selection_device_v1, struct zwp_primary_selection_offer_v1 *offer) {
	wl_proxy_tag_godot((struct wl_proxy *)offer);
	zwp_primary_selection_offer_v1_add_listener(offer, &wp_primary_selection_offer_listener, memnew(OfferState));
}

void WaylandThread::_wp_primary_selection_device_on_selection(void *data, struct zwp_primary_selection_device_v1 *wp_primary_selection_device_v1, struct zwp_primary_selection_offer_v1 *id) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (ss->wp_primary_selection_offer) {
		memfree(wp_primary_selection_offer_get_offer_state(ss->wp_primary_selection_offer));
		zwp_primary_selection_offer_v1_destroy(ss->wp_primary_selection_offer);
	}

	ss->wp_primary_selection_offer = id;
}

void WaylandThread::_wp_primary_selection_offer_on_offer(void *data, struct zwp_primary_selection_offer_v1 *wp_primary_selection_offer_v1, const char *mime_type) {
	OfferState *os = (OfferState *)data;
	ERR_FAIL_NULL(os);

	if (os) {
		os->mime_types.insert(String::utf8(mime_type));
	}
}

void WaylandThread::_wp_primary_selection_source_on_send(void *data, struct zwp_primary_selection_source_v1 *wp_primary_selection_source_v1, const char *mime_type, int32_t fd) {
	SeatState *ss = (SeatState *)data;
	if (ss == nullptr) {
		ERR_PRINT("Seat state not set.");
		close(fd);
		return;
	}

	if (wp_primary_selection_source_v1 == ss->wp_primary_selection_source) {
		DEBUG_LOG_WAYLAND_THREAD("Clipboard: requested primary selection.");
		_clipboard_send(ss->primary_data, mime_type, fd);
	}

	close(fd);
}

void WaylandThread::_wp_primary_selection_source_on_cancelled(void *data, struct zwp_primary_selection_source_v1 *wp_primary_selection_source_v1) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	if (wp_primary_selection_source_v1 == ss->wp_primary_selection_source) {
		zwp_primary_selection_source_v1_destroy(ss->wp_primary_selection_source);
		ss->wp_primary_selection_source = nullptr;

		ss->primary_data.clear();

		DEBUG_LOG_WAYLAND_THREAD("Clipboard: primary selection set by another program.");
		return;
	}
}

void WaylandThread::_wp_tablet_seat_on_tablet_added(void *data, struct zwp_tablet_seat_v2 *wp_tablet_seat_v2, struct zwp_tablet_v2 *id) {
}

void WaylandThread::_wp_tablet_seat_on_tool_added(void *data, struct zwp_tablet_seat_v2 *wp_tablet_seat_v2, struct zwp_tablet_tool_v2 *id) {
	SeatState *ss = (SeatState *)data;
	ERR_FAIL_NULL(ss);

	TabletToolState *state = memnew(TabletToolState);
	state->wl_seat = ss->wl_seat;

	wl_proxy_tag_godot((struct wl_proxy *)id);
	zwp_tablet_tool_v2_add_listener(id, &wp_tablet_tool_listener, state);
	ss->tablet_tools.push_back(id);
}

void WaylandThread::_wp_tablet_seat_on_pad_added(void *data, struct zwp_tablet_seat_v2 *wp_tablet_seat_v2, struct zwp_tablet_pad_v2 *id) {
}

void WaylandThread::_wp_tablet_tool_on_type(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t tool_type) {
	TabletToolState *state = wp_tablet_tool_get_state(wp_tablet_tool_v2);

	if (state && tool_type == ZWP_TABLET_TOOL_V2_TYPE_ERASER) {
		state->is_eraser = true;
	}
}

void WaylandThread::_wp_tablet_tool_on_hardware_serial(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t hardware_serial_hi, uint32_t hardware_serial_lo) {
}

void WaylandThread::_wp_tablet_tool_on_hardware_id_wacom(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t hardware_id_hi, uint32_t hardware_id_lo) {
}

void WaylandThread::_wp_tablet_tool_on_capability(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t capability) {
}

void WaylandThread::_wp_tablet_tool_on_done(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2) {
}

void WaylandThread::_wp_tablet_tool_on_removed(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2) {
	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	if (!ts) {
		return;
	}

	SeatState *ss = wl_seat_get_seat_state(ts->wl_seat);
	if (!ss) {
		return;
	}

	List<struct zwp_tablet_tool_v2 *>::Element *E = ss->tablet_tools.find(wp_tablet_tool_v2);

	if (E && E->get()) {
		struct zwp_tablet_tool_v2 *tool = E->get();
		TabletToolState *state = wp_tablet_tool_get_state(tool);
		memdelete(state);

		zwp_tablet_tool_v2_destroy(tool);
		ss->tablet_tools.erase(E);
	}
}

void WaylandThread::_wp_tablet_tool_on_proximity_in(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t serial, struct zwp_tablet_v2 *tablet, struct wl_surface *surface) {
	// NOTE: Works pretty much like wl_pointer::enter.

	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	ts->data_pending.proximity_serial = serial;
	ts->data_pending.proximal_id = ws->id;
	ts->data_pending.last_proximal_id = ws->id;

	DEBUG_LOG_WAYLAND_THREAD(vformat("Tablet tool entered window %d.", ts->data_pending.proximal_id));
}

void WaylandThread::_wp_tablet_tool_on_proximity_out(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2) {
	// NOTE: Works pretty much like wl_pointer::leave.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	if (ts->data_pending.proximal_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		// We're probably on a decoration or some other third-party thing.
		return;
	}

	DisplayServerEnums::WindowID id = ts->data_pending.proximal_id;

	ts->data_pending.proximal_id = DisplayServerEnums::INVALID_WINDOW_ID;
	ts->data_pending.pressed_button_mask.clear();

	DEBUG_LOG_WAYLAND_THREAD(vformat("Tablet tool left window %d.", id));
}

void WaylandThread::_wp_tablet_tool_on_down(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t serial) {
	// NOTE: Works pretty much like wl_pointer::button but only for a pressed left
	// button.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	TabletToolData &td = ts->data_pending;

	td.pressed_button_mask.set_flag(mouse_button_to_mask(MouseButton::LEFT));
	td.last_button_pressed = MouseButton::LEFT;
	td.double_click_begun = true;

	// The protocol doesn't cover this, but we can use this funky hack to make
	// double clicking work.
	td.button_time = OS::get_singleton()->get_ticks_msec();
}

void WaylandThread::_wp_tablet_tool_on_up(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2) {
	// NOTE: Works pretty much like wl_pointer::button but only for a released left
	// button.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	TabletToolData &td = ts->data_pending;

	td.pressed_button_mask.clear_flag(mouse_button_to_mask(MouseButton::LEFT));

	// The protocol doesn't cover this, but we can use this funky hack to make
	// double clicking work.
	td.button_time = OS::get_singleton()->get_ticks_msec();
}

void WaylandThread::_wp_tablet_tool_on_motion(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, wl_fixed_t x, wl_fixed_t y) {
	// NOTE: Works pretty much like wl_pointer::motion.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	TabletToolData &td = ts->data_pending;

	td.position.x = wl_fixed_to_double(x);
	td.position.y = wl_fixed_to_double(y);
}

void WaylandThread::_wp_tablet_tool_on_pressure(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t pressure) {
	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	ts->data_pending.pressure = pressure;
}

void WaylandThread::_wp_tablet_tool_on_distance(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t distance) {
	// Unsupported
}

void WaylandThread::_wp_tablet_tool_on_tilt(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, wl_fixed_t tilt_x, wl_fixed_t tilt_y) {
	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	TabletToolData &td = ts->data_pending;

	td.tilt.x = wl_fixed_to_double(tilt_x);
	td.tilt.y = wl_fixed_to_double(tilt_y);
}

void WaylandThread::_wp_tablet_tool_on_rotation(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, wl_fixed_t degrees) {
	// Unsupported.
}

void WaylandThread::_wp_tablet_tool_on_slider(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, int32_t position) {
	// Unsupported.
}

void WaylandThread::_wp_tablet_tool_on_wheel(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, wl_fixed_t degrees, int32_t clicks) {
	// TODO
}

void WaylandThread::_wp_tablet_tool_on_button(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t serial, uint32_t button, uint32_t state) {
	// NOTE: Works pretty much like wl_pointer::button.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	TabletToolData &td = ts->data_pending;

	MouseButton mouse_button = MouseButton::NONE;

	if (button == BTN_STYLUS) {
		mouse_button = MouseButton::LEFT;
	}

	if (button == BTN_STYLUS2) {
		mouse_button = MouseButton::RIGHT;
	}

	if (mouse_button != MouseButton::NONE) {
		MouseButtonMask mask = mouse_button_to_mask(mouse_button);

		if (state == ZWP_TABLET_TOOL_V2_BUTTON_STATE_PRESSED) {
			td.pressed_button_mask.set_flag(mask);
			td.last_button_pressed = mouse_button;
			td.double_click_begun = true;
		} else {
			td.pressed_button_mask.clear_flag(mask);
		}

		// The protocol doesn't cover this, but we can use this funky hack to make
		// double clicking work.
		td.button_time = OS::get_singleton()->get_ticks_msec();
	}
}

void WaylandThread::_wp_tablet_tool_on_frame(void *data, struct zwp_tablet_tool_v2 *wp_tablet_tool_v2, uint32_t time) {
	// NOTE: Works pretty much like wl_pointer::frame.

	TabletToolState *ts = wp_tablet_tool_get_state(wp_tablet_tool_v2);
	ERR_FAIL_NULL(ts);

	SeatState *ss = wl_seat_get_seat_state(ts->wl_seat);
	ERR_FAIL_NULL(ss);

	WaylandThread *wayland_thread = ss->wayland_thread;
	ERR_FAIL_NULL(wayland_thread);

	TabletToolData &old_td = ts->data;
	TabletToolData &td = ts->data_pending;

	bool hover_changed = false;

	if (td.proximal_id != old_td.proximal_id) {
		if (old_td.proximal_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			// We left a window. Let's release all buttons to not confuse it.
			td.pressed_button_mask.clear();
		}

		hover_changed = true;
	}

	WindowState *ws = nullptr;
	if (wayland_thread->window_exists(td.proximal_id)) {
		ws = wayland_thread->window_get_state(td.proximal_id);
		if (ws == nullptr) {
			// Not ERR_FAIL_* as we still want to fall through.
			ERR_PRINT("Invalid window userdata.");
		}
	}

	if (ws != nullptr) {
		double scale = window_state_get_scale_factor(ws);
		if (old_td.position != td.position || old_td.tilt != td.tilt || old_td.pressure != td.pressure) {
			td.motion_time = time;

			Ref<InputEventMouseMotion> mm;
			mm.instantiate();

			mm->set_window_id(td.proximal_id);

			// Set all pressed modifiers.
			mm->set_shift_pressed(ss->shift_pressed);
			mm->set_ctrl_pressed(ss->ctrl_pressed);
			mm->set_alt_pressed(ss->alt_pressed);
			mm->set_meta_pressed(ss->meta_pressed);

			mm->set_button_mask(td.pressed_button_mask);

			mm->set_global_position(td.position * scale);
			mm->set_position(td.position * scale);

			// NOTE: The Godot API expects normalized values and we store them raw,
			// straight from the compositor, so we have to normalize them here.

			// According to the tablet proto spec, tilt is expressed in degrees relative
			// to the Z axis of the tablet, so it shouldn't go over 90 degrees either way,
			// I think. We'll clamp it just in case.
			td.tilt = td.tilt.clampf(-90, 90);

			mm->set_tilt(td.tilt / 90);

			// The tablet proto spec explicitly says that pressure is defined as a value
			// between 0 to 65535.
			mm->set_pressure(td.pressure / (float)65535);

			mm->set_pen_inverted(ts->is_eraser);

			Vector2 pos_delta = (td.position - old_td.position) * scale;

			mm->set_relative(pos_delta);
			mm->set_relative_screen_position(pos_delta);

			uint32_t time_delta = td.motion_time - old_td.motion_time;
			mm->set_velocity((Vector2)pos_delta / time_delta);

			Ref<InputEventMessage> inputev_msg;
			inputev_msg.instantiate();

			inputev_msg->event = mm;

			wayland_thread->push_message(inputev_msg);
		}

		if (old_td.pressed_button_mask != td.pressed_button_mask) {
			td.button_time = time;

			BitField<MouseButtonMask> pressed_mask_delta = old_td.pressed_button_mask.get_different(td.pressed_button_mask);

			for (MouseButton test_button : { MouseButton::LEFT, MouseButton::RIGHT }) {
				MouseButtonMask test_button_mask = mouse_button_to_mask(test_button);

				if (pressed_mask_delta.has_flag(test_button_mask)) {
					Ref<InputEventMouseButton> mb;
					mb.instantiate();

					// Set all pressed modifiers.
					mb->set_shift_pressed(ss->shift_pressed);
					mb->set_ctrl_pressed(ss->ctrl_pressed);
					mb->set_alt_pressed(ss->alt_pressed);
					mb->set_meta_pressed(ss->meta_pressed);

					mb->set_window_id(td.proximal_id);
					mb->set_position(td.position * scale);
					mb->set_global_position(td.position * scale);

					mb->set_button_mask(td.pressed_button_mask);
					mb->set_button_index(test_button);
					mb->set_pressed(td.pressed_button_mask.has_flag(test_button_mask));

					// We have to set the last position pressed here as we can't take for
					// granted what the individual events might have seen due to them not having
					// a garaunteed order.
					if (mb->is_pressed()) {
						td.last_pressed_position = td.position;
					}

					if (old_td.double_click_begun && mb->is_pressed() && td.last_button_pressed == old_td.last_button_pressed && (td.button_time - old_td.button_time) < 400 && Vector2(td.last_pressed_position * scale).distance_to(Vector2(old_td.last_pressed_position * scale)) < 5) {
						td.double_click_begun = false;
						mb->set_double_click(true);
					}

					Ref<InputEventMessage> msg;
					msg.instantiate();

					msg->event = mb;

					wayland_thread->push_message(msg);
				}
			}
		}
	}

	old_td = td;

	if (hover_changed) {
		wayland_thread->_window_hover();
	}
}

void WaylandThread::_wp_text_input_on_enter(void *data, struct zwp_text_input_v3 *wp_text_input_v3, struct wl_surface *surface) {
	SeatState *ss = (SeatState *)data;
	if (!ss) {
		return;
	}

	WindowState *ws = wl_surface_get_window_state(surface);
	if (!ws) {
		return;
	}

	ss->ime_window_id = ws->id;
	ss->ime_enabled = true;
}

// NOTE: From now on, we must ignore all further events until an enter event.
void WaylandThread::_wp_text_input_on_leave(void *data, struct zwp_text_input_v3 *wp_text_input_v3, struct wl_surface *surface) {
	SeatState *ss = (SeatState *)data;
	if (!ss) {
		return;
	}

	if (ss->ime_window_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	Ref<IMEUpdateEventMessage> msg;
	msg.instantiate();
	msg->id = ss->ime_window_id;
	msg->text = String();
	msg->selection = Vector2i();
	ss->wayland_thread->push_message(msg);

	ss->ime_window_id = DisplayServerEnums::INVALID_WINDOW_ID;
	ss->ime_enabled = false;
	ss->ime_active = false;
	ss->ime_text = String();
	ss->ime_text_commit = String();
	ss->ime_cursor = Vector2i();
}

void WaylandThread::_wp_text_input_on_preedit_string(void *data, struct zwp_text_input_v3 *wp_text_input_v3, const char *text, int32_t cursor_begin, int32_t cursor_end) {
	SeatState *ss = (SeatState *)data;
	if (!ss) {
		return;
	}

	if (ss->ime_window_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	ss->ime_text = String::utf8(text);

	// Convert cursor positions from UTF-8 to UTF-32 offset.
	int32_t cursor_begin_utf32 = 0;
	int32_t cursor_end_utf32 = 0;
	for (int i = 0; i < ss->ime_text.length(); i++) {
		uint32_t c = ss->ime_text[i];
		if (c <= 0x7f) { // 7 bits.
			cursor_begin -= 1;
			cursor_end -= 1;
		} else if (c <= 0x7ff) { // 11 bits
			cursor_begin -= 2;
			cursor_end -= 2;
		} else if (c <= 0xffff) { // 16 bits
			cursor_begin -= 3;
			cursor_end -= 3;
		} else if (c <= 0x001fffff) { // 21 bits
			cursor_begin -= 4;
			cursor_end -= 4;
		} else if (c <= 0x03ffffff) { // 26 bits
			cursor_begin -= 5;
			cursor_end -= 5;
		} else if (c <= 0x7fffffff) { // 31 bits
			cursor_begin -= 6;
			cursor_end -= 6;
		} else {
			cursor_begin -= 1;
			cursor_end -= 1;
		}
		if (cursor_begin == 0) {
			cursor_begin_utf32 = i + 1;
		}
		if (cursor_end == 0) {
			cursor_end_utf32 = i + 1;
		}
		if (cursor_begin <= 0 && cursor_end <= 0) {
			break;
		}
	}
	ss->ime_cursor = Vector2i(cursor_begin_utf32, cursor_end_utf32 - cursor_begin_utf32);
}

void WaylandThread::_wp_text_input_on_commit_string(void *data, struct zwp_text_input_v3 *wp_text_input_v3, const char *text) {
	SeatState *ss = (SeatState *)data;
	if (!ss) {
		return;
	}

	if (ss->ime_window_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	ss->ime_text_commit = String::utf8(text);
}

void WaylandThread::_wp_text_input_on_delete_surrounding_text(void *data, struct zwp_text_input_v3 *wp_text_input_v3, uint32_t before_length, uint32_t after_length) {
	// Not implemented.
}

void WaylandThread::_wp_text_input_on_done(void *data, struct zwp_text_input_v3 *wp_text_input_v3, uint32_t serial) {
	SeatState *ss = (SeatState *)data;
	if (!ss) {
		return;
	}

	if (ss->ime_window_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	if (!ss->ime_text_commit.is_empty()) {
		Ref<IMECommitEventMessage> msg;
		msg.instantiate();
		msg->id = ss->ime_window_id;
		msg->text = ss->ime_text_commit;
		ss->wayland_thread->push_message(msg);
	} else {
		Ref<IMEUpdateEventMessage> msg;
		msg.instantiate();
		msg->id = ss->ime_window_id;
		msg->text = ss->ime_text;
		msg->selection = ss->ime_cursor;
		ss->wayland_thread->push_message(msg);
	}

	ss->ime_text = String();
	ss->ime_text_commit = String();
	ss->ime_cursor = Vector2i();
}

void WaylandThread::_xdg_activation_token_on_done(void *data, struct xdg_activation_token_v1 *xdg_activation_token, const char *token) {
	WindowState *ws = (WindowState *)data;
	ERR_FAIL_NULL(ws);
	ERR_FAIL_NULL(ws->wayland_thread);
	ERR_FAIL_NULL(ws->wl_surface);

	xdg_activation_v1_activate(ws->wayland_thread->registry.xdg_activation, token, ws->wl_surface);
	xdg_activation_token_v1_destroy(xdg_activation_token);

	ws->pending_xdg_activation_token = nullptr;

	DEBUG_LOG_WAYLAND_THREAD(vformat("Received activation token and requested window activation."));
}

void WaylandThread::_godot_embedding_compositor_on_client(void *data, struct godot_embedding_compositor *godot_embedding_compositor, struct godot_embedded_client *godot_embedded_client, int32_t pid) {
	EmbeddingCompositorState *state = (EmbeddingCompositorState *)data;
	ERR_FAIL_NULL(state);

	EmbeddedClientState *client_state = memnew(EmbeddedClientState);
	client_state->embedding_compositor = godot_embedding_compositor;
	client_state->pid = pid;
	godot_embedded_client_add_listener(godot_embedded_client, &godot_embedded_client_listener, client_state);

	DEBUG_LOG_WAYLAND_THREAD(vformat("New client %d.", pid));
	state->clients.push_back(godot_embedded_client);
}

void WaylandThread::_godot_embedded_client_on_disconnected(void *data, struct godot_embedded_client *godot_embedded_client) {
	EmbeddedClientState *state = (EmbeddedClientState *)data;
	ERR_FAIL_NULL(state);

	EmbeddingCompositorState *ecomp_state = godot_embedding_compositor_get_state(state->embedding_compositor);
	ERR_FAIL_NULL(ecomp_state);

	ecomp_state->clients.erase_unordered(godot_embedded_client);
	ecomp_state->mapped_clients.erase(state->pid);

	memfree(state);
	godot_embedded_client_destroy(godot_embedded_client);

	DEBUG_LOG_WAYLAND_THREAD(vformat("Client %d disconnected.", state->pid));
}

void WaylandThread::_godot_embedded_client_on_window_embedded(void *data, struct godot_embedded_client *godot_embedded_client) {
	EmbeddedClientState *state = (EmbeddedClientState *)data;
	ERR_FAIL_NULL(state);

	EmbeddingCompositorState *ecomp_state = godot_embedding_compositor_get_state(state->embedding_compositor);
	ERR_FAIL_NULL(ecomp_state);

	state->window_mapped = true;

	ERR_FAIL_COND_MSG(ecomp_state->mapped_clients.has(state->pid), "More than one Wayland client per PID tried to create a window.");

	ecomp_state->mapped_clients[state->pid] = godot_embedded_client;
}

void WaylandThread::_godot_embedded_client_on_window_focus_in(void *data, struct godot_embedded_client *godot_embedded_client) {
	EmbeddedClientState *state = (EmbeddedClientState *)data;
	ERR_FAIL_NULL(state);

	EmbeddingCompositorState *ecomp_state = godot_embedding_compositor_get_state(state->embedding_compositor);
	ERR_FAIL_NULL(ecomp_state);

	ecomp_state->focused_pid = state->pid;
	DEBUG_LOG_WAYLAND_THREAD(vformat("Embedded client pid %d focus in", state->pid));
}

void WaylandThread::_godot_embedded_client_on_window_focus_out(void *data, struct godot_embedded_client *godot_embedded_client) {
	EmbeddedClientState *state = (EmbeddedClientState *)data;
	ERR_FAIL_NULL(state);

	EmbeddingCompositorState *ecomp_state = godot_embedding_compositor_get_state(state->embedding_compositor);
	ERR_FAIL_NULL(ecomp_state);

	ecomp_state->focused_pid = -1;
	DEBUG_LOG_WAYLAND_THREAD(vformat("Embedded client pid %d focus out", state->pid));
}

void WaylandThread::_clipboard_send(Vector<uint8_t> &p_data, const char *p_media_type, int32_t p_fd, bool p_is_image) {
	bool valid_mime = false;

	if (p_is_image) {
		valid_mime = strcmp(p_media_type, "image/png") == 0;
	} else if (strcmp(p_media_type, "text/plain;charset=utf-8") == 0) {
		valid_mime = true;
	} else if (strcmp(p_media_type, "text/plain") == 0) {
		valid_mime = true;
	}

	if (!valid_mime) {
		DEBUG_LOG_WAYLAND_THREAD(vformat("Clipboard: Media type '%s' unknown, skipping.", p_media_type));
		return;
	}

	void (*sig_pipe)(int) = signal(SIGPIPE, SIG_IGN);

	const uint8_t *ptr = p_data.ptr();
	size_t remaining = p_data.size();
	size_t total_written = 0;
	while (remaining > 0) {
		ssize_t written_bytes = write(p_fd, ptr + total_written, remaining);
		if (written_bytes < 0) {
			if (errno == EINTR) {
				continue;
			}
			ERR_PRINT(vformat("Clipboard: write error %d.", errno));
			break;
		}
		if (written_bytes == 0) {
			break;
		}
		total_written += written_bytes;
		remaining -= written_bytes;
	}

	signal(SIGPIPE, sig_pipe);

	if (total_written > 0) {
		DEBUG_LOG_WAYLAND_THREAD(vformat("Clipboard: sent %d bytes.", (int64_t)total_written));
	} else {
		DEBUG_LOG_WAYLAND_THREAD("Clipboard: no bytes sent.");
	}
}

// NOTE: This must be started after a valid wl_display is loaded.
void WaylandThread::_poll_events_thread(void *p_data) {
	Thread::set_name("Wayland Events");

	ThreadData *data = (ThreadData *)p_data;
	ERR_FAIL_NULL(data);
	ERR_FAIL_NULL(data->wl_display);

	struct pollfd poll_fd = {};
	poll_fd.fd = wl_display_get_fd(data->wl_display);
	poll_fd.events = POLLIN;

	while (true) {
		// Empty the event queue while it's full.
		while (wl_display_prepare_read(data->wl_display) != 0) {
			// We aren't using wl_display_dispatch(), instead "manually" handling events
			// through wl_display_dispatch_pending so that we can use a global mutex and
			// be sure that this and the main thread won't race over stuff, as long as
			// the main thread locks it too.
			//
			// Note that the main thread can still call wl_display_roundtrip as that
			// method directly handles all events, effectively bypassing this polling
			// loop and thus the mutex locking, avoiding a deadlock.
			//
			// WARNING: Never call `wl_display_roundtrip` inside event handlers or while
			// this mutex isn't held! `wl_display_roundtrip` manually handles new events
			// and if not properly gated it _will_ cause potentially stall-inducing race
			// conditions. Ask me how I know.
			MutexLock mutex_lock(data->mutex);

			if (wl_display_dispatch_pending(data->wl_display) == -1) {
				// Oh no. We'll check and handle any display error below.
				break;
			}
		}

		_wl_display_check_error(data->wl_display);

		wl_display_flush(data->wl_display);

		// Wait for the event file descriptor to have new data.
		poll(&poll_fd, 1, -1);

		if (data->thread_done.is_set()) {
			wl_display_cancel_read(data->wl_display);
			break;
		}

		if (poll_fd.revents | POLLIN) {
			// Load the queues with fresh new data.
			wl_display_read_events(data->wl_display);
		} else {
			// Oh well... Stop signaling that we want to read.
			wl_display_cancel_read(data->wl_display);
		}

		// The docs advise to redispatch unconditionally and it looks like that if we
		// don't do this we can't catch protocol errors, which is bad.
		MutexLock mutex_lock(data->mutex);
		wl_display_dispatch_pending(data->wl_display);
	}
}

struct wl_display *WaylandThread::get_wl_display() const {
	return wl_display;
}

// NOTE: Stuff like libdecor can (and will) register foreign proxies which
// aren't formatted as we like. This method is needed to detect whether a proxy
// has our tag. Also, be careful! The proxy has to be manually tagged or it
// won't be recognized.
bool WaylandThread::wl_proxy_is_godot(struct wl_proxy *p_proxy) {
	ERR_FAIL_NULL_V(p_proxy, false);

	return wl_proxy_get_tag(p_proxy) == &proxy_tag;
}

void WaylandThread::wl_proxy_tag_godot(struct wl_proxy *p_proxy) {
	ERR_FAIL_NULL(p_proxy);

	wl_proxy_set_tag(p_proxy, &proxy_tag);
}

// Returns the wl_surface's `WindowState`, otherwise `nullptr`.
// NOTE: This will fail if the surface isn't tagged as ours.
WaylandThread::WindowState *WaylandThread::wl_surface_get_window_state(struct wl_surface *p_surface) {
	if (p_surface && wl_proxy_is_godot((wl_proxy *)p_surface)) {
		return (WindowState *)wl_surface_get_user_data(p_surface);
	}

	return nullptr;
}

// Returns the wl_outputs's `ScreenState`, otherwise `nullptr`.
// NOTE: This will fail if the output isn't tagged as ours.
WaylandThread::ScreenState *WaylandThread::wl_output_get_screen_state(struct wl_output *p_output) {
	if (p_output && wl_proxy_is_godot((wl_proxy *)p_output)) {
		return (ScreenState *)wl_output_get_user_data(p_output);
	}

	return nullptr;
}

// Returns the wl_seat's `SeatState`, otherwise `nullptr`.
// NOTE: This will fail if the output isn't tagged as ours.
WaylandThread::SeatState *WaylandThread::wl_seat_get_seat_state(struct wl_seat *p_seat) {
	if (p_seat && wl_proxy_is_godot((wl_proxy *)p_seat)) {
		return (SeatState *)wl_seat_get_user_data(p_seat);
	}

	return nullptr;
}

// Returns the wp_tablet_tool's `TabletToolState`, otherwise `nullptr`.
// NOTE: This will fail if the output isn't tagged as ours.
WaylandThread::TabletToolState *WaylandThread::wp_tablet_tool_get_state(struct zwp_tablet_tool_v2 *p_tool) {
	if (p_tool && wl_proxy_is_godot((wl_proxy *)p_tool)) {
		return (TabletToolState *)zwp_tablet_tool_v2_get_user_data(p_tool);
	}

	return nullptr;
}
// Returns the wl_data_offer's `OfferState`, otherwise `nullptr`.
// NOTE: This will fail if the output isn't tagged as ours.
WaylandThread::OfferState *WaylandThread::wl_data_offer_get_offer_state(struct wl_data_offer *p_offer) {
	if (p_offer && wl_proxy_is_godot((wl_proxy *)p_offer)) {
		return (OfferState *)wl_data_offer_get_user_data(p_offer);
	}

	return nullptr;
}

// Returns the wl_data_offer's `OfferState`, otherwise `nullptr`.
// NOTE: This will fail if the output isn't tagged as ours.
WaylandThread::OfferState *WaylandThread::wp_primary_selection_offer_get_offer_state(struct zwp_primary_selection_offer_v1 *p_offer) {
	if (p_offer && wl_proxy_is_godot((wl_proxy *)p_offer)) {
		return (OfferState *)zwp_primary_selection_offer_v1_get_user_data(p_offer);
	}

	return nullptr;
}

WaylandThread::ColorManagementState *WaylandThread::wp_color_manager_get_state(wp_color_manager_v1 *p_color_manager) {
	if (p_color_manager && wl_proxy_is_godot((wl_proxy *)p_color_manager)) {
		return (ColorManagementState *)wp_color_manager_v1_get_user_data(p_color_manager);
	}

	return nullptr;
}

WaylandThread::EmbeddingCompositorState *WaylandThread::godot_embedding_compositor_get_state(struct godot_embedding_compositor *p_compositor) {
	// NOTE: No need for tag check as it's a "fake" interface - nothing else exposes it.
	if (p_compositor) {
		return (EmbeddingCompositorState *)godot_embedding_compositor_get_user_data(p_compositor);
	}

	return nullptr;
}

// This is implemented as a method because this is the simplest way of
// accounting for dynamic output scale changes.
int WaylandThread::window_state_get_preferred_buffer_scale(WindowState *p_ws) {
	ERR_FAIL_NULL_V(p_ws, 1);

	if (p_ws->preferred_fractional_scale > 0) {
		// We're scaling fractionally. Per spec, the buffer scale is always 1.
		return 1;
	}

	if (p_ws->wl_outputs.is_empty()) {
		DEBUG_LOG_WAYLAND_THREAD("Window has no output associated, returning buffer scale of 1.");
		return 1;
	}

	// TODO: Cache value?
	int max_size = 1;

	// ================================ IMPORTANT =================================
	// NOTE: Due to a Godot limitation, we can't really rescale the whole UI yet.
	// Because of this reason, all platforms have resorted to forcing the highest
	// scale possible of a system on any window, despite of what screen it's onto.
	// On this backend everything's already in place for dynamic window scale
	// handling, but in the meantime we'll just select the biggest _global_ output.
	// To restore dynamic scale selection, simply iterate over `p_ws->wl_outputs`
	// instead.
	for (struct wl_output *wl_output : p_ws->registry->wl_outputs) {
		ScreenState *ss = wl_output_get_screen_state(wl_output);

		if (ss && ss->pending_data.scale > max_size) {
			// NOTE: For some mystical reason, wl_output.done is emitted _after_ windows
			// get resized but the scale event gets sent _before_ that. I'm still leaning
			// towards the idea that rescaling when a window gets a resolution change is a
			// pretty good approach, but this means that we'll have to use the screen data
			// before it's "committed".
			// FIXME: Use the committed data. Somehow.
			max_size = ss->pending_data.scale;
		}
	}

	return max_size;
}

double WaylandThread::window_state_get_scale_factor(const WindowState *p_ws) {
	ERR_FAIL_NULL_V(p_ws, 1);

	if (p_ws->fractional_scale > 0) {
		// The fractional scale amount takes priority.
		return p_ws->fractional_scale;
	}

	return p_ws->buffer_scale;
}

void WaylandThread::window_state_update_size(WindowState *p_ws, int p_width, int p_height) {
	ERR_FAIL_NULL(p_ws);

	// Failsafe.
	p_width = MAX(p_width, 1);
	p_height = MAX(p_height, 1);

	int preferred_buffer_scale = window_state_get_preferred_buffer_scale(p_ws);
	bool using_fractional = p_ws->preferred_fractional_scale > 0;

	// If neither is true we no-op.
	bool scale_changed = false;
	bool size_changed = false;

	if (p_ws->rect.size.width != p_width || p_ws->rect.size.height != p_height) {
		p_ws->rect.size.width = p_width;
		p_ws->rect.size.height = p_height;

		size_changed = true;
	}

	if (using_fractional && p_ws->fractional_scale != p_ws->preferred_fractional_scale) {
		p_ws->fractional_scale = p_ws->preferred_fractional_scale;
		scale_changed = true;
	}

	if (p_ws->buffer_scale != preferred_buffer_scale) {
		// The buffer scale is always important, even if we use frac scaling.
		p_ws->buffer_scale = preferred_buffer_scale;

		if (!using_fractional) {
			// We don't bother updating everything else if it's turned on though.
			scale_changed = true;
		}
	}

	if (p_ws->wl_surface) {
		if (p_ws->wp_viewport) {
			wp_viewport_set_destination(p_ws->wp_viewport, p_width, p_height);
		}

		if (p_ws->xdg_surface) {
			xdg_surface_set_window_geometry(p_ws->xdg_surface, 0, 0, p_width, p_height);
		}
	}

#ifdef LIBDECOR_ENABLED
	if (p_ws->libdecor_frame) {
		struct libdecor_state *state = libdecor_state_new(p_width, p_height);
		libdecor_frame_commit(p_ws->libdecor_frame, state, p_ws->pending_libdecor_configuration);
		libdecor_state_free(state);
		p_ws->pending_libdecor_configuration = nullptr;
	}
#endif

	if (size_changed || scale_changed) {
		double win_scale = window_state_get_scale_factor(p_ws);
		Size2i scaled_size = scale_vector2i(p_ws->rect.size, win_scale);

		if (using_fractional) {
			DEBUG_LOG_WAYLAND_THREAD(vformat("Resizing the window from %s to %s (fractional scale x%f).", p_ws->rect.size, scaled_size, p_ws->fractional_scale));
		} else {
			DEBUG_LOG_WAYLAND_THREAD(vformat("Resizing the window from %s to %s (buffer scale x%d).", p_ws->rect.size, scaled_size, p_ws->buffer_scale));
		}

		// FIXME: Actually resize the hint instead of centering it.
		p_ws->wayland_thread->pointer_set_hint(scaled_size / 2);

		Ref<WindowRectMessage> rect_msg;
		rect_msg.instantiate();
		rect_msg->id = p_ws->id;
		rect_msg->rect.position = scale_vector2i(p_ws->rect.position, win_scale);
		rect_msg->rect.size = scaled_size;
		rect_msg->buffer_scale = preferred_buffer_scale;
		p_ws->wayland_thread->push_message(rect_msg);
	}

	if (scale_changed) {
		Ref<WindowEventMessage> dpi_msg;
		dpi_msg.instantiate();
		dpi_msg->id = p_ws->id;
		dpi_msg->event = DisplayServerEnums::WINDOW_EVENT_DPI_CHANGE;
		p_ws->wayland_thread->push_message(dpi_msg);
	}
}

void WaylandThread::window_state_set_buffer_scale(WindowState *p_ws, int p_buffer_scale) {
	ERR_FAIL_NULL(p_ws);
	ERR_FAIL_COND(p_buffer_scale <= 0);

	ERR_FAIL_NULL(p_ws->wl_surface);

	if (p_ws->buffer_scale != p_buffer_scale) {
		p_ws->buffer_scale = p_buffer_scale;
		wl_surface_set_buffer_scale(p_ws->wl_surface, p_buffer_scale);
	}
}

// Scales a vector according to wp_fractional_scale's rules, where coordinates
// must be scaled with away from zero half-rounding.
Vector2i WaylandThread::scale_vector2i(const Vector2i &p_vector, double p_amount) {
	// This snippet is tiny, I know, but this is done a lot.
	int x = Math::round(p_vector.x * p_amount);
	int y = Math::round(p_vector.y * p_amount);

	return Vector2i(x, y);
}

void WaylandThread::seat_state_unlock_pointer(SeatState *p_ss) {
	ERR_FAIL_NULL(p_ss);

	if (p_ss->wl_pointer == nullptr) {
		return;
	}

	if (p_ss->wp_locked_pointer) {
		zwp_locked_pointer_v1_destroy(p_ss->wp_locked_pointer);
		p_ss->wp_locked_pointer = nullptr;
	}

	if (p_ss->wp_confined_pointer) {
		zwp_confined_pointer_v1_destroy(p_ss->wp_confined_pointer);
		p_ss->wp_confined_pointer = nullptr;
	}

	p_ss->pointer_locked = false;
}

void WaylandThread::seat_state_lock_pointer(SeatState *p_ss, struct wl_surface *p_surface) {
	ERR_FAIL_NULL(p_ss);
	ERR_FAIL_NULL(p_surface);

	if (p_ss->wl_pointer == nullptr) {
		WARN_PRINT("Can't lock - no pointer?");
		return;
	}

	if (registry.wp_pointer_constraints == nullptr) {
		WARN_PRINT("Can't lock - no constraints global.");
		return;
	}

	p_ss->pointer_locked = false;

	// We always set a listener that tracks the locking status. This is useful as
	// this constraint might be reused for the legacy warp hack.
	p_ss->wp_locked_pointer = zwp_pointer_constraints_v1_lock_pointer(registry.wp_pointer_constraints, p_surface, p_ss->wl_pointer, nullptr, ZWP_POINTER_CONSTRAINTS_V1_LIFETIME_PERSISTENT);
	zwp_locked_pointer_v1_add_listener(p_ss->wp_locked_pointer, &zwp_locked_pointer_v1_listener, p_ss);
}

void WaylandThread::seat_state_set_hint(SeatState *p_ss, int p_x, int p_y) {
	if (p_ss->wp_locked_pointer == nullptr) {
		return;
	}

	zwp_locked_pointer_v1_set_cursor_position_hint(p_ss->wp_locked_pointer, wl_fixed_from_int(p_x), wl_fixed_from_int(p_y));
}

void WaylandThread::seat_state_warp_pointer(SeatState *p_ss, int p_x, int p_y) {
	if (registry.wp_pointer_warp == nullptr) {
		return;
	}

	if (p_ss->pointer_data.pointed_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return;
	}

	struct wl_surface *surface = window_get_wl_surface(p_ss->pointer_data.pointed_id);
	ERR_FAIL_NULL(surface);

	wp_pointer_warp_v1_warp_pointer(registry.wp_pointer_warp, surface, p_ss->wl_pointer, wl_fixed_from_int(p_x), wl_fixed_from_int(p_y), p_ss->pointer_enter_serial);
}

void WaylandThread::seat_state_confine_pointer(SeatState *p_ss, struct wl_surface *p_surface) {
	ERR_FAIL_NULL(p_ss);
	ERR_FAIL_NULL(p_surface);

	if (p_ss->wl_pointer == nullptr) {
		return;
	}

	if (registry.wp_pointer_constraints == nullptr) {
		return;
	}

	if (p_ss->wp_confined_pointer == nullptr) {
		p_ss->wp_confined_pointer = zwp_pointer_constraints_v1_confine_pointer(registry.wp_pointer_constraints, p_surface, p_ss->wl_pointer, nullptr, ZWP_POINTER_CONSTRAINTS_V1_LIFETIME_PERSISTENT);
	}
}

void WaylandThread::seat_state_update_cursor(SeatState *p_ss) {
	ERR_FAIL_NULL(p_ss);

	WaylandThread *thread = p_ss->wayland_thread;
	ERR_FAIL_NULL(p_ss->wayland_thread);

	if (!p_ss->wl_pointer || !p_ss->cursor_surface) {
		return;
	}

	// NOTE: Those values are valid by default and will hide the cursor when
	// unchanged.
	struct wl_buffer *cursor_buffer = nullptr;
	uint32_t hotspot_x = 0;
	uint32_t hotspot_y = 0;
	int scale = 1;

	if (thread->cursor_visible) {
		DisplayServerEnums::CursorShape shape = thread->cursor_shape;

		struct CustomCursor *custom_cursor = thread->custom_cursors.getptr(shape);

		if (custom_cursor) {
			cursor_buffer = custom_cursor->wl_buffer;
			hotspot_x = custom_cursor->hotspot.x;
			hotspot_y = custom_cursor->hotspot.y;

			// We can't really reasonably scale custom cursors, so we'll let the
			// compositor do it for us (badly).
			scale = 1;
		} else if (thread->registry.wp_cursor_shape_manager) {
			wp_cursor_shape_device_v1_shape wp_shape = thread->standard_cursors[shape];
			wp_cursor_shape_device_v1_set_shape(p_ss->wp_cursor_shape_device, p_ss->pointer_enter_serial, wp_shape);

			// We should avoid calling the `wl_pointer_set_cursor` at the end of this method.
			return;
		} else {
			struct wl_cursor *wl_cursor = thread->wl_cursors[shape];

			if (!wl_cursor) {
				return;
			}

			int frame_idx = 0;

			if (wl_cursor->image_count > 1) {
				// The cursor is animated.
				frame_idx = wl_cursor_frame(wl_cursor, p_ss->cursor_time_ms);

				if (!p_ss->cursor_frame_callback) {
					// Since it's animated, we'll re-update it the next frame.
					p_ss->cursor_frame_callback = wl_surface_frame(p_ss->cursor_surface);
					wl_callback_add_listener(p_ss->cursor_frame_callback, &cursor_frame_callback_listener, p_ss);
				}
			}

			struct wl_cursor_image *wl_cursor_image = wl_cursor->images[frame_idx];

			scale = thread->cursor_scale;

			cursor_buffer = wl_cursor_image_get_buffer(wl_cursor_image);

			// As the surface's buffer is scaled (thus the surface is smaller) and the
			// hotspot must be expressed in surface-local coordinates, we need to scale
			// it down accordingly.
			hotspot_x = wl_cursor_image->hotspot_x / scale;
			hotspot_y = wl_cursor_image->hotspot_y / scale;
		}
	}

	wl_pointer_set_cursor(p_ss->wl_pointer, p_ss->pointer_enter_serial, p_ss->cursor_surface, hotspot_x, hotspot_y);
	wl_surface_set_buffer_scale(p_ss->cursor_surface, scale);
	wl_surface_attach(p_ss->cursor_surface, cursor_buffer, 0, 0);
	wl_surface_damage_buffer(p_ss->cursor_surface, 0, 0, INT_MAX, INT_MAX);

	wl_surface_commit(p_ss->cursor_surface);
}

void WaylandThread::seat_state_echo_keys(SeatState *p_ss) {
	ERR_FAIL_NULL(p_ss);

	if (p_ss->wl_keyboard == nullptr) {
		return;
	}

	// TODO: Comment and document out properly this block of code.
	// In short, this implements key repeating.
	if (p_ss->repeat_key_delay_msec && p_ss->repeating_keycode != XKB_KEYCODE_INVALID) {
		uint64_t current_ticks = OS::get_singleton()->get_ticks_msec();
		uint64_t delayed_start_ticks = p_ss->last_repeat_start_msec + p_ss->repeat_start_delay_msec;

		if (p_ss->last_repeat_msec < delayed_start_ticks) {
			p_ss->last_repeat_msec = delayed_start_ticks;
		}

		if (current_ticks >= delayed_start_ticks) {
			uint64_t ticks_delta = current_ticks - p_ss->last_repeat_msec;

			int keys_amount = (ticks_delta / p_ss->repeat_key_delay_msec);

			for (int i = 0; i < keys_amount; i++) {
				_seat_state_handle_xkb_keycode(p_ss, p_ss->repeating_keycode, true, true);
			}

			p_ss->last_repeat_msec += ticks_delta - (ticks_delta % p_ss->repeat_key_delay_msec);
		}
	}
}

void WaylandThread::push_message(Ref<Message> message) {
	messages.push_back(message);
}

bool WaylandThread::has_message() {
	return messages.front() != nullptr;
}

Ref<WaylandThread::Message> WaylandThread::pop_message() {
	if (messages.front() != nullptr) {
		Ref<Message> msg = messages.front()->get();
		messages.pop_front();
		return msg;
	}

	// This method should only be called if `has_messages` returns true but if
	// that isn't the case we'll just return an invalid `Ref`. After all, due to
	// its `InputEvent`-like interface, we still have to dynamically cast and check
	// the `Ref`'s validity anyways.
	return Ref<Message>();
}

void WaylandThread::window_create(DisplayServerEnums::WindowID p_window_id, const Size2i &p_size, DisplayServerEnums::WindowID p_parent_id) {
	ERR_FAIL_COND(windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	ws.id = p_window_id;

	ws.registry = &registry;
	ws.wayland_thread = this;

	ws.rect.size = p_size.maxi(1);

	ws.wl_surface = wl_compositor_create_surface(registry.wl_compositor);
	wl_proxy_tag_godot((struct wl_proxy *)ws.wl_surface);
	wl_surface_add_listener(ws.wl_surface, &wl_surface_listener, &ws);

	if (registry.wp_viewporter) {
		ws.wp_viewport = wp_viewporter_get_viewport(registry.wp_viewporter, ws.wl_surface);

		if (registry.wp_fractional_scale_manager) {
			ws.wp_fractional_scale = wp_fractional_scale_manager_v1_get_fractional_scale(registry.wp_fractional_scale_manager, ws.wl_surface);
			wp_fractional_scale_v1_add_listener(ws.wp_fractional_scale, &wp_fractional_scale_listener, &ws);
		}
	}

	if (supports_hdr()) {
		ws.wp_color_management_surface_feedback = wp_color_manager_v1_get_surface_feedback(registry.wp_color_manager, ws.wl_surface);
		wp_color_management_surface_feedback_v1_add_listener(ws.wp_color_management_surface_feedback, &wp_color_management_surface_feedback_listener, &ws);

		struct wp_image_description_v1 *image_description = wp_color_management_surface_feedback_v1_get_preferred_parametric(ws.wp_color_management_surface_feedback);
		wp_image_description_v1_add_listener(image_description, &wp_image_description_listener, &ws);

		//NOTE: requires vulkan to use the VK_COLOR_SPACE_PASSTHROUGH_EXT colorspace to not raise protocol errors
		ws.wp_color_management_surface = wp_color_manager_v1_get_surface(registry.wp_color_manager, ws.wl_surface);
	}

	bool decorated = false;

#ifdef LIBDECOR_ENABLED
	if (!decorated && libdecor_context) {
		ws.libdecor_frame = libdecor_decorate(libdecor_context, ws.wl_surface, (struct libdecor_frame_interface *)&libdecor_frame_interface, &ws);
		libdecor_frame_map(ws.libdecor_frame);

		if (registry.xdg_toplevel_icon_manager) {
			xdg_toplevel *toplevel = libdecor_frame_get_xdg_toplevel(ws.libdecor_frame);
			if (toplevel != nullptr) {
				xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, toplevel, xdg_icon);
			}
		}

		decorated = true;
	}
#endif

	if (!decorated) {
		// libdecor has failed loading or is disabled, we shall handle xdg_toplevel
		// creation and decoration ourselves (and by decorating for now I just mean
		// asking for SSDs and hoping for the best).
		ws.xdg_surface = xdg_wm_base_get_xdg_surface(registry.xdg_wm_base, ws.wl_surface);
		xdg_surface_add_listener(ws.xdg_surface, &xdg_surface_listener, &ws);

		ws.xdg_toplevel = xdg_surface_get_toplevel(ws.xdg_surface);
		xdg_toplevel_add_listener(ws.xdg_toplevel, &xdg_toplevel_listener, &ws);

		if (registry.xdg_decoration_manager) {
			ws.xdg_toplevel_decoration = zxdg_decoration_manager_v1_get_toplevel_decoration(registry.xdg_decoration_manager, ws.xdg_toplevel);
			zxdg_toplevel_decoration_v1_add_listener(ws.xdg_toplevel_decoration, &xdg_toplevel_decoration_listener, &ws);

			decorated = true;
		}

		if (registry.xdg_toplevel_icon_manager) {
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, ws.xdg_toplevel, xdg_icon);
		}
	}

	if (p_parent_id != DisplayServerEnums::INVALID_WINDOW_ID) {
		// NOTE: It's important to set the parent ASAP to avoid misunderstandings with
		// the compositor. For example, niri immediately resizes the window to full
		// size as soon as it's configured if it's not parented to another toplevel.
		window_set_parent(p_window_id, p_parent_id);
	}

	ws.frame_callback = wl_surface_frame(ws.wl_surface);
	wl_callback_add_listener(ws.frame_callback, &frame_wl_callback_listener, &ws);

	if (registry.xdg_exporter_v2) {
		ws.xdg_exported_v2 = zxdg_exporter_v2_export_toplevel(registry.xdg_exporter_v2, ws.wl_surface);
		zxdg_exported_v2_add_listener(ws.xdg_exported_v2, &xdg_exported_v2_listener, &ws);
	} else if (registry.xdg_exporter_v1) {
		ws.xdg_exported_v1 = zxdg_exporter_v1_export(registry.xdg_exporter_v1, ws.wl_surface);
		zxdg_exported_v1_add_listener(ws.xdg_exported_v1, &xdg_exported_v1_listener, &ws);
	}

	wl_surface_commit(ws.wl_surface);
}

void WaylandThread::window_create_popup(DisplayServerEnums::WindowID p_window_id, DisplayServerEnums::WindowID p_parent_id, Rect2i p_rect) {
	ERR_FAIL_COND(windows.has(p_window_id));
	ERR_FAIL_COND(!windows.has(p_parent_id));

	WindowState &ws = windows[p_window_id];
	WindowState &parent = windows[p_parent_id];

	double parent_scale = window_state_get_scale_factor(&parent);

	p_rect.position = scale_vector2i(p_rect.position, 1.0 / parent_scale);
	p_rect.size = scale_vector2i(p_rect.size, 1.0 / parent_scale);

	p_rect.size = p_rect.size.maxi(1);

	// We manually scaled based on the parent. If we don't set the relevant fields,
	// the resizing routines will get confused and scale once more.
	ws.preferred_fractional_scale = parent.preferred_fractional_scale;
	ws.fractional_scale = parent.fractional_scale;
	ws.buffer_scale = parent.buffer_scale;

	ws.id = p_window_id;
	ws.parent_id = p_parent_id;
	ws.registry = &registry;
	ws.wayland_thread = this;

	ws.rect = p_rect;

	ws.wl_surface = wl_compositor_create_surface(registry.wl_compositor);
	wl_proxy_tag_godot((struct wl_proxy *)ws.wl_surface);
	wl_surface_add_listener(ws.wl_surface, &wl_surface_listener, &ws);

	if (registry.wp_viewporter) {
		ws.wp_viewport = wp_viewporter_get_viewport(registry.wp_viewporter, ws.wl_surface);

		if (registry.wp_fractional_scale_manager) {
			ws.wp_fractional_scale = wp_fractional_scale_manager_v1_get_fractional_scale(registry.wp_fractional_scale_manager, ws.wl_surface);
			wp_fractional_scale_v1_add_listener(ws.wp_fractional_scale, &wp_fractional_scale_listener, &ws);
		}
	}

	ws.xdg_surface = xdg_wm_base_get_xdg_surface(registry.xdg_wm_base, ws.wl_surface);
	xdg_surface_add_listener(ws.xdg_surface, &xdg_surface_listener, &ws);

	Rect2i positioner_rect;
	positioner_rect.size = parent.rect.size;
	struct xdg_surface *parent_xdg_surface = parent.xdg_surface;

	Point2i offset = ws.rect.position - parent.rect.position;

#ifdef LIBDECOR_ENABLED
	if (!parent_xdg_surface && parent.libdecor_frame) {
		parent_xdg_surface = libdecor_frame_get_xdg_surface(parent.libdecor_frame);

		int corner_x = 0;
		int corner_y = 0;
		libdecor_frame_translate_coordinate(parent.libdecor_frame, 0, 0, &corner_x, &corner_y);

		positioner_rect.position.x = corner_x;
		positioner_rect.position.y = corner_y;

		positioner_rect.size.width -= corner_x;
		positioner_rect.size.height -= corner_y;
	}
#endif

	ERR_FAIL_NULL(parent_xdg_surface);

	// Popups without an explicit xdg_popup grab are dismissed (at least by Gnome-Mutter)
	// as soon as the cursor isn't over any surface belonging to the popups tree.
	//
	// Submenus are sometimes positioned so it just about touches its parents edge with
	// a 1 pixel gap between the two surfaces (look at panel margin/content scale rounding
	// upstream) and the cursor crossing that gap while moving from the parent item
	// towards the submenu is enough to trigger this -> making the submenu flash and
	// close immediately.
	//
	// We know the popup is meant to be adjacent to its parent along a given axis.
	// Whenever the offset places it right at or just past the parents edge, we can clamp
	// away small gaps like this so the two surfaces always touch or slightly overlap.
	constexpr int32_t POPUP_ADJACENCY_GAP_FIX_PX = 4;
	if (offset.x > 0 && offset.x - positioner_rect.size.width >= 0 && offset.x - positioner_rect.size.width <= POPUP_ADJACENCY_GAP_FIX_PX) {
		offset.x = positioner_rect.size.width;
	} else if (offset.x < 0 && offset.x + ws.rect.size.width <= 0 && offset.x + ws.rect.size.width >= -POPUP_ADJACENCY_GAP_FIX_PX) {
		offset.x = -ws.rect.size.width;
	}
	if (offset.y > 0 && offset.y - positioner_rect.size.height >= 0 && offset.y - positioner_rect.size.height <= POPUP_ADJACENCY_GAP_FIX_PX) {
		offset.y = positioner_rect.size.height;
	} else if (offset.y < 0 && offset.y + ws.rect.size.height <= 0 && offset.y + ws.rect.size.height >= -POPUP_ADJACENCY_GAP_FIX_PX) {
		offset.y = -ws.rect.size.height;
	}

	struct xdg_positioner *xdg_positioner = xdg_wm_base_create_positioner(registry.xdg_wm_base);
	xdg_positioner_set_size(xdg_positioner, ws.rect.size.width, ws.rect.size.height);
	xdg_positioner_set_anchor(xdg_positioner, XDG_POSITIONER_ANCHOR_TOP_LEFT);
	xdg_positioner_set_gravity(xdg_positioner, XDG_POSITIONER_GRAVITY_BOTTOM_RIGHT);
	xdg_positioner_set_constraint_adjustment(xdg_positioner, XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_SLIDE_X | XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_SLIDE_Y | XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_RESIZE_X | XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_RESIZE_Y);
	xdg_positioner_set_anchor_rect(xdg_positioner, positioner_rect.position.x, positioner_rect.position.y, positioner_rect.size.width, positioner_rect.size.height);
	xdg_positioner_set_offset(xdg_positioner, offset.x, offset.y);

	ws.xdg_popup = xdg_surface_get_popup(ws.xdg_surface, parent_xdg_surface, xdg_positioner);
	xdg_popup_add_listener(ws.xdg_popup, &xdg_popup_listener, &ws);

	xdg_positioner_destroy(xdg_positioner);

	ws.frame_callback = wl_surface_frame(ws.wl_surface);
	wl_callback_add_listener(ws.frame_callback, &frame_wl_callback_listener, &ws);

	wl_surface_commit(ws.wl_surface);
}

void WaylandThread::window_destroy(DisplayServerEnums::WindowID p_window_id) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	if (ws.xdg_popup) {
		xdg_popup_destroy(ws.xdg_popup);
	}

	if (ws.xdg_toplevel_decoration) {
		zxdg_toplevel_decoration_v1_destroy(ws.xdg_toplevel_decoration);
	}

	if (ws.xdg_toplevel) {
		xdg_toplevel_destroy(ws.xdg_toplevel);
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_unref(ws.libdecor_frame);
	}
#endif // LIBDECOR_ENABLED

	if (ws.wp_fractional_scale) {
		wp_fractional_scale_v1_destroy(ws.wp_fractional_scale);
	}

	if (ws.wp_color_management_surface) {
		wp_color_management_surface_v1_destroy(ws.wp_color_management_surface);
	}

	if (ws.wp_color_management_surface_feedback) {
		wp_color_management_surface_feedback_v1_destroy(ws.wp_color_management_surface_feedback);
	}

	if (ws.wp_viewport) {
		wp_viewport_destroy(ws.wp_viewport);
	}

	if (ws.frame_callback) {
		wl_callback_destroy(ws.frame_callback);
	}

	if (ws.pending_xdg_activation_token) {
		xdg_activation_token_v1_destroy(ws.pending_xdg_activation_token);
	}

	if (ws.xdg_surface) {
		xdg_surface_destroy(ws.xdg_surface);
	}

	if (ws.wl_surface) {
		wl_surface_destroy(ws.wl_surface);
	}

	if (ws.xdg_icon) {
		xdg_toplevel_icon_v1_destroy(ws.xdg_icon);
	}

	if (ws.icon_buffer) {
		wl_buffer_destroy(ws.icon_buffer);
	}

	// Before continuing, let's handle any leftover event that might still refer to
	// this window.
	wl_display_roundtrip(wl_display);

	// We can already clean up here, we're done.
	windows.erase(p_window_id);

	// Let's update the window hover.
	_window_hover();
}

bool WaylandThread::window_exists(DisplayServerEnums::WindowID p_window_id) const {
	if (p_window_id == DisplayServerEnums::INVALID_WINDOW_ID) {
		return false;
	}

	return windows.has(p_window_id);
}

struct wl_surface *WaylandThread::window_get_wl_surface(DisplayServerEnums::WindowID p_window_id) const {
	const WindowState *ws = windows.getptr(p_window_id);
	if (ws) {
		return ws->wl_surface;
	}

	return nullptr;
}

WaylandThread::WindowState *WaylandThread::window_get_state(DisplayServerEnums::WindowID p_window_id) {
	return windows.getptr(p_window_id);
}

const WaylandThread::WindowState *WaylandThread::window_get_state(DisplayServerEnums::WindowID p_window_id) const {
	return windows.getptr(p_window_id);
}

Size2i WaylandThread::window_set_size(DisplayServerEnums::WindowID p_window_id, const Size2i &p_size) {
	ERR_FAIL_COND_V(!windows.has(p_window_id), p_size);
	WindowState &ws = windows[p_window_id];

	double window_scale = window_state_get_scale_factor(&ws);

	if (ws.maximized) {
		// Can't do anything.
		return scale_vector2i(ws.rect.size, window_scale);
	}

	Size2i new_size = scale_vector2i(p_size, 1 / window_scale);

	if (ws.tiled_left && ws.tiled_right) {
		// Tiled left and right, we shouldn't change from our current width or else
		// it'll look wonky.
		new_size.width = ws.rect.size.width;
	}

	if (ws.tiled_top && ws.tiled_bottom) {
		// Tiled top and bottom. Same as above, but for the height.
		new_size.height = ws.rect.size.height;
	}

	if (ws.resizing && ws.rect.size.width > 0 && ws.rect.size.height > 0) {
		// The spec says that we shall not resize further than the config size. We can
		// resize less than that though.
		new_size = new_size.min(ws.rect.size);
	}

#ifdef LIBDECOR_ENABLED
	// NOTE: Older versions of libdecor (~2022) do not have a way to get the max
	// content size. Let's also check for its pointer so that we can preserve
	// compatibility with older distros.
	if (ws.libdecor_frame && libdecor_frame_get_max_content_size) {
		int max_width = new_size.width;
		int max_height = new_size.height;

		// NOTE: Max content size is dynamic on libdecor, as plugins can override it
		// to accommodate their decorations.
		libdecor_frame_get_max_content_size(ws.libdecor_frame, &max_width, &max_height);

		if (max_width > 0 && max_height > 0) {
			new_size.width = MIN(new_size.width, max_width);
			new_size.height = MIN(new_size.height, max_height);
		}
	}
#endif

	window_state_update_size(&ws, new_size.width, new_size.height);

	return scale_vector2i(new_size, window_scale).maxi(1);
}

void WaylandThread::beep() const {
	if (registry.xdg_system_bell) {
		xdg_system_bell_v1_ring(registry.xdg_system_bell, nullptr);
	}
}

void WaylandThread::window_start_drag(DisplayServerEnums::WindowID p_window_id) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ws.xdg_toplevel) {
		xdg_toplevel_move(ws.xdg_toplevel, ss->wl_seat, ss->pointer_data.button_serial);
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_move(ws.libdecor_frame, ss->wl_seat, ss->pointer_data.button_serial);
	}
#endif
}

void WaylandThread::window_start_resize(DisplayServerEnums::WindowResizeEdge p_edge, DisplayServerEnums::WindowID p_window) {
	ERR_FAIL_COND(!windows.has(p_window));
	WindowState &ws = windows[p_window];
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ws.xdg_toplevel) {
		xdg_toplevel_resize_edge edge = XDG_TOPLEVEL_RESIZE_EDGE_NONE;
		switch (p_edge) {
			case DisplayServerEnums::WINDOW_EDGE_TOP_LEFT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_TOP_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_TOP: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_TOP;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_TOP_RIGHT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_TOP_RIGHT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_LEFT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_RIGHT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_RIGHT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM_LEFT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM_RIGHT: {
				edge = XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM_RIGHT;
			} break;
			default:
				break;
		}
		xdg_toplevel_resize(ws.xdg_toplevel, ss->wl_seat, ss->pointer_data.button_serial, edge);
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_resize_edge edge = LIBDECOR_RESIZE_EDGE_NONE;
		switch (p_edge) {
			case DisplayServerEnums::WINDOW_EDGE_TOP_LEFT: {
				edge = LIBDECOR_RESIZE_EDGE_TOP_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_TOP: {
				edge = LIBDECOR_RESIZE_EDGE_TOP;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_TOP_RIGHT: {
				edge = LIBDECOR_RESIZE_EDGE_TOP_RIGHT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_LEFT: {
				edge = LIBDECOR_RESIZE_EDGE_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_RIGHT: {
				edge = LIBDECOR_RESIZE_EDGE_RIGHT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM_LEFT: {
				edge = LIBDECOR_RESIZE_EDGE_BOTTOM_LEFT;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM: {
				edge = LIBDECOR_RESIZE_EDGE_BOTTOM;
			} break;
			case DisplayServerEnums::WINDOW_EDGE_BOTTOM_RIGHT: {
				edge = LIBDECOR_RESIZE_EDGE_BOTTOM_RIGHT;
			} break;
			default:
				break;
		}
		libdecor_frame_resize(ws.libdecor_frame, ss->wl_seat, ss->pointer_data.button_serial, edge);
	}
#endif
}

void WaylandThread::window_set_parent(DisplayServerEnums::WindowID p_window_id, DisplayServerEnums::WindowID p_parent_id) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	ERR_FAIL_COND(!windows.has(p_parent_id));

	WindowState &child = windows[p_window_id];
	child.parent_id = p_parent_id;

	WindowState &parent = windows[p_parent_id];

	// NOTE: We can't really unparent as, at the time of writing, libdecor
	// segfaults when trying to set a null parent. Hopefully unparenting is not
	// that common. Bummer.

#ifdef LIBDECOR_ENABLED
	if (child.libdecor_frame && parent.libdecor_frame) {
		libdecor_frame_set_parent(child.libdecor_frame, parent.libdecor_frame);
		return;
	}
#endif

	if (child.xdg_toplevel && parent.xdg_toplevel) {
		xdg_toplevel_set_parent(child.xdg_toplevel, parent.xdg_toplevel);
	}
}

void WaylandThread::window_set_max_size(DisplayServerEnums::WindowID p_window_id, const Size2i &p_size) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	Vector2i logical_max_size = scale_vector2i(p_size, 1 / window_state_get_scale_factor(&ws));

	if (ws.wl_surface && ws.xdg_toplevel) {
		xdg_toplevel_set_max_size(ws.xdg_toplevel, logical_max_size.width, logical_max_size.height);
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_set_max_content_size(ws.libdecor_frame, logical_max_size.width, logical_max_size.height);
	}

	// FIXME: I'm not sure whether we have to commit the surface for this to apply.
#endif
}

void WaylandThread::window_set_min_size(DisplayServerEnums::WindowID p_window_id, const Size2i &p_size) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	Size2i logical_min_size = scale_vector2i(p_size, 1 / window_state_get_scale_factor(&ws));

	if (ws.wl_surface && ws.xdg_toplevel) {
		xdg_toplevel_set_min_size(ws.xdg_toplevel, logical_min_size.width, logical_min_size.height);
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_set_min_content_size(ws.libdecor_frame, logical_min_size.width, logical_min_size.height);
	}

	// FIXME: I'm not sure whether we have to commit the surface for this to apply.
#endif
}

bool WaylandThread::window_can_set_mode(DisplayServerEnums::WindowID p_window_id, DisplayServerEnums::WindowMode p_window_mode) const {
	ERR_FAIL_COND_V(!windows.has(p_window_id), false);
	const WindowState &ws = windows[p_window_id];

	switch (p_window_mode) {
		case DisplayServerEnums::WINDOW_MODE_WINDOWED: {
			// Looks like it's guaranteed.
			return true;
		};

		case DisplayServerEnums::WINDOW_MODE_MINIMIZED: {
#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				return libdecor_frame_has_capability(ws.libdecor_frame, LIBDECOR_ACTION_MINIMIZE);
			}
#endif // LIBDECOR_ENABLED

			return ws.can_minimize;
		};

		case DisplayServerEnums::WINDOW_MODE_MAXIMIZED: {
#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				// NOTE: libdecor doesn't seem to have a maximize capability query?
				// The fact that there's a fullscreen one makes me suspicious. Anyways,
				// let's act as if we always can.
				return true;
			}
#endif
			return ws.can_maximize;
		};

		case DisplayServerEnums::WINDOW_MODE_FULLSCREEN:
		case DisplayServerEnums::WINDOW_MODE_EXCLUSIVE_FULLSCREEN: {
#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				return libdecor_frame_has_capability(ws.libdecor_frame, LIBDECOR_ACTION_FULLSCREEN);
			}
#endif // LIBDECOR_ENABLED

			return ws.can_fullscreen;
		};
	}

	return false;
}

void WaylandThread::window_try_set_mode(DisplayServerEnums::WindowID p_window_id, DisplayServerEnums::WindowMode p_window_mode) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	if (ws.mode == p_window_mode) {
		return;
	}

	// Don't waste time with hidden windows and whatnot. Behave like it worked.
#ifdef LIBDECOR_ENABLED
	if ((!ws.wl_surface || !ws.xdg_toplevel) && !ws.libdecor_frame) {
#else
	if (!ws.wl_surface || !ws.xdg_toplevel) {
#endif // LIBDECOR_ENABLED
		ws.mode = p_window_mode;
		return;
	}

	// Return back to a windowed state so that we can apply what the user asked.
	switch (ws.mode) {
		case DisplayServerEnums::WINDOW_MODE_WINDOWED: {
			// Do nothing.
		} break;

		case DisplayServerEnums::WINDOW_MODE_MINIMIZED: {
			// We can't do much according to the xdg_shell protocol. I have no idea
			// whether this implies that we should return or who knows what. For now
			// we'll do nothing.
			// TODO: Test this properly.
		} break;

		case DisplayServerEnums::WINDOW_MODE_MAXIMIZED: {
			// Try to unmaximize. This isn't garaunteed to work actually, so we'll have
			// to check whether something changed.
			if (ws.xdg_toplevel) {
				xdg_toplevel_unset_maximized(ws.xdg_toplevel);
			}

#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				libdecor_frame_unset_maximized(ws.libdecor_frame);
			}
#endif // LIBDECOR_ENABLED
		} break;

		case DisplayServerEnums::WINDOW_MODE_FULLSCREEN:
		case DisplayServerEnums::WINDOW_MODE_EXCLUSIVE_FULLSCREEN: {
			// Same thing as above, unset fullscreen and check later if it worked.
			if (ws.xdg_toplevel) {
				xdg_toplevel_unset_fullscreen(ws.xdg_toplevel);
			}

#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				libdecor_frame_unset_fullscreen(ws.libdecor_frame);
			}
#endif // LIBDECOR_ENABLED
		} break;
	}
	// Roundtrip and hope that something changed.
	// TODO: Async?
	wl_display_roundtrip(wl_display);

	if (ws.mode != DisplayServerEnums::WINDOW_MODE_WINDOWED) {
		// The compositor refused our "normalization" request. It'd be useless or
		// unpredictable to attempt setting a new state. We're done.
		return;
	}

	// Ask the compositor to set the state indicated by the new mode.
	switch (p_window_mode) {
		case DisplayServerEnums::WINDOW_MODE_WINDOWED: {
			// Do nothing. We're already windowed.
		} break;

		case DisplayServerEnums::WINDOW_MODE_MINIMIZED: {
			if (!window_can_set_mode(p_window_id, p_window_mode)) {
				// Minimization is special (read below). Better not mess with it if the
				// compositor explicitly announces that it doesn't support it.
				break;
			}

			if (ws.xdg_toplevel) {
				xdg_toplevel_set_minimized(ws.xdg_toplevel);
			}

#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				libdecor_frame_set_minimized(ws.libdecor_frame);
			}
#endif // LIBDECOR_ENABLED
	   // We have no way to actually detect this state, so we'll have to report it
	   // manually to the engine (hoping that it worked). In the worst case it'll
	   // get reset by the next configure event.
			ws.mode = DisplayServerEnums::WINDOW_MODE_MINIMIZED;
		} break;

		case DisplayServerEnums::WINDOW_MODE_MAXIMIZED: {
			if (ws.xdg_toplevel) {
				xdg_toplevel_set_maximized(ws.xdg_toplevel);
			}

#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				libdecor_frame_set_maximized(ws.libdecor_frame);
			}
#endif // LIBDECOR_ENABLED
		} break;

		case DisplayServerEnums::WINDOW_MODE_FULLSCREEN:
		case DisplayServerEnums::WINDOW_MODE_EXCLUSIVE_FULLSCREEN: {
			if (ws.xdg_toplevel) {
				xdg_toplevel_set_fullscreen(ws.xdg_toplevel, nullptr);
			}

#ifdef LIBDECOR_ENABLED
			if (ws.libdecor_frame) {
				libdecor_frame_set_fullscreen(ws.libdecor_frame, nullptr);
			}
#endif // LIBDECOR_ENABLED
		} break;

		default: {
		} break;
	}
}

void WaylandThread::window_set_input_region(DisplayServerEnums::WindowID p_window_id, bool p_empty_region, const Vector<Vector2> &p_region) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	wl_region *region = nullptr;
	if (p_empty_region) {
		region = wl_compositor_create_region(registry.wl_compositor);
	} else if (!p_region.is_empty()) {
		region = wl_compositor_create_region(registry.wl_compositor);

		double win_scale = window_state_get_scale_factor(&ws);
		Size2i scaled_size = scale_vector2i(ws.rect.size, win_scale);
		for (int x = 0; x < scaled_size.x; x++) {
			for (int y = 0; y < scaled_size.y; y++) {
				Vector2 point = Vector2(x, y);
				if (Geometry2D::is_point_in_polygon(point, p_region)) {
					// Convert region points to window logical scale.
					point = scale_vector2i(point, 1.0 / win_scale);
					wl_region_add(region, point.x, point.y, 1, 1);
				}
			}
		}
	}

	wl_surface_set_input_region(ws.wl_surface, region);

	if (region) {
		wl_region_destroy(region);
	}
}

void WaylandThread::window_set_borderless(DisplayServerEnums::WindowID p_window_id, bool p_borderless) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	if (ws.xdg_toplevel_decoration) {
		if (p_borderless) {
			// We implement borderless windows by simply asking the compositor to let
			// us handle decorations (we don't).
			zxdg_toplevel_decoration_v1_set_mode(ws.xdg_toplevel_decoration, ZXDG_TOPLEVEL_DECORATION_V1_MODE_CLIENT_SIDE);
		} else {
			zxdg_toplevel_decoration_v1_set_mode(ws.xdg_toplevel_decoration, ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE);
		}
	}

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		bool visible_current = libdecor_frame_is_visible(ws.libdecor_frame);
		bool visible_target = !p_borderless;

		// NOTE: We have to do this otherwise we trip on a libdecor bug where it's
		// possible to destroy the frame more than once, by setting the visibility
		// to false multiple times and thus crashing.
		if (visible_current != visible_target) {
			print_verbose(vformat("Setting libdecor frame visibility to %s", visible_target));
			libdecor_frame_set_visibility(ws.libdecor_frame, visible_target);
		}
	}
#endif // LIBDECOR_ENABLED
}

void WaylandThread::window_set_title(DisplayServerEnums::WindowID p_window_id, const String &p_title) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_set_title(ws.libdecor_frame, p_title.utf8().get_data());
	}
#endif // LIBDECOR_ENABLE

	if (ws.xdg_toplevel) {
		xdg_toplevel_set_title(ws.xdg_toplevel, p_title.utf8().get_data());
	}
}

void WaylandThread::window_set_app_id(DisplayServerEnums::WindowID p_window_id, const String &p_app_id) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

#ifdef LIBDECOR_ENABLED
	if (ws.libdecor_frame) {
		libdecor_frame_set_app_id(ws.libdecor_frame, p_app_id.utf8().get_data());
		return;
	}
#endif // LIBDECOR_ENABLED

	if (ws.xdg_toplevel) {
		xdg_toplevel_set_app_id(ws.xdg_toplevel, p_app_id.utf8().get_data());
		return;
	}
}

void WaylandThread::set_icon(const Ref<Image> &p_icon, DisplayServerEnums::WindowID p_window_id) {
	if (!registry.xdg_toplevel_icon_manager) {
		return;
	}

	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	if (ws.xdg_icon) {
		xdg_toplevel_icon_v1_destroy(ws.xdg_icon);
	}
	if (ws.icon_buffer) {
		wl_buffer_destroy(ws.icon_buffer);
	}
	ws.icon_set = true;

	if (p_icon.is_valid()) {
		Size2i icon_size = p_icon->get_size();
		ERR_FAIL_COND(icon_size.width != icon_size.height);

		// NOTE: The stride is the width of the icon in bytes.
		uint32_t icon_stride = icon_size.width * 4;
		uint32_t data_size = icon_stride * icon_size.height;

		// We need a shared memory object file descriptor in order to create a
		// wl_buffer through wl_shm.
		int fd = WaylandThread::_allocate_shm_file(data_size);
		ERR_FAIL_COND(fd == -1);

		uint32_t *buffer_data = (uint32_t *)mmap(nullptr, data_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);

		// Create the Wayland buffer.
		struct wl_shm_pool *shm_pool = wl_shm_create_pool(registry.wl_shm, fd, data_size);
		ws.icon_buffer = wl_shm_pool_create_buffer(shm_pool, 0, icon_size.width, icon_size.height, icon_stride, WL_SHM_FORMAT_ARGB8888);
		wl_shm_pool_destroy(shm_pool);

		// Fill the cursor buffer with the image data.
		for (uint32_t index = 0; index < (uint32_t)(icon_size.width * icon_size.height); index++) {
			int row_index = index / icon_size.width;
			int column_index = (index % icon_size.width);

			buffer_data[index] = p_icon->get_pixel(column_index, row_index).to_argb32();

			// Wayland buffers, unless specified, require associated alpha, so we'll just
			// associate the alpha in-place.
			uint8_t *pixel_data = (uint8_t *)&buffer_data[index];
			pixel_data[0] = pixel_data[0] * pixel_data[3] / 255;
			pixel_data[1] = pixel_data[1] * pixel_data[3] / 255;
			pixel_data[2] = pixel_data[2] * pixel_data[3] / 255;
		}

		ws.xdg_icon = xdg_toplevel_icon_manager_v1_create_icon(registry.xdg_toplevel_icon_manager);
		xdg_toplevel_icon_v1_add_buffer(ws.xdg_icon, ws.icon_buffer, icon_size.width);

#ifdef LIBDECOR_ENABLED
		if (ws.libdecor_frame) {
			xdg_toplevel *toplevel = libdecor_frame_get_xdg_toplevel(ws.libdecor_frame);
			ERR_FAIL_NULL(toplevel);
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, toplevel, ws.xdg_icon);
		}
#endif
		if (ws.xdg_toplevel) {
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, ws.xdg_toplevel, ws.xdg_icon);
		}
	} else {
#ifdef LIBDECOR_ENABLED
		if (ws.libdecor_frame) {
			xdg_toplevel *toplevel = libdecor_frame_get_xdg_toplevel(ws.libdecor_frame);
			ERR_FAIL_NULL(toplevel);
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, toplevel, nullptr);
		}
#endif
		if (ws.xdg_toplevel) {
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, ws.xdg_toplevel, nullptr);
		}
	}
}

void WaylandThread::set_default_icon(const Ref<Image> &p_icon) {
	ERR_FAIL_COND(p_icon.is_null());

	Size2i icon_size = p_icon->get_size();
	ERR_FAIL_COND(icon_size.width != icon_size.height);

	if (!registry.xdg_toplevel_icon_manager) {
		return;
	}

	if (xdg_icon) {
		xdg_toplevel_icon_v1_destroy(xdg_icon);
	}

	if (icon_buffer) {
		wl_buffer_destroy(icon_buffer);
	}

	// NOTE: The stride is the width of the icon in bytes.
	uint32_t icon_stride = icon_size.width * 4;
	uint32_t data_size = icon_stride * icon_size.height;

	// We need a shared memory object file descriptor in order to create a
	// wl_buffer through wl_shm.
	int fd = WaylandThread::_allocate_shm_file(data_size);
	ERR_FAIL_COND(fd == -1);

	uint32_t *buffer_data = (uint32_t *)mmap(nullptr, data_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);

	// Create the Wayland buffer.
	struct wl_shm_pool *shm_pool = wl_shm_create_pool(registry.wl_shm, fd, data_size);
	icon_buffer = wl_shm_pool_create_buffer(shm_pool, 0, icon_size.width, icon_size.height, icon_stride, WL_SHM_FORMAT_ARGB8888);
	wl_shm_pool_destroy(shm_pool);

	// Fill the cursor buffer with the image data.
	for (uint32_t index = 0; index < (uint32_t)(icon_size.width * icon_size.height); index++) {
		int row_index = index / icon_size.width;
		int column_index = (index % icon_size.width);

		buffer_data[index] = p_icon->get_pixel(column_index, row_index).to_argb32();

		// Wayland buffers, unless specified, require associated alpha, so we'll just
		// associate the alpha in-place.
		uint8_t *pixel_data = (uint8_t *)&buffer_data[index];
		pixel_data[0] = pixel_data[0] * pixel_data[3] / 255;
		pixel_data[1] = pixel_data[1] * pixel_data[3] / 255;
		pixel_data[2] = pixel_data[2] * pixel_data[3] / 255;
	}

	xdg_icon = xdg_toplevel_icon_manager_v1_create_icon(registry.xdg_toplevel_icon_manager);
	xdg_toplevel_icon_v1_add_buffer(xdg_icon, icon_buffer, icon_size.width);

	if (Engine::get_singleton()->is_editor_hint() || Engine::get_singleton()->is_project_manager_hint()) {
		// Setting a name allows the godot icon to be overridden by a system theme.
		// We only want the project manager and editor to get themed,
		// Games will get icons with the protocol and themed icons with .desktop entries.
		// NOTE: should be synced with the icon name in misc/dist/linuxbsd/Godot.desktop
		xdg_toplevel_icon_v1_set_name(xdg_icon, "godot");
	}

	for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : windows) {
		WindowState &ws = pair.value;
		if (ws.icon_set) {
			continue;
		}

#ifdef LIBDECOR_ENABLED
		if (ws.libdecor_frame) {
			xdg_toplevel *toplevel = libdecor_frame_get_xdg_toplevel(ws.libdecor_frame);
			ERR_FAIL_NULL(toplevel);
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, toplevel, xdg_icon);
		}
#endif
		if (ws.xdg_toplevel) {
			xdg_toplevel_icon_manager_v1_set_icon(registry.xdg_toplevel_icon_manager, ws.xdg_toplevel, xdg_icon);
		}
	}
}

DisplayServerEnums::WindowMode WaylandThread::window_get_mode(DisplayServerEnums::WindowID p_window_id) const {
	ERR_FAIL_COND_V(!windows.has(p_window_id), DisplayServerEnums::WINDOW_MODE_WINDOWED);
	const WindowState &ws = windows[p_window_id];

	return ws.mode;
}

/**
 * Request attention for the given window from wayland.
 * Since wayland does not offer an explicit way to specify whether or not the window should be pinged or brought
 * to the top we can only hint it to. Wayland compositors generally make the decision based on the completeness and
 * validity of the activation token that was passed. So when we want weak focus we pass a token with minimal information
 * and when we want strong focus we pass a token with additional information
 */
void WaylandThread::window_request_attention(DisplayServerEnums::WindowID p_window_id, bool p_hint_strong_focus) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	uint32_t last_serial = MAX(MAX(ss->pointer_data.button_serial, ss->last_key_pressed_serial), ss->pointer_enter_serial);

	// Try to find a reasonable requesting surface
	WindowState *focused_window = nullptr;
	if (ss) {
		if (ss->focused_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			focused_window = window_get_state(ss->focused_id);
		}
		DisplayServerEnums::WindowID pointed_window_id = pointer_get_pointed_window_id();
		if (!focused_window && pointed_window_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			focused_window = window_get_state(pointed_window_id);
		}
		if (!focused_window && ss->dnd_id != DisplayServerEnums::INVALID_WINDOW_ID) {
			focused_window = window_get_state(ss->dnd_id);
		}
	}

	if (registry.xdg_activation) {
		if (ws.pending_xdg_activation_token) {
			xdg_activation_token_v1_destroy(ws.pending_xdg_activation_token);
			ws.pending_xdg_activation_token = nullptr;
		}

		// Window attention requests are done through the XDG activation protocol.
		ws.pending_xdg_activation_token = xdg_activation_v1_get_activation_token(registry.xdg_activation);
		// Set additional data on activation token when we want strong attention
		if (p_hint_strong_focus) {
			xdg_activation_token_v1_set_serial(ws.pending_xdg_activation_token, last_serial, wl_seat_current);
			if (focused_window) {
				xdg_activation_token_v1_set_surface(ws.pending_xdg_activation_token, focused_window->wl_surface);
			}
		}
		xdg_activation_token_v1_add_listener(ws.pending_xdg_activation_token, &xdg_activation_token_listener, &ws);
		xdg_activation_token_v1_commit(ws.pending_xdg_activation_token);
	}
}

void WaylandThread::window_set_idle_inhibition(DisplayServerEnums::WindowID p_window_id, bool p_enable) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	WindowState &ws = windows[p_window_id];

	if (p_enable) {
		if (ws.registry->wp_idle_inhibit_manager && !ws.wp_idle_inhibitor) {
			ERR_FAIL_NULL(ws.wl_surface);
			ws.wp_idle_inhibitor = zwp_idle_inhibit_manager_v1_create_inhibitor(ws.registry->wp_idle_inhibit_manager, ws.wl_surface);
		}
	} else {
		if (ws.wp_idle_inhibitor) {
			zwp_idle_inhibitor_v1_destroy(ws.wp_idle_inhibitor);
			ws.wp_idle_inhibitor = nullptr;
		}
	}
}

bool WaylandThread::window_get_idle_inhibition(DisplayServerEnums::WindowID p_window_id) const {
	ERR_FAIL_COND_V(!windows.has(p_window_id), false);
	const WindowState &ws = windows[p_window_id];

	return ws.wp_idle_inhibitor != nullptr;
}

void WaylandThread::window_set_color_profile(DisplayServerEnums::WindowID p_window_id, ColorProfile p_profile) {
	ERR_FAIL_COND(!windows.has(p_window_id));
	const WindowState &ws = windows[p_window_id];

	if (!ws.wp_color_management_surface) {
		return;
	}

	if (p_profile.named_transfer_function == WP_COLOR_MANAGER_V1_TRANSFER_FUNCTION_GAMMA22) {
		// This is largely a problem with some HDR monitors applying "glare compensation" or not.
		// For monitors which do not apply glare compensation, it is correct to report gamma22 like we would on SDR.
		// But there also exist monitors which apply glare compensation, on these monitors it is correct to request compound_2_4.
		// Since we have no way to know on which type of monitor we are in, we unset the image description in the hopes
		// that future compositor features may include choosing a default transfer function.
		wp_color_management_surface_v1_unset_image_description(ws.wp_color_management_surface);
		return;
	}

	ColorManagementState *cms = wp_color_manager_get_state(registry.wp_color_manager);

	struct wp_image_description_creator_params_v1 *builder = wp_color_manager_v1_create_parametric_creator(registry.wp_color_manager);
	wp_image_description_creator_params_v1_set_primaries_named(builder, p_profile.named_primary);
	wp_image_description_creator_params_v1_set_tf_named(builder, p_profile.named_transfer_function);

	if ((cms->supported_render_feature & WP_COLOR_MANAGER_V1_FEATURE_SET_LUMINANCES) > 0) {
		uint32_t min_luminance = static_cast<uint32_t>(p_profile.target_min_luminance * 10000);
		wp_image_description_creator_params_v1_set_luminances(builder, min_luminance, p_profile.target_max_luminance, p_profile.reference_luminance);
	}

	struct wp_image_description_v1 *image_desc = wp_image_description_creator_params_v1_create(builder);
	wp_color_management_surface_v1_set_image_description(ws.wp_color_management_surface, image_desc, WP_COLOR_MANAGER_V1_RENDER_INTENT_PERCEPTUAL);
	wp_image_description_v1_destroy(image_desc);
}

WaylandThread::ScreenData WaylandThread::screen_get_data(int p_screen) const {
	ERR_FAIL_INDEX_V(p_screen, registry.wl_outputs.size(), ScreenData());

	return wl_output_get_screen_state(registry.wl_outputs.get(p_screen))->data;
}

int WaylandThread::get_screen_count() const {
	return registry.wl_outputs.size();
}

bool WaylandThread::input_has_touch() const {
	return has_touch;
}

DisplayServerEnums::WindowID WaylandThread::pointer_get_pointed_window_id() const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		TouchPoint *tp = ss->touch_points.getptr(ss->last_touch_id);

		// Let's determine the most recently used tablet tool.
		TabletToolState *max_ts = nullptr;
		for (struct zwp_tablet_tool_v2 *tool : ss->tablet_tools) {
			TabletToolState *ts = wp_tablet_tool_get_state(tool);
			ERR_CONTINUE(ts == nullptr);

			TabletToolData &td = ts->data;

			if (!max_ts) {
				max_ts = ts;
				continue;
			}

			if (MAX(td.button_time, td.motion_time) > MAX(max_ts->data.button_time, max_ts->data.motion_time)) {
				max_ts = ts;
			}
		}

		const PointerData &pd = ss->pointer_data;

		Pair<uint32_t, DisplayServerEnums::WindowID> best;
		best.first = MAX(pd.button_time, pd.motion_time);
		best.second = pd.pointed_id;

		if (max_ts) {
			TabletToolData &td = max_ts->data;

			Pair<uint32_t, DisplayServerEnums::WindowID> cur;
			cur.first = MAX(td.button_time, td.motion_time);
			cur.second = td.proximal_id;

			if (cur.first > best.first && window_exists(cur.second)) {
				best = cur;
			}
		}

		if (tp) {
			Pair<uint32_t, DisplayServerEnums::WindowID> cur;
			cur.first = MAX(tp->down_time, tp->motion_time);
			cur.second = tp->touched_id;

			if (cur.first > best.first && window_exists(cur.second)) {
				best = cur;
			}
		}

		return best.second;
	}

	return DisplayServerEnums::INVALID_WINDOW_ID;
}

DisplayServerEnums::WindowID WaylandThread::pointer_get_last_pointed_window_id() const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		// Let's determine the most recently used tablet tool.
		TabletToolState *max_ts = nullptr;
		for (struct zwp_tablet_tool_v2 *tool : ss->tablet_tools) {
			TabletToolState *ts = wp_tablet_tool_get_state(tool);
			ERR_CONTINUE(ts == nullptr);

			TabletToolData &td = ts->data;

			if (!max_ts) {
				max_ts = ts;
				continue;
			}

			if (MAX(td.button_time, td.motion_time) > MAX(max_ts->data.button_time, max_ts->data.motion_time)) {
				max_ts = ts;
			}
		}

		const PointerData &pd = ss->pointer_data;

		if (max_ts) {
			TabletToolData &td = max_ts->data;
			if (MAX(td.button_time, td.motion_time) > MAX(pd.button_time, pd.motion_time)) {
				return td.last_proximal_id;
			}
		}

		return ss->pointer_data.last_pointed_id;
	}

	return DisplayServerEnums::INVALID_WINDOW_ID;
}

void WaylandThread::pointer_set_constraint(PointerConstraint p_constraint) {
	pointer_constraint = p_constraint;

	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);
	ERR_FAIL_NULL(ss);

	WindowState *ws = window_get_state(ss->pointer_data.pointed_id);
	if (ws) {
		seat_state_unlock_pointer(ss);
		if (pointer_constraint == PointerConstraint::LOCKED) {
			seat_state_lock_pointer(ss, ws->wl_surface);
			// Godot always expects a centered pointer when locked.
			seat_state_set_hint(ss, ws->rect.size.x / 2, ws->rect.size.y / 2);
		} else if (pointer_constraint == PointerConstraint::CONFINED) {
			seat_state_confine_pointer(ss, ws->wl_surface);
		}
	}
}

void WaylandThread::pointer_set_hint(const Point2i &p_hint) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);
	if (!ss) {
		return;
	}

	WindowState *ws = window_get_state(ss->pointer_data.pointed_id);
	if (!ws) {
		return;
	}

	// NOTE: It looks like it's not really recommended to convert from
	// "godot-space" to "wayland-space" and in general I received mixed feelings
	// discussing about this. I'm not really sure about the math behind this but,
	// oh well, we're setting a cursor hint. ¯\_(ツ)_/¯
	// See: https://oftc.irclog.whitequark.org/wayland/2023-08-23#1692756914-1692816818
	int hint_x = Math::round(p_hint.x / window_state_get_scale_factor(ws));
	int hint_y = Math::round(p_hint.y / window_state_get_scale_factor(ws));

	if (ss) {
		seat_state_set_hint(ss, hint_x, hint_y);
	}
}

void WaylandThread::pointer_warp(const Point2i &p_to) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);
	if (!ss) {
		return;
	}

	WindowState *ws = window_get_state(ss->pointer_data.pointed_id);
	if (!ws) {
		return;
	}

	// NOTE: This is for compositors that don't support the pointer-warp protocol.
	// It's hacked together and not guaranteed to work.
	if (registry.wp_pointer_warp == nullptr) {
		if (ss->constraint_warping) {
			return;
		}

		if (!ss->wp_locked_pointer) {
			seat_state_unlock_pointer(ss);
			seat_state_lock_pointer(ss, ws->wl_surface);
		}

		pointer_set_hint(p_to);

		ss->constraint_warping = true;
		ss->constraint_warp_committed = false;

		if (!ss->wp_locked_pointer) {
			seat_state_unlock_pointer(ss);
			seat_state_lock_pointer(ss, ws->wl_surface);
		}

		pointer_set_hint(p_to);

		// Gotta wait a frame... Not ideal but, y'know.

		return;
	}

	// NOTE: It looks like it's not really recommended to convert from
	// "godot-space" to "wayland-space" and in general I received mixed feelings
	// discussing about this. I'm not really sure about the math behind this but,
	// oh well. ¯\_(ツ)_/¯
	// See: https://oftc.irclog.whitequark.org/wayland/2023-08-23#1692756914-1692816818
	int wl_pos_x = Math::round(p_to.x / window_state_get_scale_factor(ws));
	int wl_pos_y = Math::round(p_to.y / window_state_get_scale_factor(ws));

	if (ss) {
		seat_state_warp_pointer(ss, wl_pos_x, wl_pos_y);
	}
}

WaylandThread::PointerConstraint WaylandThread::pointer_get_constraint() const {
	return pointer_constraint;
}

BitField<MouseButtonMask> WaylandThread::pointer_get_button_mask() const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		return ss->pointer_data.pressed_button_mask;
	}

	return BitField<MouseButtonMask>();
}

Error WaylandThread::init() {
#ifdef SOWRAP_ENABLED
#ifdef DEBUG_ENABLED
	int dylibloader_verbose = 1;
#else
	int dylibloader_verbose = 0;
#endif // DEBUG_ENABLED

	if (initialize_wayland_client(dylibloader_verbose) != 0) {
		WARN_PRINT("Can't load the Wayland client library.");
		return ERR_CANT_CREATE;
	}

	if (initialize_wayland_cursor(dylibloader_verbose) != 0) {
		WARN_PRINT("Can't load the Wayland cursor library.");
		return ERR_CANT_CREATE;
	}

	if (initialize_xkbcommon(dylibloader_verbose) != 0) {
		WARN_PRINT("Can't load the XKBcommon library.");
		return ERR_CANT_CREATE;
	}
#endif // SOWRAP_ENABLED

	KeyMappingXKB::initialize();

	String embedder_socket_path;

#ifdef TOOLS_ENABLED
	bool embedder_enabled = true;

	if (OS::get_singleton()->get_environment("GODOT_WAYLAND_DISABLE_EMBEDDER") == "1") {
		print_verbose("Disabling Wayland embedder as per GODOT_WAYLAND_DISABLE_EMBEDDER.");
		embedder_enabled = false;
	}

	if (embedder_enabled && Engine::get_singleton()->is_editor_hint() && !Engine::get_singleton()->is_project_manager_hint()) {
		print_verbose("Initializing Wayland embedder.");
		bool embedder_debug = OS::get_singleton()->get_environment("GODOT_WAYLAND_EMBEDDER_DEBUG") == "1";
		Error embedder_status = embedder.init(embedder_debug);
		ERR_FAIL_COND_V_MSG(embedder_status != OK, ERR_CANT_CREATE, "Can't initialize Wayland embedder.");

		embedder_socket_path = embedder.get_socket_path();
		ERR_FAIL_COND_V_MSG(embedder_socket_path.is_empty(), ERR_CANT_CREATE, "Wayland embedder returned invalid path.");

		OS::get_singleton()->set_environment("GODOT_WAYLAND_DISPLAY", embedder_socket_path);
	}
#endif // TOOLS_ENABLED

	if (Engine::get_singleton()->is_embedded_in_editor()) {
		embedder_socket_path = OS::get_singleton()->get_environment("GODOT_WAYLAND_DISPLAY");
#if 0
		// Debug
		OS::get_singleton()->set_environment("WAYLAND_DEBUG", "1");
		int fd = open("/tmp/gdembedded.log", O_CREAT | O_RDWR, 0666);
		dup2(fd, 1);
		dup2(fd, 2);
#endif
	}

	if (embedder_socket_path.is_empty()) {
		print_verbose("Connecting to the default Wayland display.");
		wl_display = wl_display_connect(nullptr);
	} else {
		print_verbose("Connecting to the Wayland embedder display.");
		wl_display = wl_display_connect(embedder_socket_path.utf8().get_data());
	}

	ERR_FAIL_NULL_V_MSG(wl_display, ERR_CANT_CREATE, "Can't connect to a Wayland display.");

	thread_data.wl_display = wl_display;

#ifdef LIBDECOR_ENABLED
	bool libdecor_found = true;

	bool skip_libdecor = OS::get_singleton()->get_environment("GODOT_WAYLAND_DISABLE_LIBDECOR") == "1";

#ifdef SOWRAP_ENABLED
	if (!skip_libdecor && initialize_libdecor(dylibloader_verbose) != 0) {
		libdecor_found = false;
	}
#endif // SOWRAP_ENABLED

	if (skip_libdecor) {
		print_verbose("Skipping libdecor check because GODOT_WAYLAND_DISABLE_LIBDECOR is set to 1.");
	} else {
		if (libdecor_found) {
			libdecor_context = libdecor_new(wl_display, (struct libdecor_interface *)&libdecor_interface);
		} else {
			print_verbose("libdecor not found. Client-side decorations disabled.");
		}
	}
#endif // LIBDECOR_ENABLED

	wl_registry = wl_display_get_registry(wl_display);

	ERR_FAIL_NULL_V_MSG(wl_registry, ERR_UNAVAILABLE, "Can't obtain the Wayland registry global.");

	registry.wayland_thread = this;

	wl_registry_add_listener(wl_registry, &wl_registry_listener, &registry);

	// Wait for registry to get notified from the compositor.
	// TODO: Async?
	wl_display_roundtrip(wl_display);

	ERR_FAIL_NULL_V_MSG(registry.wl_shm, ERR_UNAVAILABLE, "Can't obtain the Wayland shared memory global.");
	ERR_FAIL_NULL_V_MSG(registry.wl_compositor, ERR_UNAVAILABLE, "Can't obtain the Wayland compositor global.");
	ERR_FAIL_NULL_V_MSG(registry.xdg_wm_base, ERR_UNAVAILABLE, "Can't obtain the Wayland XDG shell global.");

	// Embedded games can't access the decoration and icon protocol.
	if (!Engine::get_singleton()->is_embedded_in_editor()) {
		if (!registry.xdg_decoration_manager) {
#ifdef LIBDECOR_ENABLED
			WARN_PRINT("Can't obtain the XDG decoration manager. Libdecor will be used for drawing CSDs, if available.");
#else
			WARN_PRINT("Can't obtain the XDG decoration manager. Decorations won't show up.");
#endif // LIBDECOR_ENABLED
		}

		if (!registry.xdg_toplevel_icon_manager_name) {
			WARN_PRINT("xdg-toplevel-icon protocol not found! Cannot set window icon.");
		}
	}

	if (!registry.xdg_activation) {
		WARN_PRINT("Can't obtain the XDG activation global. Attention requesting won't work!");
	}

#ifndef DBUS_ENABLED
	if (!registry.wp_idle_inhibit_manager) {
		WARN_PRINT("Can't obtain the idle inhibition manager. The screen might turn off even after calling screen_set_keep_on()!");
	}
#endif // DBUS_ENABLED

	if (!registry.wp_fifo_manager_name) {
		WARN_PRINT("FIFO protocol not found! Frame pacing will be degraded.");
	}

	// Wait for seat capabilities.
	// TODO: Async?
	wl_display_roundtrip(wl_display);

	cursor_theme_name = OS::get_singleton()->get_environment("XCURSOR_THEME");

	unscaled_cursor_size = OS::get_singleton()->get_environment("XCURSOR_SIZE").to_int();
	if (unscaled_cursor_size <= 0) {
		print_verbose("Detected invalid cursor size preference, defaulting to 24.");
		unscaled_cursor_size = 24;
	}

	// NOTE: The scale is useful here as it might've been updated by _update_scale.
	bool cursor_theme_loaded = _load_cursor_theme(unscaled_cursor_size * cursor_scale);

	if (!cursor_theme_loaded) {
		return ERR_CANT_CREATE;
	}

	// Update the cursor.
	cursor_set_shape(DisplayServerEnums::CURSOR_ARROW);

	events_thread.start(_poll_events_thread, &thread_data);

	initialized = true;
	return OK;
}

void WaylandThread::cursor_set_visible(bool p_visible) {
	cursor_visible = p_visible;

	for (struct wl_seat *wl_seat : registry.wl_seats) {
		SeatState *ss = wl_seat_get_seat_state(wl_seat);
		ERR_FAIL_NULL(ss);

		seat_state_update_cursor(ss);
	}
}

void WaylandThread::cursor_set_shape(DisplayServerEnums::CursorShape p_cursor_shape) {
	cursor_shape = p_cursor_shape;

	for (struct wl_seat *wl_seat : registry.wl_seats) {
		SeatState *ss = wl_seat_get_seat_state(wl_seat);
		ERR_FAIL_NULL(ss);

		seat_state_update_cursor(ss);
	}
}

void WaylandThread::cursor_shape_set_custom_image(DisplayServerEnums::CursorShape p_cursor_shape, Ref<Image> p_image, const Point2i &p_hotspot) {
	ERR_FAIL_COND(p_image.is_null());

	Size2i image_size = p_image->get_size();

	// NOTE: The stride is the width of the image in bytes.
	unsigned int image_stride = image_size.width * 4;
	unsigned int data_size = image_stride * image_size.height;

	// We need a shared memory object file descriptor in order to create a
	// wl_buffer through wl_shm.
	int fd = WaylandThread::_allocate_shm_file(data_size);
	ERR_FAIL_COND(fd == -1);

	CustomCursor &cursor = custom_cursors[p_cursor_shape];
	cursor.hotspot = p_hotspot;

	if (cursor.wl_buffer) {
		// Clean up the old Wayland buffer.
		wl_buffer_destroy(cursor.wl_buffer);
	}

	if (cursor.buffer_data) {
		// Clean up the old buffer data.
		munmap(cursor.buffer_data, cursor.buffer_data_size);
	}

	cursor.buffer_data = (uint32_t *)mmap(nullptr, data_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	cursor.buffer_data_size = data_size;

	// Create the Wayland buffer.
	struct wl_shm_pool *wl_shm_pool = wl_shm_create_pool(registry.wl_shm, fd, data_size);
	// TODO: Make sure that WL_SHM_FORMAT_ARGB8888 format is supported. It
	// technically isn't garaunteed to be supported, but I think that'd be a
	// pretty unlikely thing to stumble upon.
	cursor.wl_buffer = wl_shm_pool_create_buffer(wl_shm_pool, 0, image_size.width, image_size.height, image_stride, WL_SHM_FORMAT_ARGB8888);
	wl_shm_pool_destroy(wl_shm_pool);

	// Fill the cursor buffer with the image data.
	for (unsigned int index = 0; index < (unsigned int)(image_size.width * image_size.height); index++) {
		int row_index = std::floor(index / image_size.width);
		int column_index = (index % int(image_size.width));

		cursor.buffer_data[index] = p_image->get_pixel(column_index, row_index).to_argb32();

		// Wayland buffers, unless specified, require associated alpha, so we'll just
		// associate the alpha in-place.
		uint8_t *pixel_data = (uint8_t *)&cursor.buffer_data[index];
		pixel_data[0] = pixel_data[0] * pixel_data[3] / 255;
		pixel_data[1] = pixel_data[1] * pixel_data[3] / 255;
		pixel_data[2] = pixel_data[2] * pixel_data[3] / 255;
	}
}

void WaylandThread::cursor_shape_clear_custom_image(DisplayServerEnums::CursorShape p_cursor_shape) {
	if (custom_cursors.has(p_cursor_shape)) {
		CustomCursor cursor = custom_cursors[p_cursor_shape];
		custom_cursors.erase(p_cursor_shape);

		if (cursor.wl_buffer) {
			wl_buffer_destroy(cursor.wl_buffer);
		}

		if (cursor.buffer_data) {
			munmap(cursor.buffer_data, cursor.buffer_data_size);
		}
	}
}

void WaylandThread::window_set_ime_active(const bool p_active, DisplayServerEnums::WindowID p_window_id) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->wp_text_input && ss->ime_enabled) {
		if (p_active) {
			ss->ime_active = true;
			zwp_text_input_v3_enable(ss->wp_text_input);
			zwp_text_input_v3_set_cursor_rectangle(ss->wp_text_input, ss->ime_rect.position.x, ss->ime_rect.position.y, ss->ime_rect.size.x, ss->ime_rect.size.y);
		} else {
			ss->ime_active = false;
			ss->ime_text = String();
			ss->ime_text_commit = String();
			ss->ime_cursor = Vector2i();
			zwp_text_input_v3_disable(ss->wp_text_input);
		}
		zwp_text_input_v3_commit(ss->wp_text_input);
	}
}

void WaylandThread::window_set_ime_position(const Point2i &p_pos, DisplayServerEnums::WindowID p_window_id) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->wp_text_input && ss->ime_enabled) {
		WindowState *ws = window_get_state(p_window_id);
		double scale = ws ? window_state_get_scale_factor(ws) : 1.0;
		Point2i logical_pos = scale_vector2i(p_pos, 1.0 / scale);
		ss->ime_rect = Rect2i(logical_pos, Size2i(1, 10));
		zwp_text_input_v3_set_cursor_rectangle(ss->wp_text_input, ss->ime_rect.position.x, ss->ime_rect.position.y, ss->ime_rect.size.x, ss->ime_rect.size.y);
		zwp_text_input_v3_commit(ss->wp_text_input);
	}
}

int WaylandThread::keyboard_get_layout_count() const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->xkb_keymap) {
		return xkb_keymap_num_layouts(ss->xkb_keymap);
	}

	return 0;
}

int WaylandThread::keyboard_get_current_layout_index() const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		return ss->current_layout_index;
	}

	return 0;
}

void WaylandThread::keyboard_set_current_layout_index(int p_index) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		ss->current_layout_index = p_index;
	}
}

String WaylandThread::keyboard_get_layout_name(int p_index) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->xkb_keymap) {
		return String::utf8(xkb_keymap_layout_get_name(ss->xkb_keymap, p_index));
	}

	return "";
}

Key WaylandThread::keyboard_get_key_from_physical(Key p_key) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->xkb_state) {
		Key modifiers = p_key & KeyModifierMask::MODIFIER_MASK;
		Key keycode_no_mod = p_key & KeyModifierMask::CODE_MASK;

		xkb_keycode_t xkb_keycode = KeyMappingXKB::get_xkb_keycode(keycode_no_mod);
		Key key = KeyMappingXKB::get_keycode(xkb_state_key_get_one_sym(ss->xkb_state, xkb_keycode));
		return (Key)(key | modifiers);
	}

	return p_key;
}

Key WaylandThread::keyboard_get_label_from_physical(Key p_key) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss && ss->xkb_state) {
		Key modifiers = p_key & KeyModifierMask::MODIFIER_MASK;
		Key keycode_no_mod = p_key & KeyModifierMask::CODE_MASK;

		xkb_keycode_t xkb_keycode = KeyMappingXKB::get_xkb_keycode(keycode_no_mod);
		xkb_keycode_t xkb_keysym = xkb_state_key_get_one_sym(ss->xkb_state, xkb_keycode);
		char32_t chr = xkb_keysym_to_utf32(xkb_keysym_to_upper(xkb_keysym));
		if (chr != 0) {
			String keysym = String::chr(chr);
			Key key = fix_key_label(keysym[0], KeyMappingXKB::get_keycode(xkb_keysym));
			return (Key)(key | modifiers);
		}
	}

	return p_key;
}

void WaylandThread::keyboard_echo_keys() {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		seat_state_echo_keys(ss);
	}
}

void WaylandThread::selection_set_text(const String &p_text) {
	_selection_set_data(p_text.to_utf8_buffer(), false);
}

void WaylandThread::selection_set_image(const Vector<uint8_t> &p_png_data) {
	_selection_set_data(p_png_data, true);
}

void WaylandThread::_selection_set_data(const Vector<uint8_t> &p_data, bool p_is_image) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (registry.wl_data_device_manager == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set selection, wl_data_device_manager global not available.");
		return;
	}

	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set selection, current seat not set.");
		return;
	}

	if (ss->wl_data_device == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set selection, seat doesn't have wl_data_device.");
		return;
	}

	ss->selection_data = p_data;
	ss->selection_data_is_image = p_is_image;

	if (ss->wl_data_source_selection != nullptr) {
		wl_data_source_destroy(ss->wl_data_source_selection);
		ss->wl_data_source_selection = nullptr;
	}

	ss->wl_data_source_selection = wl_data_device_manager_create_data_source(registry.wl_data_device_manager);
	wl_data_source_add_listener(ss->wl_data_source_selection, &wl_data_source_listener, ss);
	if (p_is_image) {
		wl_data_source_offer(ss->wl_data_source_selection, "image/png");
	} else {
		wl_data_source_offer(ss->wl_data_source_selection, "text/plain;charset=utf-8");
		wl_data_source_offer(ss->wl_data_source_selection, "text/plain");
	}

	// TODO: Implement a good way of getting the latest serial from the user.
	wl_data_device_set_selection(ss->wl_data_device, ss->wl_data_source_selection, MAX(ss->pointer_data.button_serial, ss->last_key_pressed_serial));

	// Wait for the message to get to the server before continuing, otherwise the
	// clipboard update might come with a delay.
	wl_display_roundtrip(wl_display);
}

bool WaylandThread::selection_has_mime(const String &p_mime) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't get selection, current seat not set.");
		return false;
	}

	OfferState *os = wl_data_offer_get_offer_state(ss->wl_data_offer_selection);
	if (!os) {
		return false;
	}

	return os->mime_types.has(p_mime);
}

Vector<uint8_t> WaylandThread::selection_get_mime(const String &p_mime) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);
	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't get selection, current seat not set.");
		return Vector<uint8_t>();
	}

	if (ss->wl_data_source_selection) {
		// We have a source so the stuff we're pasting is ours. We'll have to pass the
		// data directly or we'd stall waiting for Godot (ourselves) to send us the
		// data :P

		OfferState *os = wl_data_offer_get_offer_state(ss->wl_data_offer_selection);
		ERR_FAIL_NULL_V(os, Vector<uint8_t>());

		if (os->mime_types.has(p_mime)) {
			// All righty, we're offering this type. Let's just return the data as is.
			return ss->selection_data;
		}

		// ... we don't offer that type. Oh well.
		return Vector<uint8_t>();
	}

	return _wl_data_offer_read(wl_display, p_mime.utf8().get_data(), ss->wl_data_offer_selection);
}

bool WaylandThread::primary_has_mime(const String &p_mime) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't get selection, current seat not set.");
		return false;
	}

	OfferState *os = wp_primary_selection_offer_get_offer_state(ss->wp_primary_selection_offer);
	if (!os) {
		return false;
	}

	return os->mime_types.has(p_mime);
}

Vector<uint8_t> WaylandThread::primary_get_mime(const String &p_mime) const {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);
	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't get primary, current seat not set.");
		return Vector<uint8_t>();
	}

	if (ss->wp_primary_selection_source) {
		// We have a source so the stuff we're pasting is ours. We'll have to pass the
		// data directly or we'd stall waiting for Godot (ourselves) to send us the
		// data :P

		OfferState *os = wp_primary_selection_offer_get_offer_state(ss->wp_primary_selection_offer);
		ERR_FAIL_NULL_V(os, Vector<uint8_t>());

		if (os->mime_types.has(p_mime)) {
			// All righty, we're offering this type. Let's just return the data as is.
			return ss->primary_data;
		}

		// ... we don't offer that type. Oh well.
		return Vector<uint8_t>();
	}

	return _wp_primary_selection_offer_read(wl_display, p_mime.utf8().get_data(), ss->wp_primary_selection_offer);
}

void WaylandThread::primary_set_text(const String &p_text) {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (registry.wp_primary_selection_device_manager == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set primary, protocol not available.");
		return;
	}

	if (ss == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set primary, current seat not set.");
		return;
	}

	if (ss->wp_primary_selection_device == nullptr) {
		DEBUG_LOG_WAYLAND_THREAD("Couldn't set primary selection, seat doesn't have wp_primary_selection_device.");
		return;
	}

	ss->primary_data = p_text.to_utf8_buffer();

	if (ss->wp_primary_selection_source != nullptr) {
		zwp_primary_selection_source_v1_destroy(ss->wp_primary_selection_source);
		ss->wp_primary_selection_source = nullptr;
	}

	ss->wp_primary_selection_source = zwp_primary_selection_device_manager_v1_create_source(registry.wp_primary_selection_device_manager);
	zwp_primary_selection_source_v1_add_listener(ss->wp_primary_selection_source, &wp_primary_selection_source_listener, ss);
	zwp_primary_selection_source_v1_offer(ss->wp_primary_selection_source, "text/plain;charset=utf-8");
	zwp_primary_selection_source_v1_offer(ss->wp_primary_selection_source, "text/plain");

	// TODO: Implement a good way of getting the latest serial from the user.
	zwp_primary_selection_device_v1_set_selection(ss->wp_primary_selection_device, ss->wp_primary_selection_source, MAX(ss->pointer_data.button_serial, ss->last_key_pressed_serial));

	// Wait for the message to get to the server before continuing, otherwise the
	// clipboard update might come with a delay.
	wl_display_roundtrip(wl_display);
}

bool WaylandThread::supports_hdr() const {
	ColorManagementState *color_state = wp_color_manager_get_state(registry.wp_color_manager);
	if (!color_state) {
		return false;
	}

	return color_state->supports_hdr;
}

void WaylandThread::commit_surfaces() {
	for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : windows) {
		wl_surface_commit(pair.value.wl_surface);
	}
}

void WaylandThread::set_frame() {
	frame = true;
}

bool WaylandThread::get_reset_frame() {
	bool old_frame = frame;
	frame = false;

	return old_frame;
}

// Wraps around `wl_display_dispatch_pending`. Judging from the docs, this
// should work pretty much like `wl_display_dispatch_timeout`, which is only
// available on somewhat recent versions of libwayland.
//
// This implementation is NOT based on libwayland's code.
int WaylandThread::wait_events(int p_timeout_ms) {
	struct pollfd poll_fd;
	poll_fd.fd = wl_display_get_fd(wl_display);
	poll_fd.events = POLLIN | POLLHUP;

	while (wl_display_prepare_read(wl_display) != 0) {
		// Event queue got already something.
		return wl_display_dispatch_pending(wl_display);
	}

	wl_display_flush(wl_display);

	// Wait for the event file descriptor to have new data.
	poll(&poll_fd, 1, p_timeout_ms);

	if (poll_fd.revents | POLLIN) {
		// Load the queues with fresh new data.
		wl_display_read_events(wl_display);
	} else {
		// Oh well... Stop signaling that we want to read.
		wl_display_cancel_read(wl_display);

		// We've got no new events :(
		return 0;
	}

	// Let's try dispatching now...
	return wl_display_dispatch_pending(wl_display);
}

// Dispatches events until a frame event is received, a window is reported as
// suspended or the timeout expires.
bool WaylandThread::wait_frame_suspend_ms(int p_timeout) {
	// This is a bit of a chicken and egg thing... Looks like the main event loop
	// has to call its rightfully forever-blocking poll right in between
	// `wl_display_prepare_read` and `wl_display_read`. This means, that it will
	// basically be guaranteed to stay stuck in a "prepare read" state, where it
	// will block any other attempt at reading the display fd, such as ours. The
	// solution? Let's make sure the mutex is locked (it should)...
	MutexLock mutex_lock(mutex);

	if (is_suspended()) {
		return false;
	}

	if (frame) {
		frame = false;
		return true;
	}

	ERR_FAIL_COND_V(Thread::get_caller_id() == events_thread.get_id(), false);

	// ...and unblock the main thread with a roundtrip!
	wl_display_roundtrip(wl_display);

	if (is_suspended()) {
		// All windows are suspended! The compositor is telling us _explicitly_ that
		// we don't need to draw, without letting us guess through the frame event's
		// timing and stuff like that. Our job here is done.
		return false;
	}

	if (frame) {
		// We already have a frame! Probably it got there while the caller locked :D
		frame = false;
		return true;
	}

	for (int remaining_ms = p_timeout; remaining_ms > 0;) {
		int begin_ms = OS::get_singleton()->get_ticks_msec();

		wait_events(remaining_ms);

		_wl_display_check_error(wl_display);

		if (is_suspended()) {
			return false;
		}

		if (frame) {
			frame = false;
			return true;
		}

		remaining_ms -= OS::get_singleton()->get_ticks_msec() - begin_ms;
	}

	DEBUG_LOG_WAYLAND_THREAD("Frame timeout.");
	return false;
}

uint64_t WaylandThread::window_get_last_frame_time(DisplayServerEnums::WindowID p_window_id) const {
	ERR_FAIL_COND_V(!windows.has(p_window_id), false);
	return windows[p_window_id].last_frame_time;
}

bool WaylandThread::window_is_suspended(DisplayServerEnums::WindowID p_window_id) const {
	ERR_FAIL_COND_V(!windows.has(p_window_id), false);
	return windows[p_window_id].suspended;
}

bool WaylandThread::is_fifo_available() const {
	return registry.wp_fifo_manager_name != 0;
}

void WaylandThread::main_loop_callback() {
	SeatState *ss = wl_seat_get_seat_state(wl_seat_current);

	if (ss) {
		seat_state_echo_keys(ss);

		// We need to wait a commit before "finalizing" the "legacy warp" hack. This
		// callback is called *after* a commit, but we don't know when the warp
		// request has been made, so we first wait one commit, then "finalize" on the
		// next. Additionally, we also wait for the pointer to be locked, as otherwise
		// it's not guaranteed for the position hint to even be acknowledged, AFAICT.
		if (ss->constraint_warping && ss->pointer_locked) {
			if (ss->constraint_warp_committed) {
				PointerConstraint old_constraint = pointer_constraint;
				pointer_set_constraint(PointerConstraint::NONE);
				pointer_set_constraint(old_constraint);

				ss->constraint_warping = false;
				ss->constraint_warp_committed = false;
			} else {
				ss->constraint_warp_committed = true;
			}
		}
	}
}

bool WaylandThread::is_suspended() const {
	for (const KeyValue<DisplayServerEnums::WindowID, WindowState> &E : windows) {
		if (!E.value.suspended) {
			return false;
		}
	}

	return true;
}

bool WaylandThread::window_wait_ready(DisplayServerEnums::WindowID p_window_id, int p_timeout_ms) {
	MutexLock mutex_lock(mutex);

	WindowState *ws = windows.getptr(p_window_id);
	ERR_FAIL_NULL_V(ws, false);

	if (ws->ready) {
		return true;
	}

	// See _poll_events_thread.
	ERR_FAIL_COND_V(Thread::get_caller_id() == events_thread.get_id(), ws->ready);

	// Unlock the thread.
	wl_display_roundtrip(wl_display);

	if (ws->ready) {
		return true;
	}

	for (int remaining_ms = p_timeout_ms; remaining_ms > 0;) {
		int begin_ms = OS::get_singleton()->get_ticks_msec();

		wait_events(remaining_ms);

		_wl_display_check_error(wl_display);

		if (ws->ready) {
			return true;
		}

		remaining_ms -= OS::get_singleton()->get_ticks_msec() - begin_ms;
	}

	return false;
}

struct godot_embedding_compositor *WaylandThread::get_embedding_compositor() {
	return registry.godot_embedding_compositor;
}

ProcessID WaylandThread::embedded_compositor_get_focused_pid() {
	EmbeddingCompositorState *ecomp_state = godot_embedding_compositor_get_state(registry.godot_embedding_compositor);
	ERR_FAIL_NULL_V(ecomp_state, -1);

	return ecomp_state->focused_pid;
}

void WaylandThread::destroy() {
	if (!initialized) {
		return;
	}

	if (wl_display && events_thread.is_started()) {
		thread_data.thread_done.set();

		// By sending a roundtrip message we're unblocking the polling thread so that
		// it can realize that it's done and also handle every event that's left.
		wl_display_roundtrip(wl_display);

		events_thread.wait_to_finish();
	}

	if (!windows.is_empty()) {
		WARN_PRINT("Display server did not destroy all windows!");
		// Destroy all remaining windows.
		// FIXME: This code does not delete popups in order and might cause protocol
		// errors, as all the popup tree tracking and signaling is done in the display
		// server. We should figure whether the Wayland thread is the sole responsible
		// for cleanup.
		LocalVector<DisplayServerEnums::WindowID> window_ids;
		for (KeyValue<DisplayServerEnums::WindowID, WindowState> &pair : windows) {
			print_verbose(vformat("Window %d still allocated", pair.key));
			window_ids.push_back(pair.key);
		}

		for (LocalVector<DisplayServerEnums::WindowID>::Iterator E = window_ids.end(); E != window_ids.begin(); --E) {
			window_destroy(*E);
		}
	}

	// We can't iterate directly on `global_names` as it gets mutated by the global
	// remove handler.
	LocalVector<uint32_t> global_names_to_delete;
	for (uint32_t name : registry.global_names) {
		global_names_to_delete.push_back(name);
	}

	for (uint32_t name : global_names_to_delete) {
		_wl_registry_on_global_remove(wl_registry_get_user_data(wl_registry), wl_registry, name);
	}

	if (wl_cursor_theme) {
		wl_cursor_theme_destroy(wl_cursor_theme);
	}

	if (wl_registry) {
		wl_registry_destroy(wl_registry);
	}

	wl_display_roundtrip(wl_display);

	if (wl_display) {
		wl_display_disconnect(wl_display);
	}
}

#endif // WAYLAND_ENABLED
