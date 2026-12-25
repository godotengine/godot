/**************************************************************************/
/*  wayland_embedder.h                                                    */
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

#ifdef WAYLAND_ENABLED

#ifdef TOOLS_ENABLED

#include "protocol/wayland.gen.h"

// Keep wayland protocol included first.

#include "protocol/color_management.gen.h"
#include "protocol/commit_timing_v1.gen.h"
#include "protocol/cursor_shape.gen.h"
#include "protocol/fifo_v1.gen.h"
#include "protocol/fractional_scale.gen.h"
#include "protocol/godot_embedding_compositor.gen.h"
#include "protocol/idle_inhibit.gen.h"
#include "protocol/linux_dmabuf_v1.gen.h"
#include "protocol/linux_drm_syncobj_v1.gen.h"
#include "protocol/linux_explicit_synchronization_unstable_v1.gen.h"
#include "protocol/pointer_constraints.gen.h"
#include "protocol/pointer_gestures.gen.h"
#include "protocol/pointer_warp.gen.h"
#include "protocol/primary_selection.gen.h"
#include "protocol/relative_pointer.gen.h"
#include "protocol/tablet.gen.h"
#include "protocol/tearing_control_v1.gen.h"
#include "protocol/text_input.gen.h"
#include "protocol/viewporter.gen.h"
#include "protocol/wayland-drm.gen.h"
#include "protocol/wayland.gen.h"
#include "protocol/xdg_activation.gen.h"
#include "protocol/xdg_decoration.gen.h"
#include "protocol/xdg_foreign_v1.gen.h"
#include "protocol/xdg_foreign_v2.gen.h"
#include "protocol/xdg_shell.gen.h"
#include "protocol/xdg_system_bell.gen.h"
#include "protocol/xdg_toplevel_icon.gen.h"

#include "core/io/dir_access.h"
#include "core/os/thread.h"
#include "core/templates/a_hash_map.h"
#include "core/templates/pooled_list.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// TODO: Consider resizing the ancillary buffer dynamically.
#define EMBED_ANCILLARY_BUF_SIZE 4096

// LCC and Wayland headers define INVALID_ID as a C macro, which breaks C++ class members.
#ifdef INVALID_ID
#undef INVALID_ID
#endif

class WaylandEmbedder {
	enum class ProxyDirection {
		CLIENT,
		COMPOSITOR,
	};

	enum class MessageStatus {
		HANDLED,
		UNHANDLED,
		INVALID,
		ERROR,
	};

	struct msg_info {
		uint32_t raw_id = 0;
		uint16_t size = 0;
		uint16_t opcode = 0;

		pid_t pid = 0;

		ProxyDirection direction = ProxyDirection::CLIENT;

		constexpr size_t words() const { return (size / sizeof(uint32_t)); }
	};

	struct WaylandObjectData {
		virtual ~WaylandObjectData() = default;
	};

	struct WaylandObject {
		const struct wl_interface *interface = nullptr;
		int version = 0;

		// Inert, awaiting confirmation from server.
		bool destroyed = false;

		// Other objects might depend on it and must not be destroyed.
		bool shared = false;

		WaylandObjectData *data = nullptr;
	};

	struct WaylandDrmGlobalData : WaylandObjectData {
		String device;
		LocalVector<uint32_t> formats;
		bool authenticated;
		uint32_t capabilities;
	};

	struct WaylandShmGlobalData : WaylandObjectData {
		LocalVector<uint32_t> formats;
	};

	struct Client {
		struct GlobalIdInfo {
#if defined(__e2k__)
			// LCC fails to resolve forward references to class members in default initializers.
			uint32_t id = 0;
#else
			uint32_t id = INVALID_ID;
#endif
			List<uint32_t>::Element *history_elem = nullptr;

			GlobalIdInfo() = default;
			GlobalIdInfo(uint32_t p_id, List<uint32_t>::Element *p_history_elem) :
					id(p_id), history_elem(p_history_elem) {}
		};

		WaylandEmbedder *embedder = nullptr;

		int socket = -1;

		// NOTE: PIDs are not unique per client!
		pid_t pid = 0;

		// FIXME: Names suck.
		AHashMap<uint32_t, HashSet<uint32_t>> registry_globals_instances;
		HashSet<uint32_t> wl_registry_instances;

		List<uint32_t> global_id_history;
		AHashMap<uint32_t, GlobalIdInfo> global_ids;
		AHashMap<uint32_t, uint32_t> local_ids;

		// Objects with no equivalent on the real compositor.
		AHashMap<uint32_t, WaylandObject> fake_objects;

		// Objects which mirror events of a global object.
		AHashMap<uint32_t, WaylandObject> global_instances;

#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t embedded_client_id = 0;
		uint32_t embedded_window_id = 0;
#else
		uint32_t embedded_client_id = INVALID_ID;
		uint32_t embedded_window_id = INVALID_ID;
#endif

		List<int> fds;

		// Clients obviously expect properly packed server IDs, so we need to allocate
		// them somehow. This approach mimics the one used in PooledList.
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t allocated_server_ids = 0;
#else
		uint32_t allocated_server_ids = INVALID_ID;
#endif
		LocalVector<uint32_t> free_server_ids;

		uint32_t get_global_id(uint32_t p_local_id) const { return global_ids.has(p_local_id) ? global_ids[p_local_id].id : INVALID_ID; }

		// TODO: Add a LocalObjectHandle version.
		uint32_t get_local_id(uint32_t p_global_id) const { return local_ids.has(p_global_id) ? local_ids[p_global_id] : INVALID_ID; }

		uint32_t allocate_server_id();
		WaylandObject *get_object(uint32_t p_local_id);
		Error delete_object(uint32_t p_local_id);

		Error bind_global_id(uint32_t p_global_id, uint32_t p_local_id);

		uint32_t new_object(uint32_t p_local_id, const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);
		uint32_t new_server_object(uint32_t p_global_id, const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);
		WaylandObject *new_fake_object(uint32_t p_local_id, const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);
		WaylandObject *new_global_instance(uint32_t p_local_id, uint32_t p_global_id, const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);

		// TODO: Generate all this stuff with a custom scanner.

		Error send_wl_display_delete_id(uint32_t wl_display, uint32_t id);
		Error send_wl_display_error(uint32_t wl_display, uint32_t object_id, uint32_t code, String &message);

		Error send_wl_registry_global(uint32_t wl_registry, uint32_t name, const char *interface, uint32_t version);
		Error send_wl_registry_global_remove(uint32_t wl_registry, uint32_t name);

		Error send_wl_keyboard_enter(uint32_t wl_keyboard, uint32_t serial, uint32_t surface, struct wl_array *keys);
		Error send_wl_keyboard_leave(uint32_t wl_keyboard, uint32_t serial, uint32_t surface);
		Error send_wl_keyboard_modifiers(uint32_t wl_keyboard, uint32_t serial, uint32_t mods_depressed, uint32_t mods_latched, uint32_t mods_locked, uint32_t group);

		Error send_wl_shm_format(uint32_t wl_shm, uint32_t format);

		Error send_zwp_tablet_seat_v2_tablet_added(uint32_t zwp_tablet_seat_v2, uint32_t id);
		Error send_zwp_tablet_seat_v2_tool_added(uint32_t zwp_tablet_seat_v2, uint32_t id);
		Error send_zwp_tablet_tool_v2_proximity_in(uint32_t zwp_tablet_tool_v2, uint32_t serial, uint32_t tablet, uint32_t surface);

		Error send_xdg_surface_configure(uint32_t xdg_surface, uint32_t serial);

		Error send_xdg_toplevel_configure(uint32_t xdg_toplevel, uint32_t width, uint32_t height, struct wl_array *states);
		Error send_xdg_toplevel_close(uint32_t xdg_toplevel);

		Error send_xdg_popup_configure(uint32_t xdg_popup, uint32_t x, uint32_t y, uint32_t width, uint32_t height);

		Error send_wl_drm_device(uint32_t wl_drm, String &name);
		Error send_wl_drm_format(uint32_t wl_drm, uint32_t format);
		Error send_wl_drm_authenticated(uint32_t wl_drm);
		Error send_wl_drm_capabilities(uint32_t wl_drm, uint32_t capabilities);

		Error send_godot_embedding_compositor_client(uint32_t godot_embedding_compositor, uint32_t client, uint32_t p_pid);
		Error send_godot_embedded_client_disconnected(uint32_t godot_embedded_client);
		Error send_godot_embedded_client_window_embedded(uint32_t godot_embedded_client);
		Error send_godot_embedded_client_window_focus_in(uint32_t godot_embedded_client);
		Error send_godot_embedded_client_window_focus_out(uint32_t godot_embedded_client);

		Error handle_wl_drm_bind(uint32_t p_id, WaylandDrmGlobalData *p_state);
	};

	// Local IDs are a mess to handle as they strictly depend on their client of
	// origin. This wrapper helps with that.
	class LocalObjectHandle {
		Client *client = nullptr;
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t local_id = 0;
#else
		uint32_t local_id = INVALID_ID;
#endif

	public:
		constexpr LocalObjectHandle() = default;

		constexpr LocalObjectHandle(Client *p_client, uint32_t p_id) :
				client(p_client), local_id(p_id) {}

		void invalidate() {
			client = nullptr;
			local_id = INVALID_ID;
		}
		constexpr bool is_valid() const { return client != nullptr && local_id != INVALID_ID; }

		WaylandObject *get() { return is_valid() ? client->get_object(local_id) : nullptr; }
		constexpr Client *get_client() const { return client; }
		constexpr uint32_t get_local_id() const { return local_id; }
		uint32_t get_global_id() const { return (is_valid() && client->global_ids.has(local_id)) ? client->global_ids[local_id].id : INVALID_ID; }
	};

	struct WaylandSeatInstanceData : WaylandObjectData {
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_keyboard_id = 0;
		uint32_t wl_pointer_id = 0;
		uint32_t wl_touch_id = 0;
#else
		uint32_t wl_keyboard_id = INVALID_ID;
		uint32_t wl_pointer_id = INVALID_ID;
		uint32_t wl_touch_id = INVALID_ID;
#endif
	};

	struct WaylandSeatGlobalData : WaylandObjectData {
		uint32_t capabilities = 0;
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t pointed_surface_id = 0;
		uint32_t focused_surface_id = 0;
#else
		uint32_t pointed_surface_id = INVALID_ID;
		uint32_t focused_surface_id = INVALID_ID;
#endif
		// Keyboard stuff.
		uint32_t mods_depressed = 0;
		uint32_t mods_latched = 0;
		uint32_t mods_locked = 0;
		uint32_t group = 0;
	};

	struct WaylandKeyboardData : WaylandObjectData {
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_seat_id = 0;
#else
		uint32_t wl_seat_id = INVALID_ID;
#endif
	};

	struct WaylandPointerData : WaylandObjectData {
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_seat_id = 0;
#else
		uint32_t wl_seat_id = INVALID_ID;
#endif
	};

	struct WaylandTouchData : WaylandObjectData {
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_seat_id = 0;
#else
		uint32_t wl_seat_id = INVALID_ID;
#endif
		int touch_point_count = 0;
	};

	struct WaylandSurfaceData : WaylandObjectData {
		Client *client = nullptr;
		LocalObjectHandle role_object_handle;
	};

	struct XdgSurfaceData : WaylandObjectData {
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_surface_id = 0;
#else
		uint32_t wl_surface_id = INVALID_ID;
#endif
	};

	struct WaylandSubsurfaceData : WaylandObjectData {
		Point2i position;
	};

	struct XdgToplevelData : WaylandObjectData {
		LocalObjectHandle xdg_surface_handle;
		LocalObjectHandle parent_handle;
#if defined(__e2k__)
		// LCC fails to resolve forward references to class members in default initializers.
		uint32_t wl_subsurface_id = 0;
#else
		uint32_t wl_subsurface_id = INVALID_ID;
#endif

		Size2i size;

		bool configured = false;

		constexpr bool is_embedded() const { return wl_subsurface_id != INVALID_ID; }
	};

	struct XdgPopupData : WaylandObjectData {
		LocalObjectHandle parent_handle;
	};

	struct XdgPositionerData : WaylandObjectData {
		Rect2i anchor_rect;
	};

	struct EmbeddedClientData : WaylandObjectData {
		Client *client = nullptr;
		bool disconnected = false;
	};

	struct TabletSeatData : WaylandObjectData {
		HashSet<uint32_t> tablets;

		uint32_t wl_seat_name = 0;

		LocalObjectHandle proximal_surface;
	};

	struct TabletData : WaylandObjectData {
		uint32_t seat_id = INVALID_ID;
	};

	struct TabletToolData : WaylandObjectData {
		uint32_t seat_id = INVALID_ID;
	};

	struct RegistryGlobalInfo {
		const struct wl_interface *interface = nullptr;
		uint32_t version = 0;
		uint32_t compositor_name = 0;

		// The specs requires for us to ignore requests for destroyed global
		// objects until all instances are gone, to avoid races.
		bool destroyed = false;
		int instance_counter = 0;

		// Key is version.
		HashMap<uint32_t, uint32_t> reusable_objects;

		WaylandObjectData *data = nullptr;
	};

	// These are the interfaces that the embedder understands and exposes. We do
	// not implement handlers for all of them (that's the point), but we need to
	// list them anyways to query their signatures at runtime, which include file
	// descriptors count. Additionally, even if we could go without specifying
	// them, having a "known good" list avoids unpleasant incompatibilities with
	// future compositors.
	const static constexpr struct wl_interface *interfaces[] = {
		// wayland
		&wl_buffer_interface,
		&wl_callback_interface,
		&wl_compositor_interface,
		&wl_data_device_interface,
		&wl_data_device_manager_interface,
		&wl_data_offer_interface,
		&wl_data_source_interface,
		&wl_display_interface,
		&wl_keyboard_interface,
		&wl_output_interface,
		&wl_pointer_interface,
		&wl_region_interface,
		&wl_registry_interface,
		&wl_seat_interface,
		//&wl_shell_interface, // Deprecated.
		//&wl_shell_surface_interface, // Deprecated.
		&wl_shm_interface,
		&wl_shm_pool_interface,
		&wl_subcompositor_interface,
		&wl_subsurface_interface,
		&wl_surface_interface,
		&wl_touch_interface,

		// xdg-shell
		&xdg_wm_base_interface,
		&xdg_positioner_interface,
		&xdg_surface_interface,
		&xdg_toplevel_interface,
		&xdg_popup_interface,

		// linux-dmabuf-v1
		&zwp_linux_dmabuf_v1_interface,
		&zwp_linux_buffer_params_v1_interface,
		&zwp_linux_dmabuf_feedback_v1_interface,

		// linux-explicit-synchronization-unstable-v1
		&zwp_linux_explicit_synchronization_v1_interface,
		&zwp_linux_surface_synchronization_v1_interface,
		&zwp_linux_buffer_release_v1_interface,

		// color-management
		&wp_color_manager_v1_interface,
		&wp_color_management_output_v1_interface,
		&wp_color_management_surface_v1_interface,
		&wp_color_management_surface_feedback_v1_interface,
		&wp_image_description_creator_icc_v1_interface,
		&wp_image_description_creator_params_v1_interface,
		&wp_image_description_v1_interface,
		&wp_image_description_info_v1_interface,

		// fractional-scale
		&wp_fractional_scale_manager_v1_interface,
		&wp_fractional_scale_v1_interface,

		// idle-inhibit
		&zwp_idle_inhibit_manager_v1_interface,
		&zwp_idle_inhibitor_v1_interface,

		// pointer-constraints
		&zwp_pointer_constraints_v1_interface,
		&zwp_locked_pointer_v1_interface,
		&zwp_confined_pointer_v1_interface,

		// pointer-gestures
		&zwp_pointer_gestures_v1_interface,
		&zwp_pointer_gesture_swipe_v1_interface,
		&zwp_pointer_gesture_pinch_v1_interface,
		&zwp_pointer_gesture_hold_v1_interface,

		// primary-selection
		&zwp_primary_selection_device_manager_v1_interface,
		&zwp_primary_selection_device_v1_interface,
		&zwp_primary_selection_offer_v1_interface,
		&zwp_primary_selection_source_v1_interface,

		// relative-pointer
		&zwp_relative_pointer_manager_v1_interface,
		&zwp_relative_pointer_v1_interface,

		// tablet
		// TODO: Needs some extra work
		&zwp_tablet_manager_v2_interface,
		&zwp_tablet_seat_v2_interface,
		&zwp_tablet_tool_v2_interface,
		&zwp_tablet_v2_interface,
		&zwp_tablet_pad_ring_v2_interface,
		&zwp_tablet_pad_strip_v2_interface,
		&zwp_tablet_pad_group_v2_interface,
		&zwp_tablet_pad_v2_interface,

		// text-input
		&zwp_text_input_v3_interface,
		&zwp_text_input_manager_v3_interface,

		// viewporter
		&wp_viewporter_interface,
		&wp_viewport_interface,

		// xdg-activation
		&xdg_activation_v1_interface,
		&xdg_activation_token_v1_interface,

		// xdg-decoration
		&zxdg_decoration_manager_v1_interface,
		&zxdg_toplevel_decoration_v1_interface,

		// xdg-foreign
		&zxdg_exporter_v1_interface,
		&zxdg_importer_v1_interface,

		// xdg-foreign-v1
		&zxdg_exporter_v1_interface,
		&zxdg_importer_v1_interface,

		// xdg-foreign-v2
		&zxdg_exporter_v2_interface,
		&zxdg_importer_v2_interface,

		// xdg-shell
		&xdg_wm_base_interface,
		&xdg_positioner_interface,
		&xdg_surface_interface,
		&xdg_toplevel_interface,
		&xdg_popup_interface,

		// xdg-system-bell
		&xdg_system_bell_v1_interface,

		// xdg-toplevel-icon-v1
		&xdg_toplevel_icon_manager_v1_interface,
		&xdg_toplevel_icon_v1_interface,

		// wp-cursor-shape-v1
		&wp_cursor_shape_manager_v1_interface,

		// wayland-drm
		&wl_drm_interface,

		// linux-drm-syncobj-v1
		&wp_linux_drm_syncobj_manager_v1_interface,
		&wp_linux_drm_syncobj_surface_v1_interface,
		&wp_linux_drm_syncobj_timeline_v1_interface,

		// fifo-v1
		&wp_fifo_manager_v1_interface,
		&wp_fifo_v1_interface,

		// commit-timing-v1
		&wp_commit_timing_manager_v1_interface,
		&wp_commit_timer_v1_interface,

		// tearing-control-v1
		&wp_tearing_control_manager_v1_interface,
		&wp_tearing_control_v1_interface,

		// pointer-warp-v1
		&wp_pointer_warp_v1_interface,

		// Our custom things.
		&godot_embedding_compositor_interface,
		&godot_embedded_client_interface,
	};

	// These interfaces will not be reported to embedded clients. This includes
	// stuff that interacts with toplevels or other emulated objects that would
	// have been filtered out manually anyways.
	HashSet<const struct wl_interface *> embedded_interface_deny_list = HashSet({
			&zxdg_decoration_manager_v1_interface,
			&zxdg_decoration_manager_v1_interface,
			&zxdg_exporter_v1_interface,
			&zxdg_exporter_v2_interface,
			&xdg_toplevel_icon_manager_v1_interface,
			&godot_embedding_compositor_interface,
	});

	static constexpr uint32_t INVALID_ID = 0;
	static constexpr uint32_t DISPLAY_ID = 1;
	// Global registry. All client registries actually mirror this one.
	static constexpr uint32_t REGISTRY_ID = 2;

	int proxy_socket = -1;
	int compositor_socket = -1;

	// NOTE: First element must be the listening socket! This allows us to process
	// it last, cleaning up closed sockets before it reuses their handles.
	LocalVector<struct pollfd> pollfds;

	// Key is socket.
	AHashMap<int, Client> clients;

	Client *main_client = nullptr;

	PooledList<WaylandObject> objects;
	// Proxies allocated by the compositor. Their ID starts from 0xff000000.
	LocalVector<WaylandObject> server_objects;

	uint32_t wl_compositor_id = 0;
	uint32_t wl_subcompositor_id = 0;
	uint32_t main_toplevel_id = 0;
	uint32_t xdg_wm_base_id = 0;

	// Global id to name
	HashMap<uint32_t, uint32_t> registry_globals_names;

	HashMap<uint32_t, RegistryGlobalInfo> registry_globals;
	uint32_t registry_globals_counter = 0;

	uint32_t godot_embedding_compositor_name = 0;

	LocalVector<uint32_t> wl_seat_names;

	Thread proxy_thread;

	List<int> compositor_fds;

	uint32_t serial_counter = 0;
	uint32_t configure_serial_counter = 0;

	uint32_t sync_callback_id = 0;

	Ref<DirAccess> runtime_dir;
	int lock_fd = -1;
	String socket_path;
	String socket_lock_path;

	LocalVector<uint32_t> msg_buf;
	LocalVector<uint8_t> ancillary_buf;

	SafeFlag thread_done;

	static size_t wl_array_word_offset(uint32_t p_size);
	const static struct wl_interface *wl_interface_from_string(const char *name, size_t size);
	static int wl_interface_get_destructor_opcode(const struct wl_interface *p_iface, uint32_t p_version);

	static Error send_raw_message(int p_socket, std::initializer_list<struct iovec> p_vecs, const LocalVector<int> &p_fds = LocalVector<int>());

	// Internal, do not use unless you know what you're doing.
	static Error send_raw_wayland_message(int p_socket, uint32_t p_id, uint32_t p_opcode, const uint32_t *p_args, const size_t p_args_words, bool p_log = true);

	static Error send_wayland_message(ProxyDirection p_direction, int p_socket, uint32_t p_id, const struct wl_interface &p_interface, uint32_t p_opcode, const LocalVector<union wl_argument> &p_args);

	// Utility aliases.

	// Closes the socket.
	static void socket_error(int p_socket, uint32_t p_object_id, uint32_t p_code, const String &p_message);

	// NOTE: Yes, in our case object arguments are actually uints for now.
	// Best way I found to reuse the Wayland stuff. Might need to make our
	// own eventually.
	static constexpr union wl_argument wl_arg_int(int32_t p_value) {
		union wl_argument arg = {};
		arg.i = p_value;
		return arg;
	}
	static constexpr union wl_argument wl_arg_uint(uint32_t p_value) {
		union wl_argument arg = {};
		arg.u = p_value;
		return arg;
	}
	static constexpr union wl_argument wl_arg_fixed(wl_fixed_t p_value) {
		union wl_argument arg = {};
		arg.f = p_value;
		return arg;
	}
	static constexpr union wl_argument wl_arg_string(const char *p_value) {
		union wl_argument arg = {};
		arg.s = p_value;
		return arg;
	}

	static const union wl_argument wl_arg_string(const String &p_value) {
		return wl_arg_string(p_value.utf8().get_data());
	}

	static constexpr union wl_argument wl_arg_object(uint32_t p_value) {
		union wl_argument arg = {};
		arg.u = p_value;
		return arg;
	}
	static constexpr union wl_argument wl_arg_new_id(uint32_t p_value) {
		union wl_argument arg = {};
		arg.n = p_value;
		return arg;
	}

	static constexpr union wl_argument wl_arg_array(struct wl_array *p_array) {
		union wl_argument arg = {};
		arg.a = p_array;
		return arg;
	}

	static Error send_raw_wayland_message(int p_socket, uint32_t p_id, uint32_t p_opcode, std::initializer_list<uint32_t> p_args) {
		return send_raw_wayland_message(p_socket, p_id, p_opcode, p_args.begin(), p_args.size());
	}

	static Error send_wayland_method(int p_socket, uint32_t p_id, const struct wl_interface &p_interface, uint32_t p_opcode, const LocalVector<union wl_argument> &p_args) {
		return send_wayland_message(ProxyDirection::COMPOSITOR, p_socket, p_id, p_interface, p_opcode, p_args);
	}

	static Error send_wayland_event(int p_socket, uint32_t p_id, const struct wl_interface &p_interface, uint32_t p_opcode, const LocalVector<union wl_argument> &p_args) {
		return send_wayland_message(ProxyDirection::CLIENT, p_socket, p_id, p_interface, p_opcode, p_args);
	}

	Error send_wl_subsurface_destroy(uint32_t wl_subsurface) {
		return send_wayland_method(compositor_socket, wl_subsurface, wl_subsurface_interface, WL_SUBSURFACE_DESTROY, {});
	}

	static String stringify_message_body(ProxyDirection p_direction, const struct wl_interface *p_interface, const struct wl_message *p_message, const uint32_t *body, size_t body_bytes, bool normalized = false);

	uint32_t new_object(const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);
	WaylandObject *new_server_object(uint32_t p_global_id, const struct wl_interface *p_interface, int p_version = 1, WaylandObjectData *p_data = nullptr);

	void poll_sockets();

	int allocate_global_id();

	bool global_surface_is_window(uint32_t p_global_surface_id);

	WaylandObject *get_object(uint32_t id);
	Error delete_object(uint32_t id);

	void cleanup_socket(int p_socket);

	void sync();

	uint32_t wl_registry_bind(uint32_t p_registry_id, uint32_t p_name, int p_version);

	void seat_name_enter_surface(uint32_t p_seat_name, uint32_t p_global_surface_id);
	void seat_name_leave_surface(uint32_t p_seat_name, uint32_t p_global_surface_id);

	MessageStatus handle_request(LocalObjectHandle p_object, uint32_t p_opcode, const uint32_t *msg_data, size_t msg_len);
	MessageStatus handle_event(uint32_t p_global_id, LocalObjectHandle p_local_handle, uint32_t p_opcode, const uint32_t *msg_data, size_t msg_len);

	void shutdown();

	bool handle_generic_msg(Client *client, const WaylandObject *p_object, const struct wl_message *message, const struct msg_info *info, uint32_t *buf, uint32_t instance_id = INVALID_ID);
	Error handle_msg_info(Client *client, const struct msg_info *info, uint32_t *buf, LocalVector<int> &r_fds_requested);
	Error handle_sock(int p_fd);
	void handle_fd(int p_fd, int p_revents);

	static void _thread_loop(void *p_data);

public:
	// Returns path to socket.
	Error init(bool debug = false);

	String get_socket_path() const { return socket_path; }

	~WaylandEmbedder();
};

#endif // TOOLS_ENABLED

#endif // WAYLAND_ENABLED
