/**************************************************************************/
/*  openxr_spatial_object_tracking.cpp                                    */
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

#include "openxr_spatial_object_tracking.h"

#include "../../openxr_api.h"
#include "openxr_spatial_entity_extension.h"

#include "core/config/project_settings.h"
#include "core/object/callable_mp.h"
#include "core/object/class_db.h"

////////////////////////////////////////////////////////////////////////////
// OpenXRSpatialCapabilityConfigurationObjectTracking

bool OpenXRSpatialCapabilityConfigurationObjectTracking::has_valid_configuration() const {
	OpenXRSpatialObjectTrackingCapability *capability = OpenXRSpatialObjectTrackingCapability::get_singleton();
	ERR_FAIL_NULL_V(capability, false);

	return capability->is_supported();
}

XrSpatialCapabilityConfigurationBaseHeaderEXT *OpenXRSpatialCapabilityConfigurationObjectTracking::get_configuration() {
	OpenXRSpatialObjectTrackingCapability *capability = OpenXRSpatialObjectTrackingCapability::get_singleton();
	ERR_FAIL_NULL_V(capability, nullptr);

	if (capability->is_supported()) {
		OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
		ERR_FAIL_NULL_V(se_extension, nullptr);

		enabled_components.clear();

		// Guaranteed components:
		enabled_components.push_back(XR_SPATIAL_COMPONENT_TYPE_BOUNDED_3D_EXT);

		// Optional components
		if (get_supports_object_semantic_labels()) {
			enabled_components.push_back(XR_SPATIAL_COMPONENT_TYPE_OBJECT_SEMANTIC_LABEL_EXT);
		}
		if (get_supports_keyboard_semantic_labels()) {
			enabled_components.push_back(XR_SPATIAL_COMPONENT_TYPE_KEYBOARD_SEMANTIC_LABEL_EXT);
		}
		if (get_supports_mouse_semantic_labels()) {
			enabled_components.push_back(XR_SPATIAL_COMPONENT_TYPE_MOUSE_SEMANTIC_LABEL_EXT);
		}

		// Set up our enabled components.
		config.enabledComponentCount = enabled_components.size();
		config.enabledComponents = enabled_components.ptr();

		// And return this.
		return (XrSpatialCapabilityConfigurationBaseHeaderEXT *)&config;
	}

	return nullptr;
}

bool OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_object_semantic_labels() {
	if (supports_object_semantic_labels == -1) {
		OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
		ERR_FAIL_NULL_V(se_extension, false);

		supports_object_semantic_labels = se_extension->supports_component_type(XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_EXT, XR_SPATIAL_COMPONENT_TYPE_OBJECT_SEMANTIC_LABEL_EXT) ? 1 : 0;
	}

	return supports_object_semantic_labels == 1;
}

bool OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_keyboard_semantic_labels() {
	if (supports_keyboard_semantic_labels == -1) {
		OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
		ERR_FAIL_NULL_V(se_extension, false);

		supports_keyboard_semantic_labels = se_extension->supports_component_type(XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_EXT, XR_SPATIAL_COMPONENT_TYPE_KEYBOARD_SEMANTIC_LABEL_EXT) ? 1 : 0;
	}

	return supports_keyboard_semantic_labels == 1;
}

bool OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_mouse_semantic_labels() {
	if (supports_mouse_semantic_labels == -1) {
		OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
		ERR_FAIL_NULL_V(se_extension, false);

		supports_mouse_semantic_labels = se_extension->supports_component_type(XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_EXT, XR_SPATIAL_COMPONENT_TYPE_MOUSE_SEMANTIC_LABEL_EXT) ? 1 : 0;
	}

	return supports_mouse_semantic_labels == 1;
}

void OpenXRSpatialCapabilityConfigurationObjectTracking::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_enabled_components"), &OpenXRSpatialCapabilityConfigurationObjectTracking::_get_enabled_components);
	ClassDB::bind_method(D_METHOD("supports_object_semantic_labels"), &OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_object_semantic_labels);
	ClassDB::bind_method(D_METHOD("supports_keyboard_semantic_labels"), &OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_keyboard_semantic_labels);
	ClassDB::bind_method(D_METHOD("supports_mouse_semantic_labels"), &OpenXRSpatialCapabilityConfigurationObjectTracking::get_supports_mouse_semantic_labels);
}

PackedInt64Array OpenXRSpatialCapabilityConfigurationObjectTracking::_get_enabled_components() const {
	PackedInt64Array components;

	for (const XrSpatialComponentTypeEXT &component_type : enabled_components) {
		components.push_back((int64_t)component_type);
	}

	return components;
}

////////////////////////////////////////////////////////////////////////////
// OpenXRSpatialComponentObjectSemanticLabelList

void OpenXRSpatialComponentObjectSemanticLabelList::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_semantic_label", "index"), &OpenXRSpatialComponentObjectSemanticLabelList::_get_semantic_label);

	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_UNCATEGORIZED);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_SOFA);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_BED);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_CHAIR);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_TABLE);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_LAMP);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_PLANT);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_DISPLAY_SCREEN);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_WALL_ART);
	BIND_ENUM_CONSTANT(OBJECT_SEMANTIC_LABEL_CABINET);
}

void OpenXRSpatialComponentObjectSemanticLabelList::set_capacity(uint32_t p_capacity) {
	semantic_label_data.resize(p_capacity);

	semantic_label_list.semanticLabelCount = uint32_t(semantic_label_data.size());
	semantic_label_list.semanticLabels = semantic_label_data.ptrw();
}

XrSpatialComponentTypeEXT OpenXRSpatialComponentObjectSemanticLabelList::get_component_type() const {
	return XR_SPATIAL_COMPONENT_TYPE_OBJECT_SEMANTIC_LABEL_EXT;
}

void *OpenXRSpatialComponentObjectSemanticLabelList::get_structure_data(void *p_next) {
	semantic_label_list.next = p_next;
	return &semantic_label_list;
}

XrSpatialObjectSemanticLabelEXT OpenXRSpatialComponentObjectSemanticLabelList::get_semantic_label(int64_t p_index) const {
	ERR_FAIL_INDEX_V(p_index, semantic_label_data.size(), XR_SPATIAL_OBJECT_SEMANTIC_LABEL_MAX_ENUM_EXT);

	return semantic_label_data[p_index];
}

OpenXRSpatialComponentObjectSemanticLabelList::ObjectSemanticLabel OpenXRSpatialComponentObjectSemanticLabelList::_get_semantic_label(int64_t p_index) const {
	return (ObjectSemanticLabel)get_semantic_label(p_index);
}

////////////////////////////////////////////////////////////////////////////
// OpenXRSpatialComponentKeyboardSemanticLabelList

void OpenXRSpatialComponentKeyboardSemanticLabelList::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_semantic_label", "index"), &OpenXRSpatialComponentKeyboardSemanticLabelList::_get_semantic_label);

	BIND_ENUM_CONSTANT(KEYBOARD_SEMANTIC_LABEL_UNCATEGORIZED);
	BIND_ENUM_CONSTANT(KEYBOARD_SEMANTIC_LABEL_KEYBOARD);
}

void OpenXRSpatialComponentKeyboardSemanticLabelList::set_capacity(uint32_t p_capacity) {
	semantic_label_data.resize(p_capacity);

	semantic_label_list.semanticLabelCount = uint32_t(semantic_label_data.size());
	semantic_label_list.semanticLabels = semantic_label_data.ptrw();
}

XrSpatialComponentTypeEXT OpenXRSpatialComponentKeyboardSemanticLabelList::get_component_type() const {
	return XR_SPATIAL_COMPONENT_TYPE_KEYBOARD_SEMANTIC_LABEL_EXT;
}

void *OpenXRSpatialComponentKeyboardSemanticLabelList::get_structure_data(void *p_next) {
	semantic_label_list.next = p_next;
	return &semantic_label_list;
}

XrSpatialKeyboardSemanticLabelEXT OpenXRSpatialComponentKeyboardSemanticLabelList::get_semantic_label(int64_t p_index) const {
	ERR_FAIL_INDEX_V(p_index, semantic_label_data.size(), XR_SPATIAL_KEYBOARD_SEMANTIC_LABEL_MAX_ENUM_EXT);

	return semantic_label_data[p_index];
}

OpenXRSpatialComponentKeyboardSemanticLabelList::KeyboardSemanticLabel OpenXRSpatialComponentKeyboardSemanticLabelList::_get_semantic_label(int64_t p_index) const {
	return (KeyboardSemanticLabel)get_semantic_label(p_index);
}

////////////////////////////////////////////////////////////////////////////
// OpenXRSpatialComponentMouseSemanticLabelList

void OpenXRSpatialComponentMouseSemanticLabelList::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_semantic_label", "index"), &OpenXRSpatialComponentMouseSemanticLabelList::_get_semantic_label);

	BIND_ENUM_CONSTANT(MOUSE_SEMANTIC_LABEL_UNCATEGORIZED);
	BIND_ENUM_CONSTANT(MOUSE_SEMANTIC_LABEL_MOUSE);
}

void OpenXRSpatialComponentMouseSemanticLabelList::set_capacity(uint32_t p_capacity) {
	semantic_label_data.resize(p_capacity);

	semantic_label_list.semanticLabelCount = uint32_t(semantic_label_data.size());
	semantic_label_list.semanticLabels = semantic_label_data.ptrw();
}

XrSpatialComponentTypeEXT OpenXRSpatialComponentMouseSemanticLabelList::get_component_type() const {
	return XR_SPATIAL_COMPONENT_TYPE_MOUSE_SEMANTIC_LABEL_EXT;
}

void *OpenXRSpatialComponentMouseSemanticLabelList::get_structure_data(void *p_next) {
	semantic_label_list.next = p_next;
	return &semantic_label_list;
}

XrSpatialMouseSemanticLabelEXT OpenXRSpatialComponentMouseSemanticLabelList::get_semantic_label(int64_t p_index) const {
	ERR_FAIL_INDEX_V(p_index, semantic_label_data.size(), XR_SPATIAL_MOUSE_SEMANTIC_LABEL_MAX_ENUM_EXT);

	return semantic_label_data[p_index];
}

OpenXRSpatialComponentMouseSemanticLabelList::MouseSemanticLabel OpenXRSpatialComponentMouseSemanticLabelList::_get_semantic_label(int64_t p_index) const {
	return (MouseSemanticLabel)get_semantic_label(p_index);
}

////////////////////////////////////////////////////////////////////////////
// OpenXRObjectTracker

void OpenXRObjectTracker::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_bounds_size", "bounds_size"), &OpenXRObjectTracker::set_bounds_size);
	ClassDB::bind_method(D_METHOD("get_bounds_size"), &OpenXRObjectTracker::get_bounds_size);
	ADD_PROPERTY(PropertyInfo(Variant::VECTOR3, "bounds_size"), "set_bounds_size", "get_bounds_size");

	ClassDB::bind_method(D_METHOD("set_object_type", "object_type"), &OpenXRObjectTracker::set_object_type);
	ClassDB::bind_method(D_METHOD("get_object_type"), &OpenXRObjectTracker::get_object_type);
	ADD_PROPERTY(PropertyInfo(Variant::INT, "object_type"), "set_object_type", "get_object_type");

	BIND_ENUM_CONSTANT(OBJECT_TYPE_UNCATEGORIZED);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_SOFA);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_BED);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_CHAIR);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_TABLE);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_LAMP);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_PLANT);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_DISPLAY_SCREEN);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_WALL_ART);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_CABINET);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_KEYBOARD);
	BIND_ENUM_CONSTANT(OBJECT_TYPE_MOUSE);
}

////////////////////////////////////////////////////////////////////////////
// OpenXRSpatialObjectTrackingCapability

OpenXRSpatialObjectTrackingCapability *OpenXRSpatialObjectTrackingCapability::singleton = nullptr;

void OpenXRSpatialObjectTrackingCapability::_bind_methods() {
	ClassDB::bind_method(D_METHOD("is_supported"), &OpenXRSpatialObjectTrackingCapability::is_supported);
	ClassDB::bind_method(D_METHOD("start_entity_discovery", "spatial_context", "component_data", "next_snapshot_create", "next_snapshot_query", "user_callback"), &OpenXRSpatialObjectTrackingCapability::start_entity_discovery, DEFVAL(Variant()), DEFVAL(Variant()), DEFVAL(Callable()));
	ClassDB::bind_method(D_METHOD("do_entity_update", "spatial_context", "next_snapshot_create", "next_snapshot_query"), &OpenXRSpatialObjectTrackingCapability::do_entity_update, DEFVAL(Variant()), DEFVAL(Variant()));

	ClassDB::bind_method(D_METHOD("get_built_in_tracking_state"), &OpenXRSpatialObjectTrackingCapability::get_built_in_tracking_state);
	ClassDB::bind_method(D_METHOD("start_built_in_tracking"), &OpenXRSpatialObjectTrackingCapability::start_built_in_tracking);
	ClassDB::bind_method(D_METHOD("stop_built_in_tracking", "clear_trackers"), &OpenXRSpatialObjectTrackingCapability::stop_built_in_tracking, DEFVAL(true));
}

OpenXRSpatialObjectTrackingCapability *OpenXRSpatialObjectTrackingCapability::get_singleton() {
	return singleton;
}

OpenXRSpatialObjectTrackingCapability::OpenXRSpatialObjectTrackingCapability() {
	singleton = this;
}

OpenXRSpatialObjectTrackingCapability::~OpenXRSpatialObjectTrackingCapability() {
	singleton = nullptr;
}

HashMap<String, bool *> OpenXRSpatialObjectTrackingCapability::get_requested_extensions(XrVersion p_version) {
	HashMap<String, bool *> request_extensions;

	if (GLOBAL_GET_CACHED(bool, "xr/openxr/extensions/spatial_entity/enabled") && GLOBAL_GET_CACHED(bool, "xr/openxr/extensions/spatial_entity/object_tracking/enable")) {
		// Note, this extension is dependent on archetypes, but this is already being requested.
		request_extensions[XR_EXT_SPATIAL_OBJECT_TRACKING_EXTENSION_NAME] = &spatial_object_tracking_ext;
	}

	return request_extensions;
}

void OpenXRSpatialObjectTrackingCapability::on_session_created(const XrSession p_session) {
	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL(se_extension);

	if (!se_extension->get_active()) {
		spatial_object_tracking_ext = false;
		return;
	}

	if (!spatial_object_tracking_ext) {
		return;
	}

	if (!se_extension->supports_archetypes()) {
		// This would mean the XR Runtime isn't following spec, but just in case we double check.
		WARN_PRINT("Archetypes are not supported but are a dependency for object tracking. Object tracking will be disabled.");
		spatial_object_tracking_ext = false;
		return;
	}

	spatial_object_tracking_supported = se_extension->supports_capability(XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_EXT);
	if (!spatial_object_tracking_supported) {
		// Supported by XR runtime but not by device? We're done.
		return;
	}

	if (!discovery_signal_connected) {
		discovery_signal_connected = true;
		se_extension->connect(SNAME("spatial_discovery_recommended"), callable_mp(this, &OpenXRSpatialObjectTrackingCapability::_on_spatial_discovery_recommended));
	}

	if (GLOBAL_GET_CACHED(bool, "xr/openxr/extensions/spatial_entity/object_tracking/enable_builtin_detection")) {
		// Start our built in tracking.
		start_built_in_tracking();
	}
}

void OpenXRSpatialObjectTrackingCapability::on_session_destroyed() {
	if (!spatial_object_tracking_supported) {
		return;
	}
	spatial_object_tracking_supported = false;

	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL(se_extension);

	// Stop our built in tracking (if applicable), this will also clean up any objects previously detected.
	stop_built_in_tracking();

	if (discovery_signal_connected) {
		discovery_signal_connected = false;
		se_extension->disconnect(SNAME("spatial_discovery_recommended"), callable_mp(this, &OpenXRSpatialObjectTrackingCapability::_on_spatial_discovery_recommended));
	}
}

void OpenXRSpatialObjectTrackingCapability::on_process() {
	if (!spatial_context.is_valid()) {
		return;
	}

	// Protection against object discovery happening too often.
	if (discovery_cooldown > 0) {
		discovery_cooldown--;
	}

	// Check if we need to start our discovery.
	if (need_discovery && discovery_cooldown == 0 && !discovery_query_result.is_valid()) {
		need_discovery = false;
		discovery_cooldown = 60; // Set our cooldown to 60 frames, it doesn't need to be an exact science.

		if (object_component_data.is_empty()) {
			if (object_configuration.is_null()) {
				// This should not happen, start_built_in_tracking not called?
				object_configuration.instantiate();
			}

			// We always need a query result data object, and it must be first
			Ref<OpenXRSpatialQueryResultData> query_result_data;
			query_result_data.instantiate();
			object_component_data.push_back(query_result_data);

			// Base our object_component_data on the component types used in object_configuration
			XrSpatialCapabilityConfigurationBaseHeaderEXT *config = object_configuration->get_configuration();
			for (uint32_t i = 0; i < config->enabledComponentCount; ++i) {
				switch (config->enabledComponents[i]) {
					case XR_SPATIAL_COMPONENT_TYPE_BOUNDED_3D_EXT: {
						Ref<OpenXRSpatialComponentBounded3DList> bounded3d_list;
						bounded3d_list.instantiate();
						object_component_data.push_back(bounded3d_list);
					} break;
					case XR_SPATIAL_COMPONENT_TYPE_OBJECT_SEMANTIC_LABEL_EXT: {
						Ref<OpenXRSpatialComponentObjectSemanticLabelList> label_list;
						label_list.instantiate();
						object_component_data.push_back(label_list);
					} break;
					case XR_SPATIAL_COMPONENT_TYPE_KEYBOARD_SEMANTIC_LABEL_EXT: {
						Ref<OpenXRSpatialComponentKeyboardSemanticLabelList> label_list;
						label_list.instantiate();
						object_component_data.push_back(label_list);
					} break;
					case XR_SPATIAL_COMPONENT_TYPE_MOUSE_SEMANTIC_LABEL_EXT: {
						Ref<OpenXRSpatialComponentMouseSemanticLabelList> label_list;
						label_list.instantiate();
						object_component_data.push_back(label_list);
					} break;
					default:
						WARN_PRINT("Unexpected object component; ignoring");
						break;
				}
			}
		}

		discovery_query_result = start_entity_discovery(spatial_context, object_component_data);
	}

	do_entity_update(spatial_context);
}

Ref<OpenXRFutureResult> OpenXRSpatialObjectTrackingCapability::start_entity_discovery(RID p_spatial_context, TypedArray<OpenXRSpatialComponentData> p_component_data, Ref<OpenXRStructureBase> p_next_snapshot_create, Ref<OpenXRStructureBase> p_next_snapshot_query, const Callable &p_user_callback) {
	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL_V(se_extension, nullptr);
	return se_extension->discover_spatial_entities_with_component_data(p_spatial_context, p_component_data, p_next_snapshot_create, callable_mp(this, &OpenXRSpatialObjectTrackingCapability::_process_snapshot).bind(p_spatial_context, p_component_data, p_next_snapshot_query, p_user_callback));
}

void OpenXRSpatialObjectTrackingCapability::do_entity_update(RID p_spatial_context, Ref<OpenXRStructureBase> p_next_snapshot_create, Ref<OpenXRStructureBase> p_next_snapshot_query) {
	if (object_trackers.is_empty() || object_trackers[p_spatial_context].is_empty()) {
		return;
	}

	// We have object trackers, do an update query to check for changed positions.

	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL(se_extension);

	// Skip OpenXRSpatialQueryResultData and copy the other component types
	LocalVector<XrSpatialComponentTypeEXT> component_types;
	component_types.resize(1);
	component_types[0] = XR_SPATIAL_COMPONENT_TYPE_BOUNDED_3D_EXT;

	// We want updates for all anchors
	thread_local LocalVector<RID> entities;
	HashMap<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &objects = object_trackers[p_spatial_context];
	entities.resize(objects.size());
	RID *entity = entities.ptr();
	for (const KeyValue<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &e : objects) {
		*entity = e.value->get_entity();
		entity++;
	}

	// And we get our update snapshot, this is NOT async!
	RID snapshot = se_extension->update_spatial_entities(p_spatial_context, entities, component_types, p_next_snapshot_create);
	if (snapshot.is_valid()) {
		_process_update_snapshot(snapshot, p_spatial_context, p_next_snapshot_query);
	}
}

bool OpenXRSpatialObjectTrackingCapability::is_supported() {
	return spatial_object_tracking_ext && spatial_object_tracking_supported;
}

bool OpenXRSpatialObjectTrackingCapability::start_built_in_tracking() {
	ERR_FAIL_COND_V(!is_supported(), false);
	ERR_FAIL_COND_V(builtin_tracking_state > 0, false);
	builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_SETTING_UP;

	// Start by creating our spatial context
	built_in_future = _create_spatial_context();
	if (built_in_future.is_null()) {
		builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_SETUP_FAILED;
		return false;
	}

	return true;
}

void OpenXRSpatialObjectTrackingCapability::stop_built_in_tracking(bool p_clear_trackers) {
	// Reset our tracking state
	builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_NOT_ACTIVE;

	// Cancel any discovery query
	if (discovery_query_result.is_valid()) {
		if (discovery_query_result->get_status() == OpenXRFutureResult::RESULT_RUNNING) {
			discovery_query_result->cancel_future();
		}

		discovery_query_result.unref();
	}

	// If we have our future object, clean it up.
	if (built_in_future.is_valid()) {
		if (built_in_future->get_status() == OpenXRFutureResult::RESULT_RUNNING) {
			built_in_future->cancel_future();
		}

		built_in_future.unref();
	}

	// Free our spatial context
	if (spatial_context.is_valid()) {
		OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
		ERR_FAIL_NULL(se_extension);

		if (p_clear_trackers && object_trackers.has(spatial_context)) {
			XRServer *xr_server = XRServer::get_singleton();
			ERR_FAIL_NULL(xr_server);

			// Free and unregister our object trackers
			HashMap<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &objects = object_trackers[spatial_context];
			for (const KeyValue<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &object_tracker : objects) {
				xr_server->remove_tracker(object_tracker.value);
			}
			object_trackers.erase(spatial_context);
		}

		se_extension->free_spatial_context(spatial_context);
		spatial_context = RID();
	}
}

////////////////////////////////////////////////////////////////////////////
// Discovery logic

Ref<OpenXRFutureResult> OpenXRSpatialObjectTrackingCapability::_create_spatial_context() {
	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL_V(se_extension, nullptr);

	TypedArray<OpenXRSpatialCapabilityConfigurationBaseHeader> capability_configurations;

	// Create our configuration objects.
	object_configuration.instantiate();
	capability_configurations.push_back(object_configuration);

	return se_extension->create_spatial_context(capability_configurations, nullptr, callable_mp(this, &OpenXRSpatialObjectTrackingCapability::_on_spatial_context_created), callable_mp(this, &OpenXRSpatialObjectTrackingCapability::_on_spatial_context_creation_failed));
}

void OpenXRSpatialObjectTrackingCapability::_on_spatial_context_created(RID p_spatial_context) {
	builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_ENABLED;
	spatial_context = p_spatial_context;
	need_discovery = true;

	// We don't need our future anymore.
	built_in_future.unref();
}

void OpenXRSpatialObjectTrackingCapability::_on_spatial_context_creation_failed(int p_xr_result, bool p_is_completion_failure) {
	XrResult result = XrResult(p_xr_result);

	switch (result) {
		case XR_ERROR_PERMISSION_INSUFFICIENT:
			builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_NO_PERMISSION;
			break;
		case XR_ERROR_SPATIAL_CAPABILITY_UNSUPPORTED_EXT:
			builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_UNSUPPORTED_CAPABILITY;
			break;
		// We may wish to support additional error codes that are likely here.
		default:
			builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_SETUP_FAILED;
			break;
	}

	// We don't need our future anymore.
	built_in_future.unref();
}

void OpenXRSpatialObjectTrackingCapability::_on_spatial_discovery_recommended(RID p_spatial_context) {
	if (p_spatial_context == spatial_context) {
		// Trigger new discovery.
		need_discovery = true;
	}
}

void OpenXRSpatialObjectTrackingCapability::_process_snapshot(RID p_snapshot, RID p_spatial_context, TypedArray<OpenXRSpatialComponentData> p_component_data, Ref<OpenXRStructureBase> p_next_snapshot_query, const Callable &p_user_callback) {
	if (p_user_callback.is_valid()) {
		p_user_callback.call(p_snapshot, false);
	}

	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL(se_extension);
	XRServer *xr_server = XRServer::get_singleton();
	ERR_FAIL_NULL(xr_server);
	OpenXRAPI *openxr_api = OpenXRAPI::get_singleton();
	ERR_FAIL_NULL(openxr_api);

	// Make a copy of the objects we have right now, so we know which ones to clean up.
	LocalVector<XrSpatialEntityIdEXT> current_objects;
	HashMap<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &objects = object_trackers[p_spatial_context];
	current_objects.resize(objects.size());
	int p = 0;
	for (const KeyValue<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &object : objects) {
		current_objects[p++] = object.key;
	}

	// The first must be OpenXRSpatialQueryResultData
	Ref<OpenXRSpatialQueryResultData> query_result_data = p_component_data.is_empty() ? Variant() : p_component_data[0];
	ERR_FAIL_COND(query_result_data.is_null());

	// Get the archetypes present in our snapshot.
	// Note: archetypes can be empty if our snapshot is empty!
	LocalVector<OpenXRSpatialEntityExtension::Archetype> archetypes;
	ERR_FAIL_COND(!se_extension->get_snapshot_archetypes(p_snapshot, archetypes));

	// Now loop through our archetypes to find all our entities.
	for (const OpenXRSpatialEntityExtension::Archetype &archetype : archetypes) {
		Ref<OpenXRStructureBase> next = p_next_snapshot_query;

		// Add a filter for our archetype so we only select entities that match this profile.
		Ref<OpenXRSpatialFilterArchetype> filter_archetype;
		filter_archetype.instantiate();
		filter_archetype->set_archetype_id(archetype.archetype_id);
		filter_archetype->set_next(next);
		next = filter_archetype;

		// Filter out components that are part of our entities for this archetype.
		TypedArray<OpenXRSpatialComponentData> component_data;
		for (Ref<OpenXRSpatialComponentData> data : p_component_data) {
			if ((data == query_result_data) || (archetype.component_types.has(data->get_component_type()))) {
				component_data.push_back(data);
			}
		}

		if (se_extension->query_snapshot(p_snapshot, component_data, next)) {
			int64_t size = query_result_data->get_capacity();
			for (int64_t i = 0; i < size; i++) {
				XrSpatialEntityIdEXT entity_id = query_result_data->get_entity_id(i);
				XrSpatialEntityTrackingStateEXT entity_state = query_result_data->get_entity_state(i);

				// Erase it from our current objects (if we have it, else this is ignored).
				current_objects.erase(entity_id);

				if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_STOPPED_EXT) {
					// We should only get this status on updates as a prelude to needing to remove this object.
					// So we just update the status.
					if (objects.has(entity_id)) {
						Ref<OpenXRObjectTracker> object_tracker = objects[entity_id];
						object_tracker->invalidate_pose(SNAME("default"));
						object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_STOPPED_EXT);
					}
				} else {
					// Process our entity.
					bool add_to_xr_server = false;
					Ref<OpenXRObjectTracker> object_tracker;

					if (objects.has(entity_id)) {
						// We know about this one already.
						object_tracker = objects[entity_id];
					} else {
						// Create a new object tracker.
						object_tracker.instantiate();
						object_tracker->set_spatial_context(p_spatial_context);
						object_tracker->set_entity(se_extension->make_spatial_entity(se_extension->get_spatial_snapshot_context(p_snapshot), entity_id));
						objects[entity_id] = object_tracker;

						add_to_xr_server = true;
					}

					// Handle component data
					if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_PAUSED_EXT) {
						object_tracker->invalidate_pose(SNAME("default"));
						object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_PAUSED_EXT);

						// No further component data will be valid in this state, we need to ignore it!
					} else if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_TRACKING_EXT) {
						object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_TRACKING_EXT);

						// We should have only one type of semantic label, this will get set in the appropriate case.
						OpenXRObjectTracker::ObjectType object_type = OpenXRObjectTracker::OBJECT_TYPE_UNCATEGORIZED;

						for (Ref<OpenXRSpatialComponentData> data : component_data) {
							switch (data->get_component_type()) {
								case XR_SPATIAL_COMPONENT_TYPE_BOUNDED_3D_EXT: {
									Ref<OpenXRSpatialComponentBounded3DList> bounded3d_list = data;
									if (bounded3d_list.is_valid()) {
										Transform3D center_pose = bounded3d_list->get_center_pose(i);
										object_tracker->set_pose(SNAME("default"), center_pose, Vector3(), Vector3());
										object_tracker->set_bounds_size(bounded3d_list->get_size(i));
									}
								} break;
								case XR_SPATIAL_COMPONENT_TYPE_OBJECT_SEMANTIC_LABEL_EXT: {
									Ref<OpenXRSpatialComponentObjectSemanticLabelList> label_list = data;
									if (label_list.is_valid()) {
										switch (label_list->get_semantic_label(i)) {
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_UNCATEGORIZED_EXT:
												// Ignore
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_SOFA_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_SOFA;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_BED_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_BED;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_CHAIR_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_CHAIR;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_TABLE_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_TABLE;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_LAMP_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_LAMP;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_PLANT_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_PLANT;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_DISPLAY_SCREEN_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_DISPLAY_SCREEN;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_WALL_ART_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_WALL_ART;
												break;
											case XR_SPATIAL_OBJECT_SEMANTIC_LABEL_CABINET_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_CABINET;
												break;
											default:
												WARN_PRINT("OpenXR: Unknown object semantic label " + itos(label_list->get_semantic_label(i)));
												break;
										}
									}
								} break;
								case XR_SPATIAL_COMPONENT_TYPE_KEYBOARD_SEMANTIC_LABEL_EXT: {
									Ref<OpenXRSpatialComponentKeyboardSemanticLabelList> label_list = data;
									if (label_list.is_valid()) {
										switch (label_list->get_semantic_label(i)) {
											case XR_SPATIAL_KEYBOARD_SEMANTIC_LABEL_UNCATEGORIZED_EXT:
												// Ignore
												break;
											case XR_SPATIAL_KEYBOARD_SEMANTIC_LABEL_KEYBOARD_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_KEYBOARD;
												break;
											default:
												WARN_PRINT("OpenXR: Unknown keyboard semantic label " + itos(label_list->get_semantic_label(i)));
												break;
										}
									}
								} break;
								case XR_SPATIAL_COMPONENT_TYPE_MOUSE_SEMANTIC_LABEL_EXT: {
									Ref<OpenXRSpatialComponentMouseSemanticLabelList> label_list = data;
									if (label_list.is_valid()) {
										switch (label_list->get_semantic_label(i)) {
											case XR_SPATIAL_MOUSE_SEMANTIC_LABEL_UNCATEGORIZED_EXT:
												// Ignore
												break;
											case XR_SPATIAL_MOUSE_SEMANTIC_LABEL_MOUSE_EXT:
												object_type = OpenXRObjectTracker::OBJECT_TYPE_MOUSE;
												break;
											default:
												WARN_PRINT("OpenXR: Unknown mouse semantic label " + itos(label_list->get_semantic_label(i)));
												break;
										}
									}
								} break;
								default:
									// Okay, maybe other data types are being queried that we don't know about
									break;
							}
						}

						object_tracker->set_object_type(object_type);
					}

					if (add_to_xr_server) {
						// Register with XR server
						xr_server->add_tracker(object_tracker);
					}
				}
			}
		}
	}

	// Remove any objects that are no longer there...
	for (const XrSpatialEntityIdEXT &entity_id : current_objects) {
		if (objects.has(entity_id)) {
			Ref<OpenXRObjectTracker> object_tracker = objects[entity_id];

			// Just in case there are still references out there to this marker,
			// reset some stuff.
			object_tracker->invalidate_pose(SNAME("default"));
			object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_STOPPED_EXT);

			// Remove it from our XRServer
			xr_server->remove_tracker(object_tracker);

			// Remove it from our trackers
			objects.erase(entity_id);
		}
	}

	if (p_user_callback.is_valid()) {
		p_user_callback.call(p_snapshot, true);
	}

	// Now that we're done, clean up our snapshot!
	se_extension->free_spatial_snapshot(p_snapshot);

	// And if this was our discovery snapshot, let's reset it.
	if (discovery_query_result.is_valid() && discovery_query_result->get_result_value() == p_snapshot) {
		discovery_query_result.unref();
	}
}

void OpenXRSpatialObjectTrackingCapability::_process_update_snapshot(RID p_snapshot, RID p_spatial_context, Ref<OpenXRStructureBase> p_next_snapshot_query) {
	OpenXRSpatialEntityExtension *se_extension = OpenXRSpatialEntityExtension::get_singleton();
	ERR_FAIL_NULL(se_extension);
	XRServer *xr_server = XRServer::get_singleton();
	ERR_FAIL_NULL(xr_server);
	OpenXRAPI *openxr_api = OpenXRAPI::get_singleton();
	ERR_FAIL_NULL(openxr_api);

	TypedArray<OpenXRSpatialComponentData> update_component_data;

	// We always need a query result data object, and it must be first
	Ref<OpenXRSpatialQueryResultData> query_result_data;
	query_result_data.instantiate();
	update_component_data.push_back(query_result_data);

	// Add bounded3D.
	Ref<OpenXRSpatialComponentBounded3DList> bounded3d_list;
	bounded3d_list.instantiate();
	update_component_data.push_back(bounded3d_list);

	if (se_extension->query_snapshot(p_snapshot, update_component_data, p_next_snapshot_query)) {
		HashMap<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>> &objects = object_trackers[p_spatial_context];

		// Now loop through our data and update our objects.
		int64_t size = query_result_data->get_capacity();
		for (int64_t i = 0; i < size; i++) {
			XrSpatialEntityIdEXT entity_id = query_result_data->get_entity_id(i);
			XrSpatialEntityTrackingStateEXT entity_state = query_result_data->get_entity_state(i);

			if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_STOPPED_EXT) {
				// We should only get this status on updates as a prelude to needing to remove this object.
				// So we just update the status.
				if (objects.has(entity_id)) {
					Ref<OpenXRObjectTracker> object_tracker = objects[entity_id];
					object_tracker->invalidate_pose(SNAME("default"));
					object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_STOPPED_EXT);
				}
			} else if (objects.has(entity_id)) {
				// Process our entity
				Ref<OpenXRObjectTracker> object_tracker = objects[entity_id];

				// Handle component data
				if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_PAUSED_EXT) {
					object_tracker->invalidate_pose(SNAME("default"));
					object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_PAUSED_EXT);

					// No further component data will be valid in this state, we need to ignore it!
				} else if (entity_state == XR_SPATIAL_ENTITY_TRACKING_STATE_TRACKING_EXT) {
					if (bounded3d_list.is_valid()) {
						Transform3D transform = bounded3d_list->get_center_pose(i);
						object_tracker->set_pose(SNAME("default"), transform, Vector3(), Vector3());
						object_tracker->set_spatial_tracking_state(XR_SPATIAL_ENTITY_TRACKING_STATE_TRACKING_EXT);
						object_tracker->set_bounds_size(bounded3d_list->get_size(i));
					}
				}
			}
		}
	}

	// Now that we're done, clean up our snapshot!
	se_extension->free_spatial_snapshot(p_snapshot);
}
