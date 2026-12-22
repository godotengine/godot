/**************************************************************************/
/*  openxr_spatial_object_tracking.h                                      */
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

#include "../openxr_extension_wrapper.h"
#include "../openxr_future_extension.h"
#include "openxr_spatial_entities.h"
#include "openxr_spatial_entity_extension.h"

// Object tracking capability configuration
class OpenXRSpatialCapabilityConfigurationObjectTracking : public OpenXRSpatialCapabilityConfigurationBaseHeader {
	GDCLASS(OpenXRSpatialCapabilityConfigurationObjectTracking, OpenXRSpatialCapabilityConfigurationBaseHeader);

public:
	virtual bool has_valid_configuration() const override;
	virtual XrSpatialCapabilityConfigurationBaseHeaderEXT *get_configuration() override;

	bool get_supports_object_semantic_labels();
	bool get_supports_keyboard_semantic_labels();
	bool get_supports_mouse_semantic_labels();

	Vector<XrSpatialComponentTypeEXT> get_enabled_components() const { return enabled_components; }

protected:
	static void _bind_methods();

private:
	int supports_object_semantic_labels = -1;
	int supports_keyboard_semantic_labels = -1;
	int supports_mouse_semantic_labels = -1;

	Vector<XrSpatialComponentTypeEXT> enabled_components;
	XrSpatialCapabilityConfigurationObjectTrackingEXT config = { XR_TYPE_SPATIAL_CAPABILITY_CONFIGURATION_OBJECT_TRACKING_EXT, nullptr, XR_SPATIAL_CAPABILITY_OBJECT_TRACKING_EXT, 0, nullptr };

	PackedInt64Array _get_enabled_components() const;
};

// Object semantic label component data.
class OpenXRSpatialComponentObjectSemanticLabelList : public OpenXRSpatialComponentData {
	GDCLASS(OpenXRSpatialComponentObjectSemanticLabelList, OpenXRSpatialComponentData);

public:
	enum ObjectSemanticLabel {
		OBJECT_SEMANTIC_LABEL_UNCATEGORIZED = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_UNCATEGORIZED_EXT,
		OBJECT_SEMANTIC_LABEL_SOFA = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_SOFA_EXT,
		OBJECT_SEMANTIC_LABEL_BED = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_BED_EXT,
		OBJECT_SEMANTIC_LABEL_CHAIR = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_CHAIR_EXT,
		OBJECT_SEMANTIC_LABEL_TABLE = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_TABLE_EXT,
		OBJECT_SEMANTIC_LABEL_LAMP = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_LAMP_EXT,
		OBJECT_SEMANTIC_LABEL_PLANT = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_PLANT_EXT,
		OBJECT_SEMANTIC_LABEL_DISPLAY_SCREEN = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_DISPLAY_SCREEN_EXT,
		OBJECT_SEMANTIC_LABEL_WALL_ART = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_WALL_ART_EXT,
		OBJECT_SEMANTIC_LABEL_CABINET = XR_SPATIAL_OBJECT_SEMANTIC_LABEL_CABINET_EXT,
	};

	virtual void set_capacity(uint32_t p_capacity) override;
	virtual XrSpatialComponentTypeEXT get_component_type() const override;
	virtual void *get_structure_data(void *p_next) override;

	XrSpatialObjectSemanticLabelEXT get_semantic_label(int64_t p_index) const;

protected:
	static void _bind_methods();

private:
	Vector<XrSpatialObjectSemanticLabelEXT> semantic_label_data;

	XrSpatialComponentObjectSemanticLabelListEXT semantic_label_list = { XR_TYPE_SPATIAL_COMPONENT_OBJECT_SEMANTIC_LABEL_LIST_EXT, nullptr, 0, nullptr };

	ObjectSemanticLabel _get_semantic_label(int64_t p_index) const;
};

VARIANT_ENUM_CAST(OpenXRSpatialComponentObjectSemanticLabelList::ObjectSemanticLabel);

// Keyboard semantic label component data.
class OpenXRSpatialComponentKeyboardSemanticLabelList : public OpenXRSpatialComponentData {
	GDCLASS(OpenXRSpatialComponentKeyboardSemanticLabelList, OpenXRSpatialComponentData);

public:
	enum KeyboardSemanticLabel {
		KEYBOARD_SEMANTIC_LABEL_UNCATEGORIZED = XR_SPATIAL_KEYBOARD_SEMANTIC_LABEL_UNCATEGORIZED_EXT,
		KEYBOARD_SEMANTIC_LABEL_KEYBOARD = XR_SPATIAL_KEYBOARD_SEMANTIC_LABEL_KEYBOARD_EXT,
	};

	virtual void set_capacity(uint32_t p_capacity) override;
	virtual XrSpatialComponentTypeEXT get_component_type() const override;
	virtual void *get_structure_data(void *p_next) override;

	XrSpatialKeyboardSemanticLabelEXT get_semantic_label(int64_t p_index) const;

protected:
	static void _bind_methods();

private:
	Vector<XrSpatialKeyboardSemanticLabelEXT> semantic_label_data;

	XrSpatialComponentKeyboardSemanticLabelListEXT semantic_label_list = { XR_TYPE_SPATIAL_COMPONENT_KEYBOARD_SEMANTIC_LABEL_LIST_EXT, nullptr, 0, nullptr };

	KeyboardSemanticLabel _get_semantic_label(int64_t p_index) const;
};

VARIANT_ENUM_CAST(OpenXRSpatialComponentKeyboardSemanticLabelList::KeyboardSemanticLabel);

// Mouse semantic label component data.
class OpenXRSpatialComponentMouseSemanticLabelList : public OpenXRSpatialComponentData {
	GDCLASS(OpenXRSpatialComponentMouseSemanticLabelList, OpenXRSpatialComponentData);

public:
	enum MouseSemanticLabel {
		MOUSE_SEMANTIC_LABEL_UNCATEGORIZED = XR_SPATIAL_MOUSE_SEMANTIC_LABEL_UNCATEGORIZED_EXT,
		MOUSE_SEMANTIC_LABEL_MOUSE = XR_SPATIAL_MOUSE_SEMANTIC_LABEL_MOUSE_EXT,
	};

	virtual void set_capacity(uint32_t p_capacity) override;
	virtual XrSpatialComponentTypeEXT get_component_type() const override;
	virtual void *get_structure_data(void *p_next) override;

	XrSpatialMouseSemanticLabelEXT get_semantic_label(int64_t p_index) const;

protected:
	static void _bind_methods();

private:
	Vector<XrSpatialMouseSemanticLabelEXT> semantic_label_data;

	XrSpatialComponentMouseSemanticLabelListEXT semantic_label_list = { XR_TYPE_SPATIAL_COMPONENT_MOUSE_SEMANTIC_LABEL_LIST_EXT, nullptr, 0, nullptr };

	MouseSemanticLabel _get_semantic_label(int64_t p_index) const;
};

VARIANT_ENUM_CAST(OpenXRSpatialComponentMouseSemanticLabelList::MouseSemanticLabel);

// Object tracker
class OpenXRObjectTracker : public OpenXRSpatialEntityTracker {
	GDCLASS(OpenXRObjectTracker, OpenXRSpatialEntityTracker);

public:
	enum ObjectType {
		// We are combining the different labels here, so any overlap with OpenXR constants is coincidental.
		OBJECT_TYPE_UNCATEGORIZED,
		OBJECT_TYPE_SOFA,
		OBJECT_TYPE_BED,
		OBJECT_TYPE_CHAIR,
		OBJECT_TYPE_TABLE,
		OBJECT_TYPE_LAMP,
		OBJECT_TYPE_PLANT,
		OBJECT_TYPE_DISPLAY_SCREEN,
		OBJECT_TYPE_WALL_ART,
		OBJECT_TYPE_CABINET,
		OBJECT_TYPE_KEYBOARD,
		OBJECT_TYPE_MOUSE,
	};

	void set_bounds_size(const Vector3 &p_size) { bounds_size = p_size; }
	Vector3 get_bounds_size() const { return bounds_size; }

	void set_object_type(ObjectType p_type) { object_type = p_type; }
	ObjectType get_object_type() const { return object_type; }

protected:
	static void _bind_methods();

private:
	Vector3 bounds_size;
	ObjectType object_type;
};

VARIANT_ENUM_CAST(OpenXRObjectTracker::ObjectType);

// Object tracking logic
class OpenXRSpatialObjectTrackingCapability : public OpenXRExtensionWrapper {
	GDCLASS(OpenXRSpatialObjectTrackingCapability, OpenXRExtensionWrapper);

protected:
	static void _bind_methods();

public:
	static OpenXRSpatialObjectTrackingCapability *get_singleton();

	OpenXRSpatialObjectTrackingCapability();
	virtual ~OpenXRSpatialObjectTrackingCapability() override;

	virtual HashMap<String, bool *> get_requested_extensions(XrVersion p_version) override;

	virtual void on_session_created(const XrSession p_session) override;
	virtual void on_session_destroyed() override;

	virtual void on_process() override;

	Ref<OpenXRFutureResult> start_entity_discovery(RID p_spatial_context, TypedArray<OpenXRSpatialComponentData> p_component_data, Ref<OpenXRStructureBase> p_next_snapshot_create = nullptr, Ref<OpenXRStructureBase> p_next_snapshot_query = nullptr, const Callable &p_user_callback = Callable());
	void do_entity_update(RID p_spatial_context, Ref<OpenXRStructureBase> p_next_snapshot_create = nullptr, Ref<OpenXRStructureBase> p_next_snapshot_query = nullptr);

	bool is_supported();
	bool is_watertight_supported();

	OpenXRSpatialEntityExtension::TrackingState get_built_in_tracking_state() { return builtin_tracking_state; }
	bool start_built_in_tracking();
	void stop_built_in_tracking(bool p_clear_trackers = true);

private:
	static OpenXRSpatialObjectTrackingCapability *singleton;
	bool spatial_object_tracking_ext = false;
	bool spatial_object_tracking_supported = false;
	bool discovery_signal_connected = false;

	OpenXRSpatialEntityExtension::TrackingState builtin_tracking_state = OpenXRSpatialEntityExtension::TrackingState::TRACKING_NOT_ACTIVE;
	Ref<OpenXRFutureResult> built_in_future;
	RID spatial_context;

	bool need_discovery = false;
	int discovery_cooldown = 0;
	Ref<OpenXRFutureResult> discovery_query_result;

	Ref<OpenXRSpatialCapabilityConfigurationObjectTracking> object_configuration;
	TypedArray<OpenXRSpatialComponentData> object_component_data;

	// Discovery logic
	Ref<OpenXRFutureResult> _create_spatial_context();
	void _on_spatial_context_created(RID p_spatial_context);
	void _on_spatial_context_creation_failed(int p_xr_result, bool p_is_completion_failure);

	void _on_spatial_discovery_recommended(RID p_spatial_context);

	void _process_snapshot(RID p_snapshot, RID p_spatial_context, TypedArray<OpenXRSpatialComponentData> p_component_data, Ref<OpenXRStructureBase> p_next_snapshot_query, const Callable &p_user_callback);
	void _process_update_snapshot(RID p_snapshot, RID p_spatial_context, Ref<OpenXRStructureBase> p_next_snapshot_query);

	// Trackers; maps each Spatial Context RID to their object entities and trackers
	HashMap<RID, HashMap<XrSpatialEntityIdEXT, Ref<OpenXRObjectTracker>>> object_trackers;
};
