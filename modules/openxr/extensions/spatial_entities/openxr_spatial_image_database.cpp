/**************************************************************************/
/*  openxr_spatial_image_database.cpp                                     */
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

#include "openxr_spatial_image_database.h"

#include "openxr_spatial_image_tracking.h"

#include "core/object/class_db.h"

OpenXRSpatialImageDatabase::OpenXRSpatialImageDatabase() {
	OpenXRSpatialImageTrackingCapability *image_tracking_capability = OpenXRSpatialImageTrackingCapability::get_singleton();
	if (image_tracking_capability && image_tracking_capability->is_supported()) {
		// If in editor, or if image tracking is not supported, we silently fail so we can still record the images on our resource.
		image_database = image_tracking_capability->image_database_create();
	}
}

OpenXRSpatialImageDatabase::~OpenXRSpatialImageDatabase() {
	OpenXRSpatialImageTrackingCapability *image_tracking_capability = OpenXRSpatialImageTrackingCapability::get_singleton();
	if (image_database.is_valid() && image_tracking_capability) {
		image_tracking_capability->image_database_free(image_database);
		image_database = RID();
	}
}

void OpenXRSpatialImageDatabase::_bind_methods() {
	ClassDB::bind_method(D_METHOD("has_image", "image"), &OpenXRSpatialImageDatabase::has_image);
	ClassDB::bind_method(D_METHOD("add_image", "image", "physical_width", "is_static"), &OpenXRSpatialImageDatabase::add_image);
	ClassDB::bind_method(D_METHOD("remove_image", "image"), &OpenXRSpatialImageDatabase::remove_image);
	ClassDB::bind_method(D_METHOD("has_images"), &OpenXRSpatialImageDatabase::has_images);
}

bool OpenXRSpatialImageDatabase::has_image(Ref<Image> p_image) const {
	for (const ImageEntry &ie : images) {
		if (ie.image == p_image) {
			return true;
		}
	}
	return false;
}

bool OpenXRSpatialImageDatabase::add_image(Ref<Image> p_image, float p_physical_width, bool p_is_static) {
	ERR_FAIL_COND_V(has_image(p_image), false);
	ERR_FAIL_COND_V(p_image.is_null(), false);

	// Add it to our image database, if we've got one.
	OpenXRSpatialImageTrackingCapability *image_tracking_capability = OpenXRSpatialImageTrackingCapability::get_singleton();
	if (image_tracking_capability && image_database.is_valid()) {
		ERR_FAIL_COND_V_MSG(image_tracking_capability->image_database_get_handle(image_database) != XR_NULL_HANDLE, false, "This image database has already been submitted and is read only.");

		image_tracking_capability->image_database_add_image(image_database, p_image, p_physical_width, p_is_static);
	}

	// Add it to our object.
	ImageEntry new_image;
	new_image.image = p_image;
	new_image.physical_width = p_physical_width;
	new_image.is_static = p_is_static;
	images.push_back(new_image);

	notify_property_list_changed();

	return true;
}

void OpenXRSpatialImageDatabase::remove_image(Ref<Image> p_image) {
	ERR_FAIL_COND(!has_image(p_image));

	// Make sure it's removed from our image database, if we've got one.
	OpenXRSpatialImageTrackingCapability *image_tracking_capability = OpenXRSpatialImageTrackingCapability::get_singleton();
	if (image_tracking_capability && image_database.is_valid()) {
		ERR_FAIL_COND_MSG(image_tracking_capability->image_database_get_handle(image_database) != XR_NULL_HANDLE, "This image database has already been submitted and is read only.");

		image_tracking_capability->image_database_remove_image(image_database, p_image);
	}

	// And remove it from our object.
	for (int i = images.size() - 1; i >= 0; i--) {
		if (images[i].image == p_image) {
			images.remove_at(i);
		}
	}

	notify_property_list_changed();
}

bool OpenXRSpatialImageDatabase::has_images() {
	return !images.is_empty();
}

RID OpenXRSpatialImageDatabase::get_rid() const {
	return image_database;
}

bool OpenXRSpatialImageDatabase::_set(const StringName &p_name, const Variant &p_value) {
	OpenXRSpatialImageTrackingCapability *image_tracking_capability = OpenXRSpatialImageTrackingCapability::get_singleton();

	ERR_FAIL_COND_V_MSG(image_tracking_capability && image_database.is_valid() && image_tracking_capability->image_database_get_handle(image_database) != XR_NULL_HANDLE, false, "This image database has already been submitted and is read only.");

	const String prop_name = p_name;
	if (prop_name.begins_with("images/")) {
		const String index = prop_name.get_slicec('/', 1);
		const String node_info = prop_name.get_slicec('/', 2);

		int id = -1;
		if (index == "+") {
			Ref<Image> image = p_value;

			if (image.is_valid()) {
				ImageEntry new_image;
				new_image.image = image;
				images.push_back(new_image);
				notify_property_list_changed();
			}
			return true;
		} else {
			id = index.to_int();

			// When loading we assume these come in, in order. So add a new entry if needed.
			if (id == images.size() && node_info == "image") {
				ImageEntry new_image;
				images.push_back(new_image);
				notify_property_list_changed();
			}
		}
		ERR_FAIL_INDEX_V(id, int(images.size()), false);

		if (node_info == "image") {
			Ref<Image> image = p_value;

			if (images[id].image != image || image.is_null()) {
				// Already have this image? Don't set it again!
				ERR_FAIL_COND_V(has_image(image), false);

				if (image_tracking_capability && image_database.is_valid() && images[id].image.is_valid()) {
					image_tracking_capability->image_database_remove_image(image_database, images[id].image);
				}

				// If no image? Toast it!
				if (image.is_null()) {
					images.remove_at(id);
					notify_property_list_changed();
					return true;
				}

				images[id].image = image;
				if (image_tracking_capability && image_database.is_valid() && images[id].image.is_valid()) {
					image_tracking_capability->image_database_add_image(image_database, images[id].image, images[id].physical_width, images[id].is_static);
				}
			}

			return true;
		} else if (node_info == "physical_width") {
			images[id].physical_width = p_value;

			if (image_tracking_capability && image_database.is_valid() && images[id].image.is_valid()) {
				image_tracking_capability->image_database_set_physical_width(image_database, images[id].image, images[id].physical_width);
			}

			return true;
		} else if (node_info == "is_static") {
			images[id].is_static = p_value;

			if (image_tracking_capability && image_database.is_valid() && images[id].image.is_valid()) {
				image_tracking_capability->image_database_set_is_static(image_database, images[id].image, images[id].is_static);
			}

			return true;
		}
	}

	return false;
}

bool OpenXRSpatialImageDatabase::_get(const StringName &p_name, Variant &r_ret) const {
	const String prop_name = p_name;
	if (prop_name.begins_with("images/")) {
		const String index = prop_name.get_slicec('/', 1);

		if (index == "+") {
			r_ret = Variant();
			return true;
		}

		const int id = index.to_int();
		ERR_FAIL_INDEX_V(id, int(images.size()), false);

		const String node_info = prop_name.get_slicec('/', 2);
		if (node_info == "image") {
			r_ret = images[id].image;
			return true;
		} else if (node_info == "physical_width") {
			r_ret = images[id].physical_width;
			return true;
		} else if (node_info == "is_static") {
			r_ret = images[id].is_static;
			return true;
		}
	}

	return false;
}

void OpenXRSpatialImageDatabase::_get_property_list(List<PropertyInfo> *p_list) const {
	for (int i = 0; i < int(images.size()); i++) {
		String prop_name = "images/";
		prop_name += itos(i);

		p_list->push_back(PropertyInfo(Variant::OBJECT, prop_name + "/image", PROPERTY_HINT_RESOURCE_TYPE, "Image"));
		p_list->push_back(PropertyInfo(Variant::FLOAT, prop_name + "/physical_width", PROPERTY_HINT_RANGE, "0.000,0.100,0.001,or_greater,suffix:m"));
		p_list->push_back(PropertyInfo(Variant::BOOL, prop_name + "/is_static"));
	}

	p_list->push_back(PropertyInfo(Variant::OBJECT, "images/+/image", PROPERTY_HINT_RESOURCE_TYPE, "Image", PROPERTY_USAGE_EDITOR));
}
