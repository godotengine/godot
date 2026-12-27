/**************************************************************************/
/*  resource_provider.cpp                                                 */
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

#include "resource_provider.h"

ResourceProvider::Range::operator Dictionary() const {
	Dictionary dict;
	dict["position"] = begin;
	dict["length"] = end - begin;
	return dict;
}

ResourceProvider::Request::operator Dictionary() const {
	Array missing_ranges_arr;
	for (const Range &range : missing_ranges) {
		missing_ranges_arr.push_back((Dictionary)range);
	}

	Dictionary dict;
	dict["missing_ranges"] = missing_ranges_arr;
	dict["exported_path"] = exported_path;
	dict["hash"] = String::md5(hash);
	dict["size"] = size;
	dict["id"] = id;

	// TODO: Should we always include this (even when empty) or omit it when empty?
	if (!resource_uid.is_empty()) {
		dict["resource_uid"] = resource_uid;
	}

	// TODO: Should we always include this (even when empty) or omit it when empty?
	if (!source_path.is_empty()) {
		dict["source_path"] = source_path;
	}

	return dict;
}
