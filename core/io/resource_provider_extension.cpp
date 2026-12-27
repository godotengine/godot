/**************************************************************************/
/*  resource_provider_extension.cpp                                       */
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

#include "resource_provider_extension.h"

#include "core/object/class_db.h"

void ResourceProviderExtension::_bind_methods() {
	GDVIRTUAL_BIND(_download_async, "requests");
	GDVIRTUAL_BIND(_download_sync, "requests");
	GDVIRTUAL_BIND(_process);
}

Error ResourceProviderExtension::download_async(const Vector<Request> &p_requests) {
	TypedArray<Dictionary> requests;
	requests.reserve(p_requests.size());
	for (const Request &request : p_requests) {
		requests.push_back((Dictionary)request);
	}

	Error err = ERR_UNAVAILABLE;
	GDVIRTUAL_CALL(_download_async, requests, err);
	return err;
}

Error ResourceProviderExtension::download_sync(const Vector<Request> &p_requests) {
	if (!GDVIRTUAL_IS_OVERRIDDEN(_download_sync)) {
		return ERR_UNAVAILABLE;
	}

	TypedArray<Dictionary> requests;
	requests.reserve(p_requests.size());
	for (const Request &request : p_requests) {
		requests.push_back((Dictionary)request);
	}

	Error err = ERR_UNAVAILABLE;
	GDVIRTUAL_CALL(_download_sync, requests, err);
	return err;
}

void ResourceProviderExtension::process() {
	GDVIRTUAL_CALL(_process);
}
