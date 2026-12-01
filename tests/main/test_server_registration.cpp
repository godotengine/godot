/**************************************************************************/
/*  test_server_registration.cpp                                          */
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

#include "tests/test_macros.h"

TEST_FORCE_LINK(test_server_registration)

#include "servers/display/accessibility_server.h"
#include "servers/display/display_server.h"

namespace TestServerRegistration {

static Vector<String> no_rendering_drivers() {
	return Vector<String>();
}

TEST_CASE("[DisplayServer] Registering the same driver twice keeps one entry") {
	const int before = DisplayServer::get_create_function_count();
	DisplayServer::register_create_function("registration_test", nullptr, no_rendering_drivers);
	DisplayServer::register_create_function("registration_test", nullptr, no_rendering_drivers);
	CHECK(DisplayServer::get_create_function_count() == before + 1);
}

TEST_CASE("[AccessibilityServer] Registering the same driver twice keeps one entry") {
	const int before = AccessibilityServer::get_create_function_count();
	AccessibilityServer::register_create_function("registration_test", nullptr);
	AccessibilityServer::register_create_function("registration_test", nullptr);
	CHECK(AccessibilityServer::get_create_function_count() == before + 1);
}

} // namespace TestServerRegistration
