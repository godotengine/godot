/**************************************************************************/
/*  test_memory.cpp                                                           */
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

TEST_FORCE_LINK(test_memory)

#include "core/os/memory.h"

namespace TestMemory {

TEST_CASE("[Memory] Allocate and free") {
	void *ptr = Memory::alloc_static(100);

	REQUIRE_NE(ptr, nullptr);

	Memory::free_static(ptr, false);

}


TEST_CASE("[Memory] Alloc_static overflow") {
	ERR_PRINT_OFF;
	void *ptr = Memory::alloc_static(SIZE_MAX, true);
	ERR_PRINT_ON;
	CHECK_EQ(ptr, nullptr);
}

TEST_CASE("[Memory] Realloc_static overflow") {
	void *ptr = Memory::alloc_static(4, true);
	REQUIRE_NE(ptr, nullptr);
	ERR_PRINT_OFF;
	void *ptr2 = Memory::realloc_static(ptr, SIZE_MAX, true);
	ERR_PRINT_ON;
	REQUIRE_EQ(ptr2, nullptr);
	Memory::free_static(ptr, true);
}
} // namespace TestMemory
