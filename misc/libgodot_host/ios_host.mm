/**************************************************************************/
/*  ios_host.mm                                                           */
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

#include "core/error/error_list.h"
#import "drivers/apple_embedded/godot_renderer.h"

#import "platform/ios/libgodot_ios.h"

#include <cstdio>
#include <cstdlib>

struct Callbacks {
	int started = 0;
	int quit = 0;
};

static void on_started(void *p_userdata) {
	static_cast<Callbacks *>(p_userdata)->started++;
}

static void on_quit(void *p_userdata) {
	static_cast<Callbacks *>(p_userdata)->quit++;
}

static void check(bool p_condition, const char *p_message) {
	if (!p_condition) {
		fprintf(stderr, "%s\n", p_message);
		exit(EXIT_FAILURE);
	}
}

static void start() {
	GDTRenderer *renderer = [GDTRenderer new];
	[renderer setUpProjectDataShowingBootLogo:NO];
	[renderer setUp];
	[renderer setUp];
}

int main(int argc, char **argv) {
	@autoreleasepool {
		check(argc == 2, "Pass the test project directory");
		char *empty[] = { nullptr };
		check(libgodot_ios_create(0, argv, nullptr) == ERR_INVALID_PARAMETER, "Accepted empty argc");
		check(libgodot_ios_create(1, nullptr, nullptr) == ERR_INVALID_PARAMETER, "Accepted null argv");
		check(libgodot_ios_create(1, empty, nullptr) == ERR_INVALID_PARAMETER, "Accepted missing program name");
		check(!libgodot_ios_is_created(), "Invalid arguments left an instance");

		char headless[] = "--headless", audio_driver[] = "--audio-driver", dummy[] = "Dummy", path[] = "--path";
		char main_loop[] = "--main-loop", invalid_loop[] = "Object";
		char *args[] = { argv[0], headless, audio_driver, dummy, path, argv[1], main_loop, invalid_loop, nullptr };
		check(libgodot_ios_create(5, args, nullptr) != OK, "Accepted --path without its argument");
		check(!libgodot_ios_is_created(), "Failed setup left an instance");

		Callbacks first;
		libgodot_ios_set_callbacks(on_started, on_quit, &first);
		check(libgodot_ios_create(8, args, nullptr) == OK, "Could not set up failing main loop");
		check(libgodot_ios_create(8, args, nullptr) == ERR_ALREADY_IN_USE, "Accepted a concurrent instance");
		start();
		check(!libgodot_ios_is_running() && first.started == 0 && first.quit == 1, "Failed start must notify quit once");
		libgodot_ios_terminate();
		check(!libgodot_ios_is_created() && !libgodot_ios_is_running(), "Terminate left an instance");

		check(libgodot_ios_create(8, args, nullptr) == OK, "Could not re-create after failed start");
		start();
		check(first.quit == 1, "Terminate kept the old quit callback");
		libgodot_ios_terminate();

		check(libgodot_ios_create(6, args, nullptr) == OK, "Could not re-create with a valid project");
		start();
		check(libgodot_ios_is_running() && first.started == 0, "Terminate kept the old started callback");
		libgodot_ios_terminate();

		Callbacks next;
		libgodot_ios_set_callbacks(on_started, on_quit, &next);
		check(libgodot_ios_create(6, args, nullptr) == OK, "Could not re-create after successful start");
		start();
		check(libgodot_ios_is_running() && next.started == 1 && next.quit == 0, "New host did not receive started");
		libgodot_ios_terminate();
		puts("IOS_HOST_TEST_PASSED");
		return EXIT_SUCCESS;
	}
}
