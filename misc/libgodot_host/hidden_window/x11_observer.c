/**************************************************************************/
/*  x11_observer.c                                                        */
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

#include <X11/Xlib.h>
#include <stdio.h>
#include <stdlib.h>

// Observe the same root-window client message a window manager receives, even for an unmapped window.
int main(int argc, char **argv) {
	Display *display = XOpenDisplay(NULL);
	if (argc != 2 || !display) {
		return 1;
	}
	Window window = strtoul(argv[1], NULL, 10);
	Atom active = XInternAtom(display, "_NET_ACTIVE_WINDOW", False);
	XSelectInput(display, DefaultRootWindow(display), SubstructureNotifyMask);
	XSync(display, False);
	puts("ready");
	fflush(stdout);
	if (getchar() == EOF) {
		return 1;
	}

	XWindowAttributes attributes;
	if (!XGetWindowAttributes(display, window, &attributes)) {
		return 1;
	}
	XEvent event;
	int requested = 0;
	while (XCheckTypedWindowEvent(display, window, ClientMessage, &event)) {
		requested |= event.xclient.message_type == active;
	}
	printf("%s %s\n", attributes.map_state == IsUnmapped ? "hidden" : "mapped", requested ? "requested" : "quiet");
	XCloseDisplay(display);
	return 0;
}
