/**************************************************************************/
/*  godot_view_renderer.mm                                                */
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

#import "godot_view_renderer.h"

#include <cstdio>

#include "core/string/ustring.h"
#include "core/templates/list.h"

extern bool apple_embedded_relaunch(const List<String> &p_args);

#include "core/config/project_settings.h"
#include "core/input/input.h"
#include "core/input/input_event.h"
#include "core/os/keyboard.h"
#include "core/os/os.h"
#import "drivers/apple_embedded/display_server_apple_embedded.h"
#import "drivers/apple_embedded/os_apple_embedded.h"
#include "main/main.h"
#include "servers/audio/audio_server.h"

#import <AudioToolbox/AudioServices.h>
#import <CoreMotion/CoreMotion.h>
#import <GameController/GameController.h>
#import <QuartzCore/QuartzCore.h>
#import <UIKit/UIKit.h>

@interface GDTViewRenderer ()

@property(assign, nonatomic) BOOL hasFinishedProjectDataSetup;
@property(assign, nonatomic) BOOL hasStartedMain;
@property(assign, nonatomic) BOOL hasFinishedSetup;
@property(strong, nonatomic) UIButton *nrgStopButton;

@end

@implementation GDTViewRenderer

- (BOOL)setupView:(UIView *)view {
	fprintf(stderr, "NRG: setupView finished=%d project=%d started=%d\n", self.hasFinishedSetup, self.hasFinishedProjectDataSetup, self.hasStartedMain);
	if (self.hasFinishedSetup) {
		return NO;
	}

	if (!OS::get_singleton()) {
		exit(0);
	}

	if (!self.hasFinishedProjectDataSetup) {
		[self setupProjectData];
		return YES;
	}

	if (!self.hasStartedMain) {
		self.hasStartedMain = YES;
		fprintf(stderr, "NRG: before OS start\n");
		OS_AppleEmbedded::get_singleton()->start();
		fprintf(stderr, "NRG: after OS start\n");
		return YES;
	}

	self.hasFinishedSetup = YES;

	return NO;
}

- (void)setupProjectData {
	self.hasFinishedProjectDataSetup = YES;

	fprintf(stderr, "NRG: before Main::setup2\n");
	Main::setup2();
	fprintf(stderr, "NRG: after Main::setup2\n");

	// this might be necessary before here
	NSDictionary *dict = [[NSBundle mainBundle] infoDictionary];
	for (NSString *key in dict) {
		NSObject *value = [dict objectForKey:key];
		String ukey = String::utf8([key UTF8String]);

		// we need a NSObject to Variant conversor

		if ([value isKindOfClass:[NSString class]]) {
			NSString *str = (NSString *)value;
			String uval = String::utf8([str UTF8String]);

			ProjectSettings::get_singleton()->set("Info.plist/" + ukey, uval);

		} else if ([value isKindOfClass:[NSNumber class]]) {
			NSNumber *n = (NSNumber *)value;
			double dval = [n doubleValue];

			ProjectSettings::get_singleton()->set("Info.plist/" + ukey, dval);
		}
		// do stuff
	}
}

- (void)nrgStopPressed {
	OS_AppleEmbedded::get_singleton()->nrg_request_quit_current();
}

- (void)renderOnView:(UIView *)view {
	static int nrg_frame = 0;
	if (nrg_frame < 5) { fprintf(stderr, "NRG: renderOnView frame %d\n", nrg_frame); }
	nrg_frame++;
	OS_AppleEmbedded *os = OS_AppleEmbedded::get_singleton();
	if (!os) {
		return;
	}

	bool exit_requested = os->iterate();

	// NRG Engine: Stop overlay while a Play session runs in-process.
	BOOL show_stop = os->nrg_has_return_to_editor() ? YES : NO;
	if (show_stop && !self.nrgStopButton) {
		UIButton *button = [UIButton buttonWithType:UIButtonTypeSystem];
		[button setTitle:@"\u25a0 Stop" forState:UIControlStateNormal];
		[button setTitleColor:[UIColor whiteColor] forState:UIControlStateNormal];
		button.backgroundColor = [[UIColor blackColor] colorWithAlphaComponent:0.55];
		button.layer.cornerRadius = 10;
		button.titleLabel.font = [UIFont boldSystemFontOfSize:15];
		[button addTarget:self action:@selector(nrgStopPressed) forControlEvents:UIControlEventTouchUpInside];
		self.nrgStopButton = button;
		[view addSubview:button];
	}
	if (self.nrgStopButton) {
		self.nrgStopButton.hidden = !show_stop;
		if (show_stop) {
			CGFloat w = 92;
			CGFloat h = 40;
			self.nrgStopButton.frame = CGRectMake(view.bounds.size.width - w - 14, 14, w, h);
			[view bringSubviewToFront:self.nrgStopButton];
		}
	}

	if (exit_requested) {
		// NRG Engine single-process relaunch: pending create_instance
		// arguments win; otherwise, if a Play session just ended,
		// return to the editor. A plain quit with neither stays quit
		// (the view stops iterating on a torn-down instance).
		List<String> args;
		if (os->nrg_take_pending_relaunch(args) || os->nrg_take_return_args(args)) {
			apple_embedded_relaunch(args);
		}
	}
}

@end
