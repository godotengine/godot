/**************************************************************************/
/*  godot_keyboard_input_view.mm                                          */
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

#import "godot_keyboard_input_view.h"

#include "core/os/keyboard.h"
#import "drivers/apple_embedded/display_server_apple_embedded.h"
#ifdef TVOS_ENABLED
#import "drivers/apple_embedded/godot_app_delegate_service_apple_embedded.h"
#import "drivers/apple_embedded/godot_view_controller.h"
#endif
#import "drivers/apple_embedded/os_apple_embedded.h"

#ifndef TVOS_ENABLED

@interface GDTKeyboardInputView () <UITextViewDelegate>

@property(nonatomic, copy) NSString *previousText;
@property(nonatomic, assign) NSRange previousSelectedRange;

@end

@implementation GDTKeyboardInputView

- (instancetype)initWithCoder:(NSCoder *)coder {
	self = [super initWithCoder:coder];

	if (self) {
		[self godot_commonInit];
	}

	return self;
}

- (instancetype)initWithFrame:(CGRect)frame textContainer:(NSTextContainer *)textContainer {
	self = [super initWithFrame:frame textContainer:textContainer];

	if (self) {
		[self godot_commonInit];
	}

	return self;
}

- (void)godot_commonInit {
	self.hidden = YES;
	self.delegate = self;

	[[NSNotificationCenter defaultCenter] addObserver:self
											 selector:@selector(observeTextChange:)
												 name:UITextViewTextDidChangeNotification
											   object:self];
}

- (void)dealloc {
	self.delegate = nil;
	[[NSNotificationCenter defaultCenter] removeObserver:self];
}

// MARK: Keyboard

- (BOOL)canBecomeFirstResponder {
	return YES;
}

- (BOOL)becomeFirstResponderWithString:(NSString *)existingString cursorStart:(NSInteger)start cursorEnd:(NSInteger)end {
	self.text = existingString;
	self.previousText = existingString;

	NSInteger safeStartIndex = MAX(start, 0);

	NSRange textRange;

	// Either a simple cursor or a selection.
	if (end > 0) {
		textRange = NSMakeRange(safeStartIndex, end - start);
	} else {
		textRange = NSMakeRange(safeStartIndex, 0);
	}

	self.selectedRange = textRange;
	self.previousSelectedRange = textRange;

	return [self becomeFirstResponder];
}

- (BOOL)resignFirstResponder {
	self.text = nil;
	self.previousText = nil;
	return [super resignFirstResponder];
}

// MARK: OS Messages

- (void)deleteText:(NSInteger)charactersToDelete {
	for (int i = 0; i < charactersToDelete; i++) {
		DisplayServerAppleEmbedded::get_singleton()->key(Key::BACKSPACE, 0, Key::BACKSPACE, Key::NONE, 0, true, KeyLocation::UNSPECIFIED);
		DisplayServerAppleEmbedded::get_singleton()->key(Key::BACKSPACE, 0, Key::BACKSPACE, Key::NONE, 0, false, KeyLocation::UNSPECIFIED);
	}
}

- (void)enterText:(NSString *)substring {
	String characters = String::utf8([substring UTF8String]);

	for (int i = 0; i < characters.size(); i++) {
		int character = characters[i];
		Key key = Key::NONE;

		if (character == '\t') { // 0x09
			key = Key::TAB;
		} else if (character == '\n') { // 0x0A
			key = Key::ENTER;
		} else if (character == 0x2006) {
			key = Key::SPACE;
		}

		DisplayServerAppleEmbedded::get_singleton()->key(key, character, key, Key::NONE, 0, true, KeyLocation::UNSPECIFIED);
		DisplayServerAppleEmbedded::get_singleton()->key(key, character, key, Key::NONE, 0, false, KeyLocation::UNSPECIFIED);
	}
}

// MARK: Observer

- (void)observeTextChange:(NSNotification *)notification {
	if (notification.object != self) {
		return;
	}

	NSString *substringToDelete = nil;
	if (self.previousSelectedRange.length == 0) {
		// Get previous text to delete.
		substringToDelete = [self.previousText substringToIndex:self.previousSelectedRange.location];
	} else {
		// If text was previously selected we are sending only one `backspace`. It will remove all text from text input.
		[self deleteText:1];
	}

	NSString *substringToEnter = nil;
	if (self.selectedRange.length == 0) {
		// If previous cursor had a selection we have to calculate an inserted text.
		if (self.previousSelectedRange.length != 0) {
			NSInteger rangeEnd = self.selectedRange.location + self.selectedRange.length;
			NSInteger rangeStart = MIN(self.previousSelectedRange.location, self.selectedRange.location);
			NSInteger rangeLength = MAX(0, rangeEnd - rangeStart);

			NSRange calculatedRange;

			if (rangeLength >= 0) {
				calculatedRange = NSMakeRange(rangeStart, rangeLength);
			} else {
				calculatedRange = NSMakeRange(rangeStart, 0);
			}

			substringToEnter = [self.text substringWithRange:calculatedRange];
		} else {
			substringToEnter = [self.text substringToIndex:self.selectedRange.location];
		}
	} else {
		substringToEnter = [self.text substringWithRange:self.selectedRange];
	}

	NSInteger skip = 0;
	if (substringToDelete != nil) {
		for (NSUInteger i = 0; i < MIN([substringToDelete length], [substringToEnter length]); i++) {
			if ([substringToDelete characterAtIndex:i] == [substringToEnter characterAtIndex:i]) {
				skip++;
			} else {
				break;
			}
		}
		[self deleteText:[substringToDelete length] - skip]; // Delete changed part of previous text.
	}
	[self enterText:[substringToEnter substringFromIndex:skip]]; // Enter changed part of new text.

	self.previousText = self.text;
	self.previousSelectedRange = self.selectedRange;
}

@end

#else // TVOS_ENABLED

static void _send_key(Key p_key, char32_t p_char = 0, NSInteger p_modifier = 0) {
	DisplayServerAppleEmbedded::get_singleton()->key(p_key, p_char, p_key, Key::NONE, p_modifier, true, KeyLocation::UNSPECIFIED);
	DisplayServerAppleEmbedded::get_singleton()->key(p_key, p_char, p_key, Key::NONE, p_modifier, false, KeyLocation::UNSPECIFIED);
}

// Gives the input of the remote and of game controllers to the system keyboard, or back to the game.
static void _set_system_input_enabled(bool p_enabled) {
	GDTAppDelegateService.viewController.controllerUserInteractionEnabled = p_enabled;
	OS_AppleEmbedded::get_singleton()->set_joypad_input_enabled(!p_enabled);
}

@interface GDTKeyboardInputView () <UITextFieldDelegate>

@property(nonatomic, copy) NSString *previousText;
@property(nonatomic, assign) BOOL editingWithHardwareKeyboard;
@property(nonatomic, assign) BOOL discardingText;

@end

// The system keyboard covers the screen and shows the text while the user edits it, so the
// control in the game gets the result once, when editing ends.
@implementation GDTKeyboardInputView

- (instancetype)initWithFrame:(CGRect)frame {
	self = [super initWithFrame:frame];

	if (self) {
		self.hidden = YES;
		self.delegate = self;
	}

	return self;
}

- (BOOL)canBecomeFirstResponder {
	return YES;
}

// UIKit must not move focus to this hidden view.
- (BOOL)canBecomeFocused {
	return NO;
}

- (BOOL)becomeFirstResponderWithString:(NSString *)existingString cursorStart:(NSInteger)start cursorEnd:(NSInteger)end {
	if (self.isFirstResponder) {
		return YES;
	}

	// The user opened the text control with a hardware keyboard, and can type in it directly.
	if (GCKeyboard.coalescedKeyboard.keyboardInput.anyKeyPressed) {
		self.editingWithHardwareKeyboard = !self.multiline;
		return NO;
	}

	// A text field cannot show line breaks. Insert at the caret, so that the existing lines are kept.
	if (self.multiline && [existingString rangeOfCharacterFromSet:NSCharacterSet.newlineCharacterSet].location != NSNotFound) {
		existingString = @"";
	}
	self.text = existingString;
	self.previousText = existingString;

	_set_system_input_enabled(true);
	if (![self becomeFirstResponder]) {
		_set_system_input_enabled(false);
		return NO;
	}
	return YES;
}

- (BOOL)resignFirstResponder {
	self.editingWithHardwareKeyboard = NO;
	return [super resignFirstResponder];
}

- (void)discardEditing {
	self.discardingText = YES;
	[self resignFirstResponder];
	self.discardingText = NO;
}

- (BOOL)textFieldShouldReturn:(UITextField *)textField {
	[self resignFirstResponder];
	return YES;
}

- (void)textFieldDidEndEditing:(UITextField *)textField reason:(UITextFieldDidEndEditingReason)reason {
	_set_system_input_enabled(false);

	const String previous = String::utf8(self.previousText.UTF8String);
	const String current = String::utf8(self.text.UTF8String);
	self.text = nil;
	self.previousText = nil;

	// The control that opened the keyboard may no longer have focus, so keys could go to another control.
	if (self.discardingText || !DisplayServerAppleEmbedded::get_singleton()) {
		return;
	}

	if (reason == UITextFieldDidEndEditingReasonCancelled) {
		if (!self.multiline) {
			_send_key(Key::ESCAPE); // Ends editing in `LineEdit`.
		}
		return;
	}

	if (current != previous) {
		int common = 0;
		while (common < previous.length() && common < current.length() && previous[common] == current[common]) {
			common++;
		}
		if (!previous.is_empty()) {
			// Move the caret to the end of the text and delete the part that changed.
			_send_key(Key::END);
			for (int i = common; i < previous.length(); i++) {
				_send_key(Key::BACKSPACE);
			}
		}
		for (int i = common; i < current.length(); i++) {
			_send_key(Key::NONE, current[i]);
		}
	}

	if (!self.multiline) {
		_send_key(Key::ENTER); // Submits the text in `LineEdit`.
	}
}

@end

#endif // TVOS_ENABLED
