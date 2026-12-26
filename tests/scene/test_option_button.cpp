/**************************************************************************/
/*  test_option_button.cpp                                                */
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

TEST_FORCE_LINK(test_option_button)

#ifndef ADVANCED_GUI_DISABLED

#include "core/input/input.h"
#include "scene/gui/option_button.h"
#include "scene/gui/popup_menu.h"
#include "scene/main/scene_tree.h"
#include "scene/main/window.h"
#include "tests/display_server_mock.h"
#include "tests/signal_watcher.h"

namespace TestOptionButton {

TEST_CASE("[SceneTree][OptionButton] Initialization") {
	OptionButton *test_opt = memnew(OptionButton);

	SUBCASE("There should be no options right after initialization") {
		CHECK_FALSE(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 0);
	}

	memdelete(test_opt);
}

TEST_CASE("[SceneTree][OptionButton] Single item") {
	OptionButton *test_opt = memnew(OptionButton);

	SUBCASE("There should a single item after after adding one") {
		test_opt->add_item("single", 1013);

		CHECK(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 1);
		CHECK(test_opt->get_item_index(1013) == 0);
		CHECK(test_opt->get_item_id(0) == 1013);

		test_opt->remove_item(0);

		CHECK_FALSE(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 0);
	}

	SUBCASE("There should a single item after after adding an icon") {
		Ref<Texture2D> test_icon = memnew(Texture2D);
		test_opt->add_icon_item(test_icon, "icon", 345);

		CHECK(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 1);
		CHECK(test_opt->get_item_index(345) == 0);
		CHECK(test_opt->get_item_id(0) == 345);

		test_opt->remove_item(0);

		CHECK_FALSE(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 0);
	}

	memdelete(test_opt);
}

TEST_CASE("[SceneTree][OptionButton] Many items") {
	OptionButton *test_opt = memnew(OptionButton);

	SUBCASE("Creating a complex structure and checking getters") {
		// Regular item at index 0.
		Ref<Texture2D> test_icon1 = memnew(Texture2D);
		Ref<Texture2D> test_icon2 = memnew(Texture2D);
		// Regular item at index 3.
		Ref<Texture2D> test_icon4 = memnew(Texture2D);

		test_opt->add_item("first", 100);
		test_opt->add_icon_item(test_icon1, "second_icon", 101);
		test_opt->add_icon_item(test_icon2, "third_icon", 102);
		test_opt->add_item("fourth", 104);
		test_opt->add_icon_item(test_icon4, "fifth_icon", 104);

		// Disable test_icon4.
		test_opt->set_item_disabled(4, true);

		CHECK(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 5);

		// Check for test_icon2.
		CHECK(test_opt->get_item_index(102) == 2);
		CHECK(test_opt->get_item_id(2) == 102);

		// Remove the two regular items.
		test_opt->remove_item(3);
		test_opt->remove_item(0);

		CHECK(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 3);

		// Check test_icon4.
		CHECK(test_opt->get_item_index(104) == 2);
		CHECK(test_opt->get_item_id(2) == 104);

		// Remove the two non-disabled icon items.
		test_opt->remove_item(1);
		test_opt->remove_item(0);

		CHECK_FALSE(test_opt->has_selectable_items());
		CHECK(test_opt->get_item_count() == 1);
	}

	SUBCASE("Getters and setters not related to structure") {
		test_opt->add_item("regular", 2019);

		Ref<Texture2D> test_icon = memnew(Texture2D);
		test_opt->add_icon_item(test_icon, "icon", 3092);

		// item_text.
		test_opt->set_item_text(0, "example text");
		CHECK(test_opt->get_item_text(0) == "example text");

		// item_metadata.
		Dictionary m;
		m["bool"] = true;
		m["String"] = "yes";
		test_opt->set_item_metadata(1, m);
		CHECK(test_opt->get_item_metadata(1) == m);

		// item_tooltip.
		test_opt->set_item_tooltip(0, "tooltip guide");
		CHECK(test_opt->get_item_tooltip(0) == "tooltip guide");

		test_opt->remove_item(1);
		test_opt->remove_item(0);
	}

	memdelete(test_opt);
}

TEST_CASE("[SceneTree][OptionButton] Tapping a release-mode dropdown twice") {
	OptionButton *test_opt = memnew(OptionButton);
	SceneTree::get_singleton()->get_root()->add_child(test_opt);
	test_opt->set_size(Size2(400, 200));
	test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_RELEASE);
	test_opt->add_item("Item");
	PopupMenu *popup = test_opt->get_popup();

	SIGNAL_WATCH(test_opt, "pressed");
	Array pressed_args;
	pressed_args.push_back(Array());

	const Point2 tap_position = Point2(100, 100);

	// The first tap opens the popup.
	SEND_GUI_TOUCH_EVENT(tap_position, true, false);
	SEND_GUI_TOUCH_EVENT(tap_position, false, false);
	CHECK(popup->is_visible());
	SIGNAL_CHECK("pressed", pressed_args);
	SIGNAL_DISCARD("pressed");

	popup->hide();

	// Tap again while a mouse button is held, like the one a touchscreen emulates.
	// Reopening the popup drops the mouse focus, which sends the button a fake release.
	// That must not activate it a second time (GH-126818).
	SEND_GUI_MOUSE_BUTTON_EVENT(tap_position, MouseButton::LEFT, MouseButtonMask::LEFT, Key::NONE);
	CHECK_FALSE(popup->is_visible());
	SEND_GUI_TOUCH_EVENT(tap_position, true, false);
	SEND_GUI_TOUCH_EVENT(tap_position, false, false);

	CHECK(popup->is_visible());
	SIGNAL_CHECK("pressed", pressed_args);

	SEND_GUI_MOUSE_BUTTON_RELEASED_EVENT(tap_position, MouseButton::LEFT, MouseButtonMask::NONE, Key::NONE);

	SIGNAL_UNWATCH(test_opt, "pressed");
	memdelete(test_opt);
}

TEST_CASE("[SceneTree][OptionButton] Activating the button while its popup is open closes the popup") {
	OptionButton *test_opt = memnew(OptionButton);
	SceneTree::get_singleton()->get_root()->add_child(test_opt);
	test_opt->set_size(Size2(400, 200));
	test_opt->add_item("Item");
	PopupMenu *popup = test_opt->get_popup();

	const bool was_emulating_mouse = Input::get_singleton()->is_emulating_mouse_from_touch();
	Input::get_singleton()->set_emulate_mouse_from_touch(true);
	bool use_touch = true;

	SUBCASE("Touch, press mode") {
		test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_PRESS);
	}
	SUBCASE("Touch, release mode") {
		test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_RELEASE);
	}
	SUBCASE("Mouse, press mode") {
		use_touch = false;
		test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_PRESS);
	}
	SUBCASE("Mouse, release mode") {
		use_touch = false;
		test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_RELEASE);
	}

	const Point2 position = Point2(100, 100);
	if (!use_touch) {
		SEND_GUI_MOUSE_MOTION_EVENT(position, MouseButtonMask::NONE, Key::NONE);
	}

	SIGNAL_WATCH(test_opt, "toggled");

	// Open, close, then open again.
	for (int i = 0; i < 3; i++) {
		CAPTURE(i);
		if (use_touch) {
			SEND_GUI_TOUCH_EVENT(position, true, false);
			SEND_GUI_TOUCH_EVENT(position, false, false);
		} else {
			SEND_GUI_MOUSE_BUTTON_EVENT(position, MouseButton::LEFT, MouseButtonMask::LEFT, Key::NONE);
			SEND_GUI_MOUSE_BUTTON_RELEASED_EVENT(position, MouseButton::LEFT, MouseButtonMask::NONE, Key::NONE);
		}
		const bool should_be_open = i != 1;
		CHECK(popup->is_visible() == should_be_open);
		CHECK(test_opt->is_pressed() == should_be_open);
		Array toggled_args = { { should_be_open } };
		SIGNAL_CHECK("toggled", toggled_args);
	}

	SIGNAL_UNWATCH(test_opt, "toggled");

	Input::get_singleton()->set_emulate_mouse_from_touch(was_emulating_mouse);
	memdelete(test_opt);
}

TEST_CASE("[SceneTree][OptionButton] Holding a closing press doesn't reopen the popup") {
	OptionButton *test_opt = memnew(OptionButton);
	SceneTree::get_singleton()->get_root()->add_child(test_opt);
	test_opt->set_size(Size2(400, 200));
	test_opt->set_action_mode(BaseButton::ACTION_MODE_BUTTON_RELEASE);
	test_opt->add_item("Item");
	PopupMenu *popup = test_opt->get_popup();

	const bool was_emulating_mouse = Input::get_singleton()->is_emulating_mouse_from_touch();
	Input::get_singleton()->set_emulate_mouse_from_touch(true);

	test_opt->show_popup();
	MessageQueue::get_singleton()->flush();
	REQUIRE(popup->is_visible());

	const Point2 position = Point2(100, 100);
	Ref<InputEventScreenTouch> touch;
	touch.instantiate();
	touch->set_position(position);
	touch->set_pressed(true);
	_SEND_DISPLAYSERVER_EVENT(touch);
	MessageQueue::get_singleton()->flush();
	CHECK_FALSE(popup->is_visible());

	SUBCASE("Original touch canceled first") {
		// Android cancels the original touch before reporting the long press.
		touch = touch->duplicate();
		touch->set_pressed(false);
		touch->set_canceled(true);
		_SEND_DISPLAYSERVER_EVENT(touch);
		MessageQueue::get_singleton()->flush();
	}
	SUBCASE("Without cancellation") {
	}

	touch = touch->duplicate();
	touch->set_canceled(false);
	touch->set_pressed(true);
	touch->set_long_press(true);
	_SEND_DISPLAYSERVER_EVENT(touch);
	MessageQueue::get_singleton()->flush();
	SEND_GUI_TOUCH_EVENT(position, false, false);
	CHECK_FALSE(popup->is_visible());
	CHECK_FALSE(test_opt->is_pressed());

	// The next tap must open the popup again.
	SEND_GUI_TOUCH_EVENT(position, true, false);
	SEND_GUI_TOUCH_EVENT(position, false, false);
	CHECK(popup->is_visible());

	Input::get_singleton()->set_emulate_mouse_from_touch(was_emulating_mouse);
	memdelete(test_opt);
}

} // namespace TestOptionButton

#endif // ADVANCED_GUI_DISABLED
