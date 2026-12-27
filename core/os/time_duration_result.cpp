/**************************************************************************/
/*  time_duration_result.cpp                                              */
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

#include "time_duration_result.h"

#include "core/object/class_db.h"
#include "core/os/os.h"
#include "core/os/time.h"

double DurationResult::_take_time_unit(double *p_seconds, double p_sec_time_unit) {
	double count_within_this_time = Math::floor(*p_seconds / p_sec_time_unit);
	*p_seconds = *p_seconds - count_within_this_time * p_sec_time_unit;
	return count_within_this_time;
}

void DurationResult::set_data(double p_duration_seconds, BitField<DurationComponent> p_components) {
	components = p_components;

	milliseconds = -1.0;
	seconds = -1.0;
	minutes = -1.0;
	hours = -1.0;
	days = -1.0;
	weeks = -1.0;
	months = -1.0;
	years = -1.0;
	remaining_seconds = -1.0;

	if (p_components.has_flag(DURATION_YEARS)) {
		years = _take_time_unit(&p_duration_seconds, SEC_PER_YEAR);
	}

	if (p_components.has_flag(DURATION_MONTHS)) {
		months = _take_time_unit(&p_duration_seconds, SEC_PER_MONTH);
	}

	if (p_components.has_flag(DURATION_WEEKS)) {
		weeks = _take_time_unit(&p_duration_seconds, SEC_PER_WEEK);
	}

	if (p_components.has_flag(DURATION_DAYS)) {
		days = _take_time_unit(&p_duration_seconds, SEC_PER_DAY);
	}

	if (p_components.has_flag(DURATION_HOURS)) {
		hours = _take_time_unit(&p_duration_seconds, SEC_PER_HOUR);
	}

	if (p_components.has_flag(DURATION_MINUTES)) {
		minutes = _take_time_unit(&p_duration_seconds, SEC_PER_MINUTE);
	}

	if (p_components.has_flag(DURATION_SECONDS)) {
		seconds = _take_time_unit(&p_duration_seconds, 1.0);
	}

	if (p_components.has_flag(DURATION_MILLISECONDS)) {
		milliseconds = _take_time_unit(&p_duration_seconds, SEC_PER_MILLISECOND);
	}

	remaining_seconds = p_duration_seconds;
}

Dictionary DurationResult::get_dictionary() const {
	Dictionary dict;

	if (components.has_flag(DURATION_YEARS)) {
		dict[StringName("years")] = years;
	}
	if (components.has_flag(DURATION_MONTHS)) {
		dict[StringName("months")] = months;
	}
	if (components.has_flag(DURATION_WEEKS)) {
		dict[StringName("weeks")] = weeks;
	}
	if (components.has_flag(DURATION_DAYS)) {
		dict[StringName("days")] = days;
	}
	if (components.has_flag(DURATION_HOURS)) {
		dict[StringName("hours")] = hours;
	}
	if (components.has_flag(DURATION_MINUTES)) {
		dict[StringName("minutes")] = minutes;
	}
	if (components.has_flag(DURATION_SECONDS)) {
		dict[StringName("seconds")] = seconds;
	}
	if (components.has_flag(DURATION_MILLISECONDS)) {
		dict[StringName("milliseconds")] = milliseconds;
	}

	dict[StringName("remaining_seconds")] = remaining_seconds;
	return dict;
}

BitField<DurationComponent> DurationResult::get_components() const {
	return components;
}

void DurationResult::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_milliseconds"), &DurationResult::get_milliseconds);
	ClassDB::bind_method(D_METHOD("get_seconds"), &DurationResult::get_seconds);
	ClassDB::bind_method(D_METHOD("get_minutes"), &DurationResult::get_minutes);
	ClassDB::bind_method(D_METHOD("get_hours"), &DurationResult::get_hours);
	ClassDB::bind_method(D_METHOD("get_days"), &DurationResult::get_days);
	ClassDB::bind_method(D_METHOD("get_weeks"), &DurationResult::get_weeks);
	ClassDB::bind_method(D_METHOD("get_months"), &DurationResult::get_months);
	ClassDB::bind_method(D_METHOD("get_years"), &DurationResult::get_years);
	ClassDB::bind_method(D_METHOD("get_remaining_seconds"), &DurationResult::get_remaining_seconds);
	ClassDB::bind_method(D_METHOD("get_components"), &DurationResult::get_components);

	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "milliseconds"), "", "get_milliseconds");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "seconds"), "", "get_seconds");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "minutes"), "", "get_minutes");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "hours"), "", "get_hours");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "days"), "", "get_days");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "weeks"), "", "get_weeks");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "months"), "", "get_months");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "years"), "", "get_years");
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "remaining_seconds"), "", "get_remaining_seconds");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "components", PROPERTY_HINT_FLAGS), "", "get_components");
}
