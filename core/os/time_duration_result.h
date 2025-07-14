/**************************************************************************/
/*  time_duration_result.h                                                */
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

#pragma once

#include "core/object/object.h"
#include "core/object/ref_counted.h"
#include "core/os/time_enums.h"
#include "core/variant/type_info.h"

// These values line up with the std::chrono::duration helper types,
// according to https://en.cppreference.com/w/cpp/chrono/duration.html.
// A month having 4.348125 weeks in it is... strange, I admit. But according
// to cppreference.com, using this definition for the length of a month brings it
// to 1/12 of a 365.2425-day year.
#define SEC_PER_MILLISECOND 0.001
#define SEC_PER_MINUTE 60.0
#define SEC_PER_HOUR (SEC_PER_MINUTE * 60.0) // 3,600 secs
#define SEC_PER_DAY (SEC_PER_HOUR * 24.0) // 86,400 secs
#define SEC_PER_WEEK (SEC_PER_DAY * 7.0) // 604,800 secs
#define SEC_PER_MONTH (SEC_PER_WEEK * 4.348125) // 2,629,746 secs
#define SEC_PER_YEAR (SEC_PER_MONTH * 12.0) // 31,556,952 secs

class DurationResult : public RefCounted {
	GDCLASS(DurationResult, RefCounted);

	friend class Time;

	BitField<DurationComponent> components;

	double milliseconds = -1.0;
	double seconds = -1.0;
	double minutes = -1.0;
	double hours = -1.0;
	double days = -1.0;
	double weeks = -1.0;
	double months = -1.0;
	double years = -1.0;
	double remaining_seconds = -1.0;

	static double _take_time_unit(double *p_seconds, double p_sec_time_unit);
	void set_data(double p_duration_seconds, BitField<DurationComponent> p_components);

	static void _bind_methods();

public:
	double get_milliseconds() const { return milliseconds; }
	double get_seconds() const { return seconds; }
	double get_minutes() const { return minutes; }
	double get_hours() const { return hours; }
	double get_days() const { return days; }
	double get_weeks() const { return weeks; }
	double get_months() const { return months; }
	double get_years() const { return years; }
	double get_remaining_seconds() const { return remaining_seconds; }
	BitField<DurationComponent> get_components() const { return components; }
	Dictionary get_dictionary() const;
};
