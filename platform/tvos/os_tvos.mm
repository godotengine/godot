/**************************************************************************/
/*  os_tvos.mm                                                            */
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

#import "os_tvos.h"

#import "display_server_tvos.h"

#include "drivers/unix/dir_access_unix.h"
#include "drivers/unix/file_access_unix.h"

#ifdef TVOS_ENABLED

// tvOS apps have no persistent local storage, so `user://` is not available.

class FileAccessUserDataTVOS : public FileAccessUnix {
	GDSOFTCLASS(FileAccessUserDataTVOS, FileAccessUnix);

protected:
	virtual String fix_path(const String &p_path) const override { return String(); }

public:
	virtual Error open_internal(const String &p_path, int p_mode_flags) override {
		ERR_FAIL_V_MSG(ERR_UNAVAILABLE, vformat("Cannot open '%s': \"user://\" is not available on tvOS. Use OS.get_cache_dir() for files that can be created again.", p_path));
	}
};

class DirAccessUserDataTVOS : public DirAccessUnix {
	GDSOFTCLASS(DirAccessUserDataTVOS, DirAccessUnix);

public:
	virtual Error change_dir(String p_dir) override { return ERR_UNAVAILABLE; }
	virtual Error make_dir(String p_dir) override { return ERR_UNAVAILABLE; }
	virtual bool file_exists(String p_file) override { return false; }
	virtual bool dir_exists(String p_dir) override { return false; }
	virtual Error rename(String p_path, String p_new_path) override { return ERR_UNAVAILABLE; }
	virtual Error remove(String p_path) override { return ERR_UNAVAILABLE; }
};

OS_TVOS *OS_TVOS::get_singleton() {
	return (OS_TVOS *)OS_AppleEmbedded::get_singleton();
}

OS_TVOS::OS_TVOS() :
		OS_AppleEmbedded() {
	DisplayServerTVOS::register_tvos_driver();
}

OS_TVOS::~OS_TVOS() {}

void OS_TVOS::initialize_core() {
	OS_AppleEmbedded::initialize_core();

	FileAccess::make_default<FileAccessUserDataTVOS>(FileAccess::ACCESS_USERDATA);
	DirAccess::make_default<DirAccessUserDataTVOS>(DirAccess::ACCESS_USERDATA);
}

String OS_TVOS::get_name() const {
	return "tvOS";
}

String OS_TVOS::get_user_data_dir(const String &p_user_dir) const {
	return String();
}

bool OS_TVOS::is_userfs_persistent() const {
	return false;
}

#endif // TVOS_ENABLED
