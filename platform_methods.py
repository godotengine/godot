import os
import platform
import shutil
import subprocess
import sys

import methods

# NOTE: The multiprocessing module is not compatible with SCons due to conflict on cPickle


compatibility_platform_aliases = {
    "osx": "macos",
    "iphone": "ios",
    "x11": "linuxbsd",
    "javascript": "web",
}

# CPU architecture options.
architectures = ["x86_32", "x86_64", "arm32", "arm64", "rv64", "ppc64", "wasm32", "loongarch64"]
architecture_aliases = {
    "x86": "x86_32",
    "x64": "x86_64",
    "amd64": "x86_64",
    "arm": "arm32",
    "armv7": "arm32",
    "armv8": "arm64",
    "arm64v8": "arm64",
    "aarch64": "arm64",
    "rv": "rv64",
    "riscv": "rv64",
    "riscv64": "rv64",
    "powerpc64": "ppc64",
    "powerpc64le": "ppc64",
    "ppc64le": "ppc64",
    "loong64": "loongarch64",
}


def detect_arch(arch=""):
    if not arch:
        arch = platform.machine()
    arch = arch.lower()
    if arch in architectures:
        return arch
    elif arch in architecture_aliases.keys():
        return architecture_aliases[arch]
    elif "86" in arch:
        # Catches x86, i386, i486, i586, i686, etc.
        return "x86_32"
    else:
        methods.print_warning(f'Unsupported CPU architecture: "{arch}". Falling back to x86_64.')
        return "x86_64"


def detect_target_triple(env):
    import shlex

    try:
        cc = shlex.split(env.subst(env["CC"]), posix=False)
        return subprocess.check_output(cc + ["-dumpmachine"], shell=(os.name == "nt"), encoding="utf-8").strip()
    except (subprocess.CalledProcessError, OSError):
        methods.print_warning("Couldn't parse CC environment variable to infer compiler target triple.")
        return ""


def find_sysroot(env):
    import shlex

    # The user has specified a sysroot.
    if "ccflags" in env and env["ccflags"] and "--sysroot" in env["ccflags"]:
        try:
            tokens = shlex.split(env["ccflags"])
        except ValueError:
            tokens = env["ccflags"].split()

        for i, tok in enumerate(tokens):
            if tok.startswith("--sysroot="):
                return tok.split("=", 1)[1]
            elif tok == "--sysroot" and i + 1 < len(tokens):
                return tokens[i + 1]

    # Infer the sysroot from the CC.
    if "gcc" in os.path.basename(env["CC"]):
        try:
            cc = shlex.split(env.subst(env["CC"]), posix=False)
            return subprocess.check_output(cc + ["-print-sysroot"], shell=(os.name == "nt"), encoding="utf-8").strip()
        except (subprocess.CalledProcessError, OSError):
            methods.print_warning("Couldn't parse CC environment variable to infer the sysroot, fallback to '/'.")
            return ""
    elif env["use_llvm"]:
        try:
            # Clang does not have an option to output the current sysroot. We first look for the corresponding
            # GNU toolchain and then obtain the sysroot through it.
            cc = shlex.split(env.subst(env["CC"]), posix=False)
            # When installing only a specific version of a specified triple without installing its metapackage,
            # searching for `gcc` may fail, so instead search for `ld.bfd`.
            ld = subprocess.check_output(
                cc + [f"--target={env['target_triple']}", "-print-prog-name=ld.bfd"],
                shell=(os.name == "nt"),
                encoding="utf-8",
            ).strip()
            return subprocess.check_output([ld, "-print-sysroot"], shell=(os.name == "nt"), encoding="utf-8").strip()
        except (subprocess.CalledProcessError, OSError):
            methods.print_warning("Couldn't parse CC environment variable to infer the sysroot, fallback to '/'.")
            return ""

    return ""


def validate_arch(arch, platform_name, supported_arches):
    if arch not in supported_arches:
        methods.print_error(
            f'Unsupported CPU architecture "{arch}" for {platform_name}. Supported architectures are: {", ".join(supported_arches)}.'
        )
        sys.exit(255)


def get_build_version(short):
    import version

    name = "custom_build"
    if os.getenv("BUILD_NAME") is not None:
        name = os.getenv("BUILD_NAME")
    v = f"{version.major}.{version.minor}"
    if version.patch > 0:
        v += f".{version.patch}"
    status = version.status
    if not short:
        if os.getenv("GODOT_VERSION_STATUS") is not None:
            status = str(os.getenv("GODOT_VERSION_STATUS"))
        v += f".{status}.{name}"
    return v


def lipo(prefix, suffix):
    from pathlib import Path

    target_bin = ""
    lipo_command = ["lipo", "-create"]
    arch_found = 0

    for arch in architectures:
        bin_name = prefix + "." + arch + suffix
        if Path(bin_name).is_file():
            target_bin = bin_name
            lipo_command += [bin_name]
            arch_found += 1

    if arch_found > 1:
        target_bin = prefix + ".fat" + suffix
        lipo_command += ["-output", target_bin]
        subprocess.run(lipo_command)

    return target_bin


def check_accesskit_version(path, req_ver="0.23.1"):
    def int_or_zero(i):
        try:
            return int(i)
        except (TypeError, ValueError):
            return 0

    def ver_parse(a):
        return [int_or_zero(i) for i in a.split(".")]

    def file_hash(fname):
        import hashlib

        sha1 = hashlib.sha1()
        with open(fname, "rb") as f:
            while True:
                data = f.read(4096)
                if not data:
                    break
                sha1.update(data)
        return sha1.hexdigest()

    deps_folder = os.getenv("LOCALAPPDATA")
    if deps_folder:
        deps_folder = os.path.join(deps_folder, "Godot", "build_deps")
    else:
        # Cross-compiling, the deps install script puts things in `bin`.
        # Getting an absolute path to it is a bit hacky in Python.
        try:
            import inspect

            caller_frame = inspect.stack()[1]
            caller_script_dir = os.path.dirname(os.path.abspath(caller_frame[1]))
            deps_folder = os.path.abspath(os.path.join(caller_script_dir, "..", "..", "bin", "build_deps"))
        except Exception:  # Give up.
            deps_folder = ""

    if os.path.abspath(path) == os.path.join(deps_folder, "accesskit"):  # Check auto-downloaded dependency only.
        verfile = os.path.join(path, "version")
        if os.path.exists(verfile):
            with open(verfile) as f:
                dep_version = f.read()
        else:
            # Compatibility, use known hashes to detect version.
            hash = file_hash(os.path.join(path, "include", "accesskit.h"))
            if hash == "300e20f908da029fc1e3ffa37bc0d2e06adc4334":
                dep_version = "0.23.1"
            elif hash == "02f692f8282c37156092913a3da136825c14d029":
                dep_version = "0.22.3"
            else:
                dep_version = "0.21.3"

        if ver_parse(dep_version) != ver_parse(req_ver):
            methods.print_warning(
                f"Incompatible AccessKit version detected. Version required {req_ver}, version found {dep_version}.\n"
                f"You can install required version by running `python3 {os.path.join('misc', 'scripts', 'install_accesskit.py')}`.\n"
                "See the documentation for more information:\n\t"
                "https://docs.godotengine.org/en/latest/engine_details/development/compiling/compiling_for_macos.html#compiling-with-accesskit-support"
                "\nAlternatively, disable this driver by compiling with `accesskit=no` explicitly."
            )
            return False

    return True


def get_mvk_sdk_path(osname):
    def int_or_zero(i):
        try:
            return int(i)
        except (TypeError, ValueError):
            return 0

    def ver_parse(a):
        return [int_or_zero(i) for i in a.split(".")]

    dirname = os.path.expanduser("~/VulkanSDK")
    if not os.path.exists(dirname):
        return ""

    ver_min = ver_parse("1.3.231.0")
    ver_num = ver_parse("0.0.0.0")
    files = os.listdir(dirname)
    lib_name_out = dirname
    for file in files:
        if os.path.isdir(os.path.join(dirname, file)):
            ver_comp = ver_parse(file)
            if ver_comp > ver_num and ver_comp >= ver_min:
                # Try new SDK location.
                lib_name = os.path.join(os.path.join(dirname, file), "macOS/lib/MoltenVK.xcframework/" + osname + "/")
                if os.path.isfile(os.path.join(lib_name, "libMoltenVK.a")):
                    ver_num = ver_comp
                    lib_name_out = os.path.join(os.path.join(dirname, file), "macOS/lib/MoltenVK.xcframework")
                else:
                    # Try old SDK location.
                    lib_name = os.path.join(
                        os.path.join(dirname, file), "MoltenVK/MoltenVK.xcframework/" + osname + "/"
                    )
                    if os.path.isfile(os.path.join(lib_name, "libMoltenVK.a")):
                        ver_num = ver_comp
                        lib_name_out = os.path.join(os.path.join(dirname, file), "MoltenVK/MoltenVK.xcframework")

    return lib_name_out


def detect_mvk(env, osname):
    mvk_list = [
        get_mvk_sdk_path(osname),
        "/opt/homebrew/Frameworks/MoltenVK.xcframework",
        "/usr/local/homebrew/Frameworks/MoltenVK.xcframework",
        "/opt/local/Frameworks/MoltenVK.xcframework",
    ]
    if env["vulkan_sdk_path"] != "":
        mvk_list.insert(0, os.path.expanduser(env["vulkan_sdk_path"]))
        mvk_list.insert(
            0,
            os.path.join(os.path.expanduser(env["vulkan_sdk_path"]), "macOS/lib/MoltenVK.xcframework"),
        )
        mvk_list.insert(
            0,
            os.path.join(os.path.expanduser(env["vulkan_sdk_path"]), "MoltenVK/MoltenVK.xcframework"),
        )

    for mvk_path in mvk_list:
        if mvk_path and os.path.isfile(os.path.join(mvk_path, f"{osname}/libMoltenVK.a")):
            print(f"MoltenVK found at: {mvk_path}")
            return mvk_path

    return ""


def combine_libs_apple_embedded(target, source, env):
    lib_path = target[0].srcnode().abspath
    if "osxcross" in env:
        libtool = "$APPLE_TOOLCHAIN_PATH/usr/bin/${apple_target_triple}libtool"
    else:
        libtool = "$APPLE_TOOLCHAIN_PATH/usr/bin/libtool"
    env.Execute(
        libtool + ' -static -o "' + lib_path + '" ' + " ".join([('"' + lib.srcnode().abspath + '"') for lib in source])
    )


def lipo_and_copy_apple_embedded(
    platform, framework_dir, framework_dir_sim, rel_prefix, dbg_prefix, module_prefix, app_dir, env
):
    bin_dir = env.Dir("#bin").abspath

    # Lipo template libraries.
    #
    # env.extra_suffix contains ".simulator" when building for simulator,
    # but it's undesired when calling lipo()
    extra_suffix = env.extra_suffix.replace(".simulator", "")
    rel_target_bin = lipo(bin_dir + "/libgodot" + module_prefix + "." + rel_prefix, extra_suffix + ".a")
    dbg_target_bin = lipo(bin_dir + "/libgodot" + module_prefix + "." + dbg_prefix, extra_suffix + ".a")
    rel_target_bin_sim = lipo(
        bin_dir + "/libgodot" + module_prefix + "." + rel_prefix, ".simulator" + extra_suffix + ".a"
    )
    dbg_target_bin_sim = lipo(
        bin_dir + "/libgodot" + module_prefix + "." + dbg_prefix, ".simulator" + extra_suffix + ".a"
    )
    # Assemble Xcode project bundle.
    if rel_target_bin != "":
        print(f' Copying "{platform}" release framework')
        shutil.copy(
            rel_target_bin,
            app_dir
            + "/libgodot"
            + module_prefix
            + "."
            + platform
            + ".release.xcframework/"
            + framework_dir
            + "/libgodot"
            + module_prefix
            + ".a",
        )
    if dbg_target_bin != "":
        print(f' Copying "{platform}" debug framework')
        shutil.copy(
            dbg_target_bin,
            app_dir
            + "/libgodot"
            + module_prefix
            + "."
            + platform
            + ".debug.xcframework/"
            + framework_dir
            + "/libgodot"
            + module_prefix
            + ".a",
        )
    if rel_target_bin_sim != "":
        print(f' Copying "{platform}" (simulator) release framework')
        shutil.copy(
            rel_target_bin_sim,
            app_dir
            + "/libgodot"
            + module_prefix
            + "."
            + platform
            + ".release.xcframework/"
            + framework_dir_sim
            + "/libgodot"
            + module_prefix
            + ".a",
        )
    if dbg_target_bin_sim != "":
        print(f' Copying "{platform}" (simulator) debug framework')
        shutil.copy(
            dbg_target_bin_sim,
            app_dir
            + "/libgodot"
            + module_prefix
            + "."
            + platform
            + ".debug.xcframework/"
            + framework_dir_sim
            + "/libgodot"
            + module_prefix
            + ".a",
        )


def generate_bundle_apple_embedded(platform, framework_dir, framework_dir_sim, use_mkv, target, source, env):
    # Template bundle.
    extra_suffix = env.extra_suffix.replace(".simulator", "")
    app_prefix = "godot." + platform
    rel_prefix = platform + "." + "template_release"
    dbg_prefix = platform + "." + "template_debug"
    if env.dev_build:
        app_prefix += ".dev"
        rel_prefix += ".dev"
        dbg_prefix += ".dev"
    if env["precision"] == "double":
        app_prefix += ".double"
        rel_prefix += ".double"
        dbg_prefix += ".double"

    app_dir = env.Dir("#bin/" + platform + "_xcode").abspath
    templ = env.Dir("#misc/dist/apple_embedded_xcode").abspath
    if os.path.exists(app_dir):
        shutil.rmtree(app_dir)
    shutil.copytree(templ, app_dir)

    lipo_and_copy_apple_embedded(platform, framework_dir, framework_dir_sim, rel_prefix, dbg_prefix, "", app_dir, env)
    if "MODULES_EXTERNAL" in env:
        for mod in env["MODULES_EXTERNAL"]:
            lipo_and_copy_apple_embedded(
                platform, framework_dir, framework_dir_sim, rel_prefix, dbg_prefix, mod, app_dir, env
            )

    # Remove other platform xcframeworks
    for entry in os.listdir(app_dir):
        if (entry.startswith("libgodot.") or entry.startswith("libgodot_")) and entry.endswith(".xcframework"):
            parts = entry.split(".")
            if len(parts) >= 3 and parts[1] != platform:
                full_path = os.path.join(app_dir, entry)
                shutil.rmtree(full_path)

    if use_mkv:
        mvk_path = detect_mvk(env, "ios-arm64")
        if mvk_path != "":
            shutil.copytree(mvk_path + "/ios-arm64", app_dir + "/MoltenVK.xcframework/ios-arm64")
            shutil.copytree(
                mvk_path + "/ios-arm64_x86_64-simulator", app_dir + "/MoltenVK.xcframework/ios-arm64_x86_64-simulator"
            )
            shutil.copy(mvk_path + "/Info.plist", app_dir + "/MoltenVK.xcframework/Info.plist")

    if env["accesskit"]:
        ak_sdk_path = env.get("accesskit_sdk_path")
        if ak_sdk_path:
            ak_xcf = os.path.join(ak_sdk_path, "lib", "ios", "AccessKit.xcframework")
            if os.path.isdir(ak_xcf):
                shutil.copytree(ak_xcf, app_dir + "/AccessKit.xcframework")

    # ZIP Xcode project bundle.
    zip_dir = env.Dir("#bin/" + (app_prefix + extra_suffix).replace(".", "_")).abspath
    shutil.make_archive(zip_dir, "zip", root_dir=app_dir)
    shutil.rmtree(app_dir)


def setup_swift_builder(
    env,
    apple_platform,
    sdk_path,
    current_path,
    bridging_header_filename,
    all_swift_files,
):
    # Compile Swift sources and emit a Swift->ObjC interop header.

    from SCons.Script import Action, Builder

    if apple_platform == "macos":
        target_suffix = "macosx10.9"

    elif apple_platform == "ios":
        target_suffix = "ios15.0"  # iOS 15.0 needed for SwiftUI lifecycle

    elif apple_platform == "iossimulator":
        target_suffix = "ios15.0-simulator"  # iOS 15.0 needed for SwiftUI lifecycle

    elif apple_platform == "visionos":
        target_suffix = "xros26.0"

    elif apple_platform == "visionossimulator":
        target_suffix = "xros26.0-simulator"

    else:
        raise Exception("Invalid platform argument passed to detect_darwin_sdk_path")

    swiftc_target = env["arch"] + "-apple-" + target_suffix

    if "SWIFT_COMPILER" in env and env["SWIFT_COMPILER"] != "":
        swiftc_path = env["SWIFT_COMPILER"]
    elif "osxcross" not in env:
        swiftc_path = "$APPLE_TOOLCHAIN_PATH/usr/bin/swiftc"
    else:
        swiftc_path = None

    if swiftc_path is None:
        raise Exception("Swift compiler path is not set. Please set SWIFT_COMPILER.")

    bridging_header_path = current_path + "/" + bridging_header_filename
    swift_module_name = "godot_swift_module"
    # Standard `<module>-Swift.h` name plus `.gen.h` so it's covered by `*.gen.*` in `.gitignore`.
    swift_objc_header_path = current_path + "/" + swift_module_name + "-Swift.gen.h"
    env["SWIFTC"] = swiftc_path  # Swift compiler
    # Flags for the whole-module Swift compile.
    common_swift_flags = [
        "-warnings-as-errors",
        "-cxx-interoperability-mode=default",
        "-emit-object",
        "-emit-objc-header-path",
        swift_objc_header_path,
        "-target",
        swiftc_target,
        "-sdk",
        sdk_path,
        "-import-objc-header",
        bridging_header_path,
        "-swift-version",
        "6",
        "-parse-as-library",
        "-module-name",
        swift_module_name,
        "-I./",  # Pass the current directory as the header root so bridging headers can include files from any point of the hierarchy
    ]
    # All sources are compiled together into a single object, which requires whole-module mode.
    # Whole-module mode is also required for `-emit-objc-header-path`; per-file mode drops it.
    env["SWIFTCFLAGS"] = ["-wmo"] + common_swift_flags

    if "osxcross" in env:
        env.Append(
            SWIFTCFLAGS=[
                "-resource-dir",
                "/root/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift",
                "-Xfrontend",
                "-enable-cross-import-overlays",
            ]
        )

    if env["debug_symbols"]:
        env.Append(SWIFTCFLAGS=["-g"])

    if env["optimize"] in ["speed", "speed_trace"]:
        env.Append(SWIFTCFLAGS=["-O"])

    elif env["optimize"] == "size":
        env.Append(SWIFTCFLAGS=["-Osize"])

    elif env["optimize"] in ["debug", "none"]:
        env.Append(SWIFTCFLAGS=["-Onone"])

    def generate_swift_action(source, target, env, for_signature):
        swift_files_string = '"' + '" "'.join([file.abspath for file in source]) + '"'
        compile_command = "$SWIFTC " + swift_files_string + " -o $TARGET $SWIFTCFLAGS"

        swift_comdstr = env.get("SWIFTCOMSTR")
        if swift_comdstr is not None:
            swift_action = Action(compile_command, cmdstr=swift_comdstr)
        else:
            swift_action = Action(compile_command)

        return swift_action

    def swift_emitter(target, source, env):
        # Redirect the object, but keep the interop header next to the Swift sources so
        # ObjC++ in the same directory resolves it with a quoted `#import`.
        target, source = methods.redirect_emitter(target, source, env)
        return target + [env.File(swift_objc_header_path)], source

    # Define Builder that compiles all Swift sources into a single object file plus the
    # `@objc` interop header.
    swift_builder = Builder(
        generator=generate_swift_action, suffix=env["OBJSUFFIX"], src_suffix=".swift", emitter=swift_emitter
    )

    env.Append(BUILDERS={"SwiftModule": swift_builder})

    swift_sources = [env.File(current_path + "/" + file) for file in all_swift_files]
    swift_module, swift_objc_header = env.SwiftModule(current_path + "/" + swift_module_name, swift_sources)
    # Lets ObjC++ sources that `#import` the interop header order against its generation.
    env["SWIFT_OBJC_HEADER_TARGET"] = swift_objc_header

    return [swift_module]
