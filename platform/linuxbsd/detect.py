import os
import subprocess
import sys
from typing import TYPE_CHECKING

from methods import get_compiler_version, print_error, print_info, print_warning, using_clang, using_gcc, using_zig
from platform_methods import (
    check_accesskit_version,
    detect_arch,
    detect_target_triple,
    find_sysroot,
    validate_arch,
)

if TYPE_CHECKING:
    from SCons.Script.SConscript import SConsEnvironment


def get_name():
    return "LinuxBSD"


def can_build():
    if os.name != "posix" or sys.platform == "darwin":
        return False

    if subprocess.run(["pkg-config", "--version"], capture_output=True).returncode != 0:
        print_error("pkg-config not found. Aborting.")
        return False

    return True


def get_opts():
    from SCons.Variables import BoolVariable, EnumVariable

    # Dependencies folder.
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
            deps_folder = os.path.join(caller_script_dir, "bin", "build_deps")
        except Exception:  # Give up.
            deps_folder = ""

    return [
        EnumVariable("linker", "Linker program", "default", ["default", "bfd", "gold", "lld", "mold"], ignorecase=2),
        BoolVariable("use_llvm", "Use the LLVM compiler", False),
        BoolVariable("use_static_cpp", "Link libgcc and libstdc++ statically for better portability", True),
        BoolVariable("use_coverage", "Test Godot coverage", False),
        BoolVariable("use_ubsan", "Use LLVM/GCC compiler undefined behavior sanitizer (UBSAN)", False),
        BoolVariable("use_asan", "Use LLVM/GCC compiler address sanitizer (ASAN)", False),
        BoolVariable("use_lsan", "Use LLVM/GCC compiler leak sanitizer (LSAN)", False),
        BoolVariable("use_tsan", "Use LLVM/GCC compiler thread sanitizer (TSAN)", False),
        BoolVariable("use_msan", "Use LLVM compiler memory sanitizer (MSAN)", False),
        BoolVariable("use_sowrap", "Dynamically load system libraries", True),
        BoolVariable("alsa", "Use ALSA", True),
        BoolVariable("pulseaudio", "Use PulseAudio", True),
        BoolVariable("dbus", "Use D-Bus to handle screensaver and portal desktop settings", True),
        BoolVariable("speechd", "Use Speech Dispatcher for Text-to-Speech support", True),
        BoolVariable("fontconfig", "Use fontconfig for system fonts support", True),
        BoolVariable("udev", "Use udev for gamepad connection callbacks", True),
        BoolVariable("x11", "Enable X11 display", True),
        BoolVariable("wayland", "Enable Wayland display", True),
        BoolVariable("libdecor", "Enable libdecor support", True),
        BoolVariable("touch", "Enable touch events", True),
        BoolVariable("execinfo", "Use libexecinfo on systems where glibc is not available", False),
        BoolVariable("inferred", "Infer the paths of other tools based on CC (clang/gcc or their variants)", True),
        # Screen reader support.
        (
            "accesskit_sdk_path",
            "Path to the AccessKit C SDK",
            os.path.join(deps_folder, "accesskit"),
        ),
        ("target_triple", "Triple for the compiler target"),
    ]


def get_doc_classes():
    return [
        "EditorExportPlatformLinuxBSD",
    ]


def get_doc_path():
    return "doc_classes"


def get_flags():
    return {
        "supported": ["library", "mono"],
    }


default_target_triples = {
    "arm32": "arm-linux-gnueabihf",
    "arm64": "aarch64-linux-gnu",
    "loongarch64": "loongarch64-linux-gnu",
    "ppc64": "powerpc64le-linux-gnu",
    "rv64": "riscv64-linux-gnu",
    "x86_32": "i686-linux-gnu",
    "x86_64": "x86_64-linux-gnu",
}


def find_cross_gcc(env: "SConsEnvironment"):
    def _find_versioned_cross_gcc(env):
        import glob
        import re

        pattern = re.compile(re.escape(env["target_triple"]) + r"-gcc-(\d+(?:\.\d+)*)$")
        best_path = None
        best_version = None
        for directory in env["ENV"]["PATH"].split(os.pathsep):
            if not directory:
                continue
            for candidate in glob.glob(os.path.join(directory, f"{env['target_triple']}-gcc-*")):
                match = pattern.match(os.path.basename(candidate))
                if not match:
                    continue
                if not env.WhereIs(candidate):
                    continue  # Perhaps not executable.
                version = tuple(int(part) for part in match.group(1).split("."))
                if best_version is None or version > best_version:
                    best_version = version
                    best_path = candidate
        return best_path

    gcc = env.WhereIs(f"{env['target_triple']}-gcc")
    if gcc:
        return gcc

    return _find_versioned_cross_gcc(env)


def update_compiler_paths_from_cc(env: "SConsEnvironment"):
    env["AS"] = env["CC"]
    env["S_compiler"] = env["CC"]

    if env["use_llvm"]:
        cc_name = "clang"
        cxx_name = "clang++"
        ar_name = "llvm-ar"
        ranlib_name = "llvm-ranlib"
    elif using_gcc(env):
        cc_name = "gcc"
        cxx_name = "g++"
        ar_name = "gcc-ar"
        ranlib_name = "gcc-ranlib"
    elif using_zig(env):
        zig_path = env.WhereIs(env["CC"])
        env["CXX"] = f"{zig_path} c++"
        env["AR"] = f"{zig_path} ar"
        env["RANLIB"] = f"{zig_path} ranlib"
        return
    else:
        print_error(f'Path inference for other commands from your specified CC "{env["CC"]}" is not yet supported.')
        sys.exit(255)

    prefix, sep, suffix = env["CC"].rpartition(cc_name)

    cxx = f"{prefix}{cxx_name}{suffix}"
    if not env.WhereIs(cxx):
        print_error(f'The CXX "{cxx}" inferred from CC "{env["CC"]}" is either nonexistent or unexecutable.')
        sys.exit(255)
    env["CXX"] = cxx

    ar = f"{prefix}{ar_name}{suffix}"
    if not env.WhereIs(ar):
        ar = f"{prefix}ar"
        if not env.WhereIs(ar):
            print_error(f'The AR "{ar}" inferred from CC "{env["CC"]}" is either nonexistent or unexecutable.')
            sys.exit(255)
    env["AR"] = ar

    ranlib = f"{prefix}{ranlib_name}{suffix}"
    if not env.WhereIs(ranlib):
        ranlib = f"{prefix}ranlib"
        if not env.WhereIs(ranlib):
            print_error(f'The RANLIB "{ranlib}" inferred from CC "{env["CC"]}" is either nonexistent or unexecutable.')
            sys.exit(255)
    env["RANLIB"] = ranlib


def configure(env: "SConsEnvironment"):
    # Validate arch.
    supported_arches = ["auto", "x86_32", "x86_64", "arm32", "arm64", "rv64", "ppc64", "loongarch64"]
    validate_arch(env["arch"], get_name(), supported_arches)

    ## Build type

    cc_specified = env["CC"] != "gcc"
    env["use_llvm"] = env["use_llvm"] or using_clang(env)

    # Convenience check to enforce the use_llvm overrides when CC is clang.
    if env["use_llvm"] and not using_clang(env):
        if cc_specified:
            print_warning(f'use_llvm=yes but CC="{env["CC"]}" is not a Clang compiler; overriding CC to "clang".')
        env["CC"] = "clang"

    use_gcc = using_gcc(env)
    use_zig = using_zig(env)

    # Use absolute paths to facilitate troubleshooting.
    cc_path = env.WhereIs(env["CC"])
    if not cc_path:
        print_error(f'C compiler "{env["CC"]}" not found or not executable.')
        sys.exit(255)
    env["CC"] = f"{cc_path} cc" if use_zig else cc_path

    # Detect compilation architecture and target triple.

    target_triple = ""
    target_arch = ""

    if "target_triple" in env and env["target_triple"]:
        target_triple = env["target_triple"]
        target_arch = detect_arch(target_triple.split("-", 1)[0])

    if env["arch"] != "auto":
        if not target_arch:
            # TODO: Supports various distributions/BSDs.
            target_triple = default_target_triples.get(env["arch"], "")
            if use_zig and env["arch"] == "x86_32":
                target_triple = "x86-linux-gnu"
        elif target_arch != env["arch"]:
            print_error(
                f'The specified architecture "{env["arch"]}" does not match the specified triple "{env["target_triple"]}".'
            )
            sys.exit(255)
        target_arch = env["arch"]

    # Check the architecture supported by default for the specified CC.
    tool_target_triple = detect_target_triple(env)
    tool_target_arch = detect_arch(tool_target_triple.split("-", 1)[0])

    # GCC is typically a single-target compiler, especially when specified via the `CC` variable.
    if use_gcc and cc_specified and target_arch and tool_target_arch != target_arch:
        if env["arch"] == "auto":
            error_msg = f'The specified triple "{env["target_triple"]}" does not match the triple supported by the specified C compiler "{env["CC"]}".'
        else:
            error_msg = f'The specified architecture "{env["arch"]}" does not match the architecture supported by the specified C compiler "{env["CC"]}".'
        print_error(error_msg)
        sys.exit(255)

    # Use the C compiler's default target.
    if not target_arch:
        target_arch = tool_target_arch
    if not target_triple:
        target_triple = tool_target_triple

    env["arch"] = target_arch
    env["target_triple"] = target_triple

    target_triple_lower_case = target_triple.lower()
    target_platform_is_linux = "-linux" in target_triple_lower_case
    target_platform_is_freebsd = "-freebsd" in target_triple_lower_case
    target_libc_is_glibc = "-gnu" in target_triple_lower_case

    # Cross-compilation
    host_arch = detect_arch()
    if host_arch != env["arch"]:
        fallback_to_multilib = False
        if not cc_specified and tool_target_arch != env["arch"]:
            # Cross-architecture compilation using independent toolchains.
            cross_gcc = find_cross_gcc(env)
            if not cross_gcc:
                fallback_to_multilib = {host_arch, env["arch"]} <= {"x86_64", "x86_32"}
                if fallback_to_multilib:
                    print_warning(f'No "{target_triple}" cross toolchain found in PATH. Try using multilib instead.')
                else:
                    print_error(
                        f'No "{target_triple}" cross toolchain found in PATH. Please install the corresponding gcc/g++ packages.'
                    )
                    sys.exit(255)
            elif use_gcc:
                env["CC"] = cross_gcc

            env["inferred"] = True

        if fallback_to_multilib:
            # For switching bit-widths between x86 hosts, use multilib.
            if host_arch == "x86_64":
                env.Append(CCFLAGS=["-m32"])
                env.Append(LINKFLAGS=["-m32"])
            elif host_arch == "x86_32":
                env.Append(CCFLAGS=["-m64"])
                env.Append(LINKFLAGS=["-m64"])

        # Configure the environment variables of `pkg-config` to make it work correctly when cross-compiling across architectures.

        # Attempt to locate the sysroot; even if this fails, the situation will be no worse than it was before.
        sysroot = find_sysroot(env)
        if sysroot:
            env["ENV"]["PKG_CONFIG_SYSROOT_DIR"] = sysroot

        pkgconfig_dirs = []
        if target_platform_is_linux:
            pkgconfig_dirs += [
                f"{sysroot}/usr/local/lib/{target_triple}/pkgconfig",
                f"{sysroot}/usr/local/lib/pkgconfig",
                f"{sysroot}/usr/local/share/pkgconfig",
                f"{sysroot}/usr/lib/{target_triple}/pkgconfig",
                f"{sysroot}/usr/lib/pkgconfig",
            ]

            if env["arch"].endswith("64"):
                pkgconfig_dirs.append(f"{sysroot}/usr/lib64/pkgconfig")
            else:
                pkgconfig_dirs.append(f"{sysroot}/usr/lib32/pkgconfig")

            pkgconfig_dirs.append(f"{sysroot}/usr/share/pkgconfig")
        elif target_platform_is_freebsd:
            pkgconfig_dirs += [
                f"{sysroot}/usr/local/libdata/pkgconfig",
                f"{sysroot}/usr/libdata/pkgconfig",
                f"{sysroot}/usr/local/share/pkgconfig",
            ]

        if pkgconfig_dirs:
            env["ENV"]["PKG_CONFIG_LIBDIR"] = os.pathsep.join(pkgconfig_dirs)

    if not use_gcc:
        env.Append(ASFLAGS=[f"--target={target_triple}"])
        env.Append(CCFLAGS=[f"--target={target_triple}"])
        env.Append(LINKFLAGS=[f"--target={target_triple}"])

    # CPU architecture flags.
    if env["arch"] == "rv64":
        if use_zig:
            # baseline_rv64 = +a+c+d+i+m.
            env.Append(CCFLAGS=["-mcpu=baseline_rv64+f+zicsr+zifencei"])
        else:
            # G = General-purpose extensions (+a+d+i+m+f+zicsr+zifencei),
            # C = Compression extension (very common).
            env.Append(CCFLAGS=["-march=rv64gc"])
    elif env["arch"] == "loongarch64":
        if use_zig:
            env.Append(CCFLAGS=["-mcpu=generic_la64+d"])
        else:
            env.Append(CCFLAGS=["-march=loongarch64", "-mabi=lp64d"])
            env.Append(LINKFLAGS=["-mabi=lp64d"])

    ## Compiler configuration

    if env["inferred"]:
        update_compiler_paths_from_cc(env)

    if env["use_llvm"]:
        env.extra_suffix = ".llvm" + env.extra_suffix
    elif use_zig:
        env.extra_suffix = ".zig" + env.extra_suffix

    if env["library_type"] == "executable" and env["arch"] not in ["x86_32", "arm32"]:
        # PIE has a performance cost on 32-bit, and it's a niche target. Not worth the tradeoff.
        env.Append(CCFLAGS=["-fPIE"], LINKFLAGS=["-pie"])
    env.Append(LINKFLAGS=["-Wl,-z,relro", "-Wl,-z,now"])

    if env["linker"] != "default":
        print("Using linker program: " + env["linker"])
        if env["linker"] == "mold" and using_gcc(env):  # GCC < 12.1 doesn't support -fuse-ld=mold.
            cc_version = get_compiler_version(env)
            cc_semver = (cc_version["major"], cc_version["minor"])
            if cc_semver < (12, 1):
                found_wrapper = False
                for path in ["/usr/libexec", "/usr/local/libexec", "/usr/lib", "/usr/local/lib"]:
                    if os.path.isfile(path + "/mold/ld"):
                        env.Append(LINKFLAGS=["-B" + path + "/mold"])
                        found_wrapper = True
                        break
                if not found_wrapper:
                    for path in os.environ["PATH"].split(os.pathsep):
                        if os.path.isfile(path + "/ld.mold"):
                            env.Append(LINKFLAGS=["-B" + path])
                            found_wrapper = True
                            break
                    if not found_wrapper:
                        print_error(
                            "Couldn't locate mold installation path. Make sure it's installed in /usr, /usr/local or in PATH environment variable."
                        )
                        sys.exit(255)
            else:
                env.Append(LINKFLAGS=["-fuse-ld=mold"])
        else:
            env.Append(LINKFLAGS=[f"-fuse-ld={env['linker']}"])

    if env["use_coverage"]:
        env.Append(CCFLAGS=["-ftest-coverage", "-fprofile-arcs"])
        env.Append(LINKFLAGS=["-ftest-coverage", "-fprofile-arcs"])

    if env["use_ubsan"] or env["use_asan"] or env["use_lsan"] or env["use_tsan"] or env["use_msan"]:
        env.extra_suffix += ".san"

        if not env["use_llvm"] and env["arch"] == "x86_64":
            env.Append(CCFLAGS=["-mcmodel=medium"])
            env.Append(LINKFLAGS=["-mcmodel=medium"])

        if env["use_ubsan"]:
            env.Append(CPPDEFINES=["UBSAN_ENABLED"])
            env.Append(
                CCFLAGS=[
                    "-fsanitize=undefined,shift,shift-exponent,integer-divide-by-zero,unreachable,vla-bound,null,return,signed-integer-overflow,bounds,float-divide-by-zero,float-cast-overflow,nonnull-attribute,returns-nonnull-attribute,bool,enum,vptr,pointer-overflow,builtin"
                ]
            )
            env.Append(LINKFLAGS=["-fsanitize=undefined,vptr"])
            if env["use_llvm"]:
                env.Append(
                    CCFLAGS=[
                        "-fsanitize=nullability-return,nullability-arg,function,nullability-assign,implicit-integer-sign-change"
                    ]
                )
            else:
                env.Append(CCFLAGS=["-fsanitize=bounds-strict"])

        if env["use_asan"]:
            env.Append(CPPDEFINES=["ASAN_ENABLED"])
            env.Append(CCFLAGS=["-fsanitize=address,pointer-subtract,pointer-compare"])
            env.Append(LINKFLAGS=["-fsanitize=address"])

        if env["use_lsan"]:
            env.Append(CPPDEFINES=["LSAN_ENABLED"])
            env.Append(CCFLAGS=["-fsanitize=leak"])
            env.Append(LINKFLAGS=["-fsanitize=leak"])

        if env["use_tsan"]:
            env.Append(CPPDEFINES=["TSAN_ENABLED"])
            env.Append(CCFLAGS=["-fsanitize=thread"])
            env.Append(LINKFLAGS=["-fsanitize=thread"])

        if env["use_msan"] and env["use_llvm"]:
            env.Append(CPPDEFINES=["MSAN_ENABLED"])
            env.Append(CCFLAGS=["-fsanitize=memory"])
            env.Append(CCFLAGS=["-fsanitize-memory-track-origins"])
            env.Append(CCFLAGS=["-fsanitize-recover=memory"])
            env.Append(LINKFLAGS=["-fsanitize=memory"])

    elif use_zig:
        env.Append(CCFLAGS="-fno-sanitize=undefined")

    env.Append(CCFLAGS=["-ffp-contract=off"])

    if env["debug_symbols"]:
        env.Append(LINKFLAGS=["-Wl,--build-id"])

    if env["library_type"] == "shared_library":
        env.Append(CCFLAGS=["-fPIC"])

    # LTO

    lto_auto_thin = env["use_llvm"] or use_zig
    if env["lto"] == "auto":  # Enable LTO for production.
        env["lto"] = "thin" if lto_auto_thin else "full"

    if env["lto"] != "none":
        if env["lto"] == "thin":
            if not lto_auto_thin:
                print_error("ThinLTO is only compatible with LLVM or Zig, use `use_llvm=yes` or `lto=full`.")
                sys.exit(255)
            env.Append(CCFLAGS=["-flto=thin"])
            env.Append(LINKFLAGS=["-flto=thin"])
        elif not env["use_llvm"] and env.GetOption("num_jobs") > 1:
            env.Append(CCFLAGS=["-flto"])
            env.Append(LINKFLAGS=["-flto=" + str(env.GetOption("num_jobs"))])
        else:
            env.Append(CCFLAGS=["-flto"])
            env.Append(LINKFLAGS=["-flto"])

    env.Append(CCFLAGS=["-pipe"])

    ## Dependencies

    if env["use_sowrap"]:
        env.Append(CPPDEFINES=["SOWRAP_ENABLED"])

    if env["wayland"]:
        if not env.WhereIs("wayland-scanner"):
            print_warning("wayland-scanner not found. Disabling Wayland support.")
            env["wayland"] = False

    if env["touch"]:
        env.Append(CPPDEFINES=["TOUCH_ENABLED"])

    # FIXME: Check for existence of the libs before parsing their flags with pkg-config

    if not env["builtin_freetype"]:
        env.ParseConfig("pkg-config freetype2 --cflags --libs")

    if not env["builtin_graphite"]:
        env.ParseConfig("pkg-config graphite2 --cflags --libs")

    if not env["builtin_icu4c"]:
        env.ParseConfig("pkg-config icu-i18n icu-uc --cflags --libs")

    if not env["builtin_harfbuzz"]:
        env.ParseConfig("pkg-config harfbuzz harfbuzz-icu harfbuzz-raster harfbuzz-vector --cflags --libs")

    if not env["builtin_icu4c"] or not env["builtin_harfbuzz"]:
        print_warning(
            "System-provided icu4c or harfbuzz cause known issues for GDExtension (see GH-91401 and GH-100301)."
        )

    if not env["builtin_libpng"]:
        env.ParseConfig("pkg-config libpng16 --cflags --libs")

    if not env["builtin_enet"]:
        env.ParseConfig("pkg-config libenet --cflags --libs")
        print_warning(
            "System-provided ENet has its functionality limited to IPv4 only and no DTLS support, unless patched for Godot."
        )

    if not env["builtin_zstd"]:
        env.ParseConfig("pkg-config libzstd --cflags --libs")

    if env["brotli"] and not env["builtin_brotli"]:
        env.ParseConfig("pkg-config libbrotlicommon libbrotlidec --cflags --libs")

    # Sound and video libraries
    # Keep the order as it triggers chained dependencies (ogg needed by others, etc.)

    if not env["builtin_libtheora"]:
        env["builtin_libogg"] = False  # Needed to link against system libtheora
        env["builtin_libvorbis"] = False  # Needed to link against system libtheora
        if env.editor_build:
            env.ParseConfig("pkg-config theora theoradec theoraenc --cflags --libs")
        else:
            env.ParseConfig("pkg-config theora theoradec --cflags --libs")
    else:
        if env["arch"] in ["x86_64", "x86_32"]:
            env["x86_libtheora_opt_gcc"] = True

    if not env["builtin_libvorbis"]:
        env["builtin_libogg"] = False  # Needed to link against system libvorbis
        if env.editor_build:
            env.ParseConfig("pkg-config vorbis vorbisfile vorbisenc --cflags --libs")
        else:
            env.ParseConfig("pkg-config vorbis vorbisfile --cflags --libs")

    if not env["builtin_libogg"]:
        env.ParseConfig("pkg-config ogg --cflags --libs")

    if not env["builtin_libwebp"]:
        env.ParseConfig("pkg-config libwebp --cflags --libs")

    if not env["builtin_libjpeg_turbo"]:
        env.ParseConfig("pkg-config libturbojpeg --cflags --libs")

    if not env["builtin_mbedtls"]:
        env.ParseConfig("pkg-config mbedtls mbedcrypto mbedx509 --cflags --libs")

    if not env["builtin_wslay"]:
        env.ParseConfig("pkg-config libwslay --cflags --libs")

    if not env["builtin_miniupnpc"]:
        env.ParseConfig("pkg-config miniupnpc --cflags --libs")

    # On Linux wchar_t should be 32-bits
    # 16-bit library shouldn't be required due to compiler optimizations
    if not env["builtin_pcre2"]:
        env.ParseConfig("pkg-config libpcre2-32 --cflags --libs")

    if not env["builtin_recastnavigation"]:
        env.ParseConfig("pkg-config recastnavigation --cflags --libs")

    if not env["builtin_embree"] and env["arch"] in ["x86_64", "arm64"]:
        # No pkgconfig file so far, hardcode expected lib name.
        env.Append(LIBS=["embree4"])

    if not env["builtin_openxr"]:
        env.ParseConfig("pkg-config openxr --cflags --libs")

    if env["fontconfig"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "fontconfig"], capture_output=True).returncode == 0:
                env.ParseConfig("pkg-config fontconfig --cflags --libs")
                env.Append(CPPDEFINES=["FONTCONFIG_ENABLED"])
            else:
                print_warning("fontconfig development libraries not found. Disabling the system fonts support.")
                env["fontconfig"] = False
        else:
            env.Append(CPPDEFINES=["FONTCONFIG_ENABLED"])

    if env["alsa"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "alsa"], capture_output=True).returncode == 0:
                env.ParseConfig("pkg-config alsa --cflags --libs")
                env.Append(CPPDEFINES=["ALSA_ENABLED", "ALSAMIDI_ENABLED"])
            else:
                print_warning("ALSA development libraries not found. Disabling the ALSA audio driver.")
                env["alsa"] = False
        else:
            env.Append(CPPDEFINES=["ALSA_ENABLED", "ALSAMIDI_ENABLED"])

    if env["pulseaudio"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "libpulse"], capture_output=True).returncode == 0:
                env.ParseConfig("pkg-config libpulse --cflags --libs")
                env.Append(CPPDEFINES=["PULSEAUDIO_ENABLED"])
            else:
                print_warning("PulseAudio development libraries not found. Disabling the PulseAudio audio driver.")
                env["pulseaudio"] = False
        else:
            env.Append(CPPDEFINES=["PULSEAUDIO_ENABLED", "_REENTRANT"])

    if env["dbus"] and env["threads"]:  # D-Bus functionality expects threads.
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "dbus-1"], capture_output=True).returncode == 0:
                env.ParseConfig("pkg-config dbus-1 --cflags --libs")
                env.Append(CPPDEFINES=["DBUS_ENABLED"])
            else:
                print_warning("D-Bus development libraries not found. Disabling screensaver prevention.")
                env["dbus"] = False
        else:
            env.Append(CPPDEFINES=["DBUS_ENABLED"])

    if env["speechd"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "speech-dispatcher"], capture_output=True).returncode == 0:
                env.ParseConfig("pkg-config speech-dispatcher --cflags --libs")
                env.Append(CPPDEFINES=["SPEECHD_ENABLED"])
            else:
                print_warning("speech-dispatcher development libraries not found. Disabling text to speech support.")
                env["speechd"] = False
        else:
            env.Append(CPPDEFINES=["SPEECHD_ENABLED"])

    if not env["use_sowrap"]:
        if subprocess.run(["pkg-config", "--exists", "xkbcommon"], capture_output=True).returncode == 0:
            env.ParseConfig("pkg-config xkbcommon --cflags --libs")
            env.Append(CPPDEFINES=["XKB_ENABLED"])
        else:
            if env["wayland"]:
                print_error("libxkbcommon development libraries required by Wayland not found. Aborting.")
                sys.exit(255)
            else:
                print_warning(
                    "libxkbcommon development libraries not found. Disabling dead key composition and key label support."
                )
    else:
        env.Append(CPPDEFINES=["XKB_ENABLED"])

    if target_platform_is_linux:
        if env["udev"]:
            if not env["use_sowrap"]:
                if subprocess.run(["pkg-config", "--exists", "libudev"], capture_output=True).returncode == 0:
                    env.ParseConfig("pkg-config libudev --cflags --libs")
                    env.Append(CPPDEFINES=["UDEV_ENABLED"])
                else:
                    print_warning("libudev development libraries not found. Disabling controller hotplugging support.")
                    env["udev"] = False
            else:
                env.Append(CPPDEFINES=["UDEV_ENABLED"])
    else:
        env["udev"] = False  # Linux specific

    if env["sdl"]:
        if env["builtin_sdl"]:
            env.Append(CPPDEFINES=["SDL_ENABLED"])
        elif subprocess.run(["pkg-config", "--exists", "sdl3"], capture_output=True).returncode == 0:
            env.ParseConfig("pkg-config sdl3 --cflags --libs")
            env.Append(CPPDEFINES=["SDL_ENABLED"])
        else:
            print_warning(
                "SDL3 development libraries not found, and `builtin_sdl` was explicitly disabled. Disabling SDL input driver support."
            )
            env["sdl"] = False

    # Linkflags below this line should typically stay the last ones
    if not env["builtin_zlib"]:
        env.ParseConfig("pkg-config zlib --cflags --libs")

    env.Prepend(CPPPATH=["#platform/linuxbsd"])
    if env["use_sowrap"]:
        env.Prepend(CPPPATH=["#thirdparty/linuxbsd_headers"])

    env.Append(
        CPPDEFINES=[
            "LINUXBSD_ENABLED",
            "UNIX_ENABLED",
            ("_FILE_OFFSET_BITS", 64),
        ]
    )

    if env["x11"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "x11"], capture_output=True).returncode != 0:
                print_error("X11 libraries not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config x11 --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xcursor"], capture_output=True).returncode != 0:
                print_error("Xcursor library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xcursor --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xinerama"], capture_output=True).returncode != 0:
                print_error("Xinerama library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xinerama --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xext"], capture_output=True).returncode != 0:
                print_error("Xext library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xext --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xrandr"], capture_output=True).returncode != 0:
                print_error("XrandR library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xrandr --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xrender"], capture_output=True).returncode != 0:
                print_error("XRender library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xrender --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "xi"], capture_output=True).returncode != 0:
                print_error("Xi library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config xi --cflags --libs")
        env.Append(CPPDEFINES=["X11_ENABLED"])

    if env["wayland"]:
        if not env["use_sowrap"]:
            if subprocess.run(["pkg-config", "--exists", "libdecor-0"], capture_output=True).returncode != 0:
                print_warning("libdecor development libraries not found. Disabling client-side decorations.")
                env["libdecor"] = False
            else:
                env.ParseConfig("pkg-config libdecor-0 --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "wayland-client"], capture_output=True).returncode != 0:
                print_error("Wayland client library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config wayland-client --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "wayland-cursor"], capture_output=True).returncode != 0:
                print_error("Wayland cursor library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config wayland-cursor --cflags --libs")
            if subprocess.run(["pkg-config", "--exists", "wayland-egl"], capture_output=True).returncode != 0:
                print_error("Wayland EGL library not found. Aborting.")
                sys.exit(255)
            env.ParseConfig("pkg-config wayland-egl --cflags --libs")
        else:
            env.Prepend(CPPPATH=["#thirdparty/linuxbsd_headers/wayland/"])
            if env["libdecor"]:
                env.Prepend(CPPPATH=["#thirdparty/linuxbsd_headers/libdecor-0/"])

        if env["libdecor"]:
            env.Append(CPPDEFINES=["LIBDECOR_ENABLED"])

        env.Append(CPPDEFINES=["WAYLAND_ENABLED"])
        if target_libc_is_glibc:
            env.Append(LIBS=["rt"])  # Needed by glibc, used by _allocate_shm_file

    if env["accesskit"]:
        if os.path.exists(env["accesskit_sdk_path"]):
            if check_accesskit_version(env["accesskit_sdk_path"]):
                accesskit_lib_path = None
                arch_aliases = {
                    "arm32": "arm32",
                    "arm64": "arm64",
                    "rv64": "riscv64gc",
                    "x86_32": "x86",
                    "x86_64": "x86_64",
                }
                arch_alias = arch_aliases.get(env["arch"], "")
                if arch_alias:
                    accesskit_lib_path = f"{env['accesskit_sdk_path']}/lib/linux/{arch_alias}/static/"

                if accesskit_lib_path and os.path.exists(accesskit_lib_path):
                    env.Prepend(CPPPATH=[env["accesskit_sdk_path"] + "/include"])
                    env.Append(LIBPATH=[accesskit_lib_path])
                    env.Append(LIBS=["accesskit"])
                    env.Append(CPPDEFINES=["ACCESSKIT_ENABLED"])
                else:
                    print_warning(
                        f'The installed accesskit sdk at "{env["accesskit_sdk_path"]}" does not include support for "{env["arch"]}", the compilation option `accesskit` will be automatically disabled.'
                    )
                    env["accesskit"] = False
            else:
                env["accesskit"] = False
        else:
            print_warning(
                "The screen reader support driver requires dependencies to be installed.\n"
                f"You can install them by running `python {os.path.join('misc', 'scripts', 'install_accesskit.py')}`.\n"
                "See the documentation for more information:\n"
                "\thttps://docs.godotengine.org/en/latest/engine_details/development/compiling/compiling_for_linuxbsd.html#compiling-with-accesskit-support\n"
                "Alternatively, disable this driver by compiling with `accesskit=no` explicitly."
            )
            env["accesskit"] = False

    if env["vulkan"]:
        env.Append(CPPDEFINES=["VULKAN_ENABLED"])
        if not env["use_volk"]:
            env.ParseConfig("pkg-config vulkan --cflags --libs")
        if not env["builtin_glslang"]:
            # No pkgconfig file so far, hardcode expected lib name.
            env.Append(LIBS=["glslang", "SPIRV", "glslang-default-resource-limits"])

    if env["opengl3"]:
        env.Append(CPPDEFINES=["GLES3_ENABLED"])

    env.Append(LIBS=["pthread"])

    if target_platform_is_linux:
        env.Append(LIBS=["dl"])

    if target_libc_is_glibc:
        env.Append(CPPDEFINES=["CRASH_HANDLER_ENABLED"])
    elif env["execinfo"]:
        env.Append(LIBS=["execinfo"])
        env.Append(CPPDEFINES=["CRASH_HANDLER_ENABLED"])
    else:
        # The default crash handler depends on glibc, so if the host uses
        # a different libc (BSD libc, musl), libexecinfo is required.
        print_info("Using `execinfo=no` disables the crash handler on platforms where glibc is missing.")

    if target_platform_is_freebsd:
        env.Append(LINKFLAGS=["-lkvm"])

    # Link those statically for portability
    if env["use_static_cpp"]:
        env.Append(LINKFLAGS=["-static-libgcc", "-static-libstdc++"])
        if env["use_llvm"] and not target_platform_is_freebsd:
            env["LINKCOM"] = env["LINKCOM"] + " -l:libatomic.a"
    else:
        if env["use_llvm"] and not target_platform_is_freebsd:
            env.Append(LIBS=["atomic"])
