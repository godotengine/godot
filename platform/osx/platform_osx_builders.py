"""Functions used to generate source files during build time

All such functions are invoked in a subprocess on Windows to prevent build flakiness.

"""
import os
from platform_methods import subprocess_main


def make_debug_osx(target, source, env):
    if (env["macports_clang"] != 'no'):
        mpprefix = os.environ.get("MACPORTS_PREFIX", "/opt/local")
        mpclangver = env["macports_clang"]
        os.system(mpprefix + '/libexec/llvm-' + mpclangver + '/bin/llvm-dsymutil {0} -o {0}.dSYM'.format(target[0]))
    else:
        os.system('dsymutil {0} -o {0}.dSYM'.format(target[0]))
    os.system('strip -u -r {0}'.format(target[0]))


def fix_swift_overlay_install_names(target, source, env):
    # Newer Apple SDKs merged some Swift overlays into their frameworks (e.g. CoreMedia in the macOS 27 SDK).
    # For deployment targets older than macOS 10.14.4, their TBD files then make the linker record the whole
    # framework as `@rpath/libswift<Name>.dylib`, which can't be loaded since Godot binaries have no rpath.
    # Godot contains no Swift code, so point such load commands back to the framework itself.
    import subprocess

    linked_frameworks = []
    linkflags = env["LINKFLAGS"]
    for i in range(len(linkflags) - 1):
        if str(linkflags[i]) == "-framework":
            linked_frameworks.append(str(linkflags[i + 1]))

    output = subprocess.check_output([env["OTOOL"], "-L", target[0]]).decode("utf-8")
    args = []
    for line in output.splitlines()[1:]:
        dylib = line.strip().split(" ")[0]
        if dylib.startswith("@rpath/libswift") and dylib.endswith(".dylib"):
            name = dylib[len("@rpath/libswift") : -len(".dylib")]
            if name in linked_frameworks:
                args += ["-change", dylib, "/System/Library/Frameworks/{0}.framework/Versions/A/{0}".format(name)]
    if args:
        subprocess.check_call([env["INSTALL_NAME_TOOL"]] + args + [target[0]])


if __name__ == '__main__':
    subprocess_main(globals())
