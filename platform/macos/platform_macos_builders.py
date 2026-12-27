"""Functions used to generate source files during build time"""

import os
import shutil
import subprocess

from methods import get_version_info
from platform_methods import lipo, lipo_find_archs


def generate_bundle(target, source, env):
    bin_dir = env.Dir("#bin").abspath

    if env.editor_build:
        # Editor bundle.
        prefix = "godot." + env["platform"] + "." + env["target"]
        if env.dev_build:
            prefix += ".dev"
        if env["precision"] == "double":
            prefix += ".double"

        # Lipo editor executable.
        if env["generate_bundle_universal"]:
            target_archs = lipo_find_archs(bin_dir + "/" + prefix, env.extra_suffix + env.module_version_string)
            target_bin = lipo(bin_dir + "/" + prefix, env.extra_suffix + env.module_version_string)
            arch_suffix = ""
        else:
            target_archs = [env["arch"]]
            target_bin = bin_dir + "/" + prefix + "." + env["arch"] + env.extra_suffix + env.module_version_string
            arch_suffix = "_" + env["arch"]
            if env.extra_suffix + env.module_version_string != "":
                arch_suffix += "_"

        # Assemble .app bundle and update version info.
        app_dir = env.Dir(
            "#bin/" + (prefix + arch_suffix + env.extra_suffix + env.module_version_string).replace(".", "_") + ".app"
        ).abspath
        templ = env.Dir("#misc/dist/macos_tools.app").abspath
        if os.path.exists(app_dir):
            shutil.rmtree(app_dir)

        # Create the .app bundle directory itself from scratch so that the creation
        # date is accurate, but copy the rest of the template over.
        os.mkdir(app_dir)
        shutil.copytree(
            os.path.join(templ, "Contents"),
            os.path.join(app_dir, "Contents"),
            ignore=shutil.ignore_patterns("Info*.plist"),
        )

        if not os.path.isdir(app_dir + "/Contents/MacOS"):
            os.mkdir(app_dir + "/Contents/MacOS")
        if target_bin != "":
            shutil.copy(target_bin, app_dir + "/Contents/MacOS/Godot")
        if "mono" in env.module_version_string:
            shutil.copytree(env.Dir("#bin/GodotSharp").abspath, app_dir + "/Contents/Resources/GodotSharp")
        version = get_version_info("", True)
        with open(env.Dir("#misc/dist/macos").abspath + "/editor_info_plist.template", "rt", encoding="utf-8") as fin:
            with open(app_dir + "/Contents/Info.plist", "wt", encoding="utf-8", newline="\n") as fout:
                min_ver_string = ""
                for arch in target_archs:
                    min_ver_string += "\t\t<key>" + arch + "</key>\n"
                    if arch == "x86_64":
                        min_ver_string += "\t\t<string>11.0</string>\n"
                    else:
                        min_ver_string += "\t\t<string>13.0</string>\n"
                for line in fin:
                    line = line.replace("$min_version_info", min_ver_string)
                    line = line.replace("$version", "{major}.{minor}.{patch}.{status}.{build}".format(**version))
                    line = line.replace("$short_version", "{major}.{minor}.{patch}".format(**version))
                    if version["build"] != "official" and version["build"] != "steam":
                        line = line.replace("org.godotengine.godot", "org.godotengine.godot." + version["build"])
                    fout.write(line)

        # Sign .app bundle.
        if env["bundle_sign_identity"] != "":
            sign_command = [
                "codesign",
                "-s",
                env["bundle_sign_identity"],
                "--deep",
                "--force",
                "--options=runtime",
                "--entitlements",
            ]
            if env.dev_build:
                sign_command += [env.Dir("#misc/dist/macos").abspath + "/editor_debug.entitlements"]
            else:
                sign_command += [env.Dir("#misc/dist/macos").abspath + "/editor.entitlements"]
            sign_command += [app_dir]
            subprocess.run(sign_command)

    else:
        # Template bundle.
        app_prefix = "godot." + env["platform"]
        rel_prefix = "godot." + env["platform"] + "." + "template_release"
        dbg_prefix = "godot." + env["platform"] + "." + "template_debug"
        if env.dev_build:
            app_prefix += ".dev"
            rel_prefix += ".dev"
            dbg_prefix += ".dev"
        if env["precision"] == "double":
            app_prefix += ".double"
            rel_prefix += ".double"
            dbg_prefix += ".double"

        # Lipo template executables.
        rel_target_bin = lipo(bin_dir + "/" + rel_prefix, env.extra_suffix + env.module_version_string)
        dbg_target_bin = lipo(bin_dir + "/" + dbg_prefix, env.extra_suffix + env.module_version_string)

        # Assemble .app bundle.
        app_dir = env.Dir("#bin/macos_template.app").abspath
        templ = env.Dir("#misc/dist/macos_template.app").abspath
        if os.path.exists(app_dir):
            shutil.rmtree(app_dir)
        shutil.copytree(templ, app_dir)
        if not os.path.isdir(app_dir + "/Contents/MacOS"):
            os.mkdir(app_dir + "/Contents/MacOS")
        if rel_target_bin != "":
            shutil.copy(rel_target_bin, app_dir + "/Contents/MacOS/godot_macos_release.universal")
        if dbg_target_bin != "":
            shutil.copy(dbg_target_bin, app_dir + "/Contents/MacOS/godot_macos_debug.universal")

        # ZIP .app bundle.
        zip_dir = env.Dir(
            "#bin/" + (app_prefix + env.extra_suffix + env.module_version_string).replace(".", "_")
        ).abspath
        shutil.make_archive(zip_dir, "zip", root_dir=bin_dir, base_dir="macos_template.app")
        shutil.rmtree(app_dir)


def make_debug_macos(target, source, env):
    dst = str(target[0])
    if env["macports_clang"] != "no":
        mpprefix = os.environ.get("MACPORTS_PREFIX", "/opt/local")
        mpclangver = env["macports_clang"]
        dsymutil = f"{mpprefix}/libexec/llvm-{mpclangver}/bin/llvm-dsymutil"
    else:
        dsymutil = "dsymutil"
    subprocess.run([dsymutil, dst, "-o", f"{dst}.dSYM"], check=True)
    if "APPLE_LLVM_CROSS" in os.environ or "osxcross" in env:
        subprocess.run(["llvm-strip", dst], check=True)
    else:
        subprocess.run(["strip", "-u", "-r", dst], check=True)
