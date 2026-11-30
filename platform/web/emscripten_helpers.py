import json
import os

from SCons.Util import WhereIs

from platform_methods import get_build_version


def run_closure_compiler(target, source, env, for_signature):
    closure_bin = os.path.join(
        os.path.dirname(WhereIs("emcc")),
        "node_modules",
        ".bin",
        "google-closure-compiler",
    )
    cmd = [WhereIs("node"), closure_bin]
    cmd.extend(["--compilation_level", "ADVANCED_OPTIMIZATIONS"])
    for allow in ["header", "callback"]:
        cmd.extend(["--extra_annotation_name", allow])
    if env["warnings"] != "none":
        if env["werror"]:
            cmd.append("--jscomp_error='*'")
        else:
            cmd.append("--jscomp_warning='*'")
    for f in env["JSEXTERNS"]:
        cmd.extend(["--externs", f.get_abspath()])
    for f in source:
        cmd.extend(["--js", f.get_abspath()])
    cmd.extend(["--js_output_file", target[0].get_abspath()])
    return " ".join(cmd)


def create_engine_file(env, target, source, externs, threads_enabled):
    reason = ""
    if not env["webgpu"]:
        reason = "WebGPU is not included in this runtime. Use a WebGPU-enabled runtime or another rendering driver."
    subst_dict = {
        "___GODOT_THREADS_ENABLED": "true" if threads_enabled else "false",
        "___GODOT_WEBGPU_UNAVAILABLE_REASON___": json.dumps(reason),
        "___GODOT_DOUBLE_PRECISION___": "true" if env["precision"] == "double" else "false",
    }
    prepared = env.Substfile(
        target=str(target) + ".pre.js" if env["use_closure_compiler"] else target,
        source=[env.File(s) for s in source],
        SUBST_DICT=subst_dict,
    )
    if env["use_closure_compiler"]:
        return env.BuildJS(target, prepared, JSEXTERNS=externs)
    return prepared


def create_template_zip(env, js, wasm, side, libgodot):
    binary_name = "godot.editor" if env.editor_build else "godot"
    zip_dir = env.Dir(env.GetTemplateZipPath())
    in_files = [
        js,
        "#platform/web/js/libs/audio.worklet.js",
        "#platform/web/js/libs/audio.position.worklet.js",
    ]
    out_files = [
        zip_dir.File(binary_name + ".js"),
        zip_dir.File(binary_name + ".audio.worklet.js"),
        zip_dir.File(binary_name + ".audio.position.worklet.js"),
    ]
    if wasm is not None:
        in_files.append(wasm)  # Wasm (contains the actual Godot code).
        out_files.append(zip_dir.File(binary_name + ".wasm"))
    # 2dog: include the optional dynamic side module.
    if side is not None:
        in_files.append(side)  # Side wasm (contains the actual Godot code).
        out_files.append(zip_dir.File(binary_name + ".side.wasm"))
    if env["webgpu"]:
        # Web export enables WebGPU startup only for templates containing this marker.
        in_files.append("#thirdparty/emdawnwebgpu/VERSION.txt")
        out_files.append(zip_dir.File("webgpu.txt"))

    service_worker = "#misc/dist/html/service-worker.js"
    if env.editor_build:
        # HTML
        html = "#misc/dist/html/editor.html"
        cache = [
            "godot.editor.html",
            "godot.editor.iframe.html",
            "offline.html",
            "godot.editor.js",
            "godot.editor.audio.worklet.js",
            "godot.editor.audio.position.worklet.js",
            "logo.svg",
            "favicon.png",
            "inter-regular.woff2",
            "inter-bold.woff2",
        ]
        opt_cache = ["godot.editor.wasm"]

        env["GODOT_WEB_FILESIZES"] = lambda: json.dumps({"godot.editor.wasm": wasm.get_size()})
        subst_dict = {
            "___GODOT_VERSION___": get_build_version(False),
            "___GODOT_NAME___": "GodotEngine",
            "___GODOT_CACHE___": json.dumps(cache),
            "___GODOT_OPT_CACHE___": json.dumps(opt_cache),
            "___GODOT_OFFLINE_PAGE___": "offline.html",
            "___GODOT_THREADS_ENABLED___": "true" if env["threads"] else "false",
            "___GODOT_ENSURE_CROSSORIGIN_ISOLATION_HEADERS___": "true",
        }
        subst_dict_sizes = dict(subst_dict)
        subst_dict_sizes["___GODOT_EDITOR_FILESIZES___"] = "${GODOT_WEB_FILESIZES()}"
        html = env.Substfile(target="#bin/godot${PROGSUFFIX}.html", source=html, SUBST_DICT=subst_dict_sizes)
        env.Depends(html, wasm)
        in_files.append(html)
        out_files.append(zip_dir.File(binary_name + ".html"))
        iframe = env.Textfile(
            target="#bin/godot${PROGSUFFIX}.iframe.html",
            source='<!DOCTYPE html>\n<html lang="en"><head><title></title></head></html>',
        )
        in_files.append(iframe)
        out_files.append(zip_dir.File(binary_name + ".iframe.html"))
        # And logo/favicon
        in_files.append("#misc/dist/html/logo.svg")
        out_files.append(zip_dir.File("logo.svg"))
        in_files.append("#misc/logo/icon.png")
        out_files.append(zip_dir.File("favicon.png"))
        # PWA
        service_worker = env.Substfile(
            target="#bin/godot${PROGSUFFIX}.service.worker.js",
            source=service_worker,
            SUBST_DICT=subst_dict,
        )
        in_files.append(service_worker)
        out_files.append(zip_dir.File("service.worker.js"))
        in_files.append("#misc/dist/html/manifest.json")
        out_files.append(zip_dir.File("manifest.json"))
        in_files.append("#misc/dist/html/offline.html")
        out_files.append(zip_dir.File("offline.html"))
        in_files.append("#thirdparty/fonts/Inter_Regular.woff2")
        out_files.append(zip_dir.File("inter-regular.woff2"))
        in_files.append("#thirdparty/fonts/Inter_Bold.woff2")
        out_files.append(zip_dir.File("inter-bold.woff2"))
    else:
        # HTML
        in_files.append("#misc/dist/html/full-size.html")
        out_files.append(zip_dir.File(binary_name + ".html"))
        in_files.append(service_worker)
        out_files.append(zip_dir.File(binary_name + ".service.worker.js"))
        in_files.append("#misc/dist/html/offline-export.html")
        out_files.append(zip_dir.File("godot.offline.html"))

    if libgodot is not None:
        libgodot_dir = zip_dir.Dir("libgodot")

        def add_libgodot_folder(dir_name, files):
            files_dir = libgodot_dir.Dir(dir_name)
            for file in files:
                in_files.append(file)
                out_files.append(files_dir.File(file.name))

        if "libgodot" in libgodot:
            in_files.append(libgodot["libgodot"])
            out_files.append(libgodot_dir.File("libgodot.a"))
        in_files.append(libgodot["config"])
        out_files.append(libgodot_dir.File("config.json"))

        add_libgodot_folder("js_library", libgodot["JS_LIBS"])
        add_libgodot_folder("pre_js", libgodot["JS_PRE"])
        add_libgodot_folder("post_js", libgodot["JS_POST"])
        add_libgodot_folder("externs", libgodot["JS_EXTERNS"])

    zip_files = env.NoCache(env.InstallAs(out_files, in_files))
    env.NoCache(
        env.Zip(
            "#bin/godot",
            zip_files,
            ZIPROOT=zip_dir,
            ZIPSUFFIX="${PROGSUFFIX}${ZIPSUFFIX}",
        )
    )


def get_template_zip_path(env):
    return "#bin/.web_zip"


def add_js_libraries(env, libraries):
    env.Append(JS_LIBS=env.File(libraries))


def add_js_pre(env, js_pre):
    env.Append(JS_PRE=env.File(js_pre))


def add_js_post(env, js_post):
    env.Append(JS_POST=env.File(js_post))


def add_js_externs(env, externs):
    env.Append(JS_EXTERNS=env.File(externs))
