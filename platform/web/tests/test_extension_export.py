"""Exercise Web GDExtension delivery through the editor CLI."""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main(editor: Path, work: Path) -> None:
    project = work / "project"
    project.mkdir()
    (project / "project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="Web extensions"\nrun/main_scene="res://main.tscn"\n'
        '[rendering]\nrenderer/rendering_method="gl_compatibility"\n'
    )
    (project / "main.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://check.gd" id="1"]\n'
        '[node name="Check" type="Node"]\nscript = ExtResource("1")\n'
    )
    (project / "check.gd").write_text(
        """extends Node

func _ready() -> void:
    var args := OS.get_cmdline_user_args()
    var embedded := args[0] == "embedded"
    for asset in args.slice(1):
        var path := "res://" + str(asset)
        if FileAccess.file_exists(path) != embedded or (embedded and FileAccess.get_file_as_string(path) != asset):
            push_error("Unexpected archive contents for " + path)
            get_tree().quit(1)
            return
    print("WEB_EXTENSION_PACK_VERIFIED")
    get_tree().quit()
"""
    )
    assets = ["modules/extension.wasm", "deps/dependency.wasm"]
    for asset in assets:
        path = project / asset
        path.parent.mkdir()
        path.write_text(asset)

    (project / "test.gdextension").write_text(
        '[configuration]\nentry_symbol="test_init"\ncompatibility_minimum="4.3"\ninclude_tags=PackedStringArray("web")\n'
        '[libraries]\nweb.wasm32="res://modules/extension.wasm"\n'
        '[dependencies]\nweb.wasm32={"res://deps/dependency.wasm": ""}\n'
    )
    template = work / "template.zip"
    with zipfile.ZipFile(template, "w") as archive:
        archive.writestr("godot.html", "$GODOT_CONFIG")
    (project / "export_presets.cfg").write_text(
        '[preset.0]\nname="Web"\nplatform="Web"\nexport_filter="all_resources"\ninclude_filter=""\nexclude_filter=""\n'
        "[preset.0.options]\nvariant/extensions_support=true\nvram_texture_compression/for_mobile=false\n"
        f'custom_template/debug="{template.as_posix()}"\n'
    )

    def run(*args: str | Path) -> str:
        result = subprocess.run(
            [editor, "--headless", "--audio-driver", "Dummy", *args],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        if result.returncode:
            raise RuntimeError(f"{result.args} exited {result.returncode}\n{result.stdout}")
        return result.stdout

    def verify_pack(pack: Path, mode: str) -> None:
        log = run("--main-pack", pack, "--", mode, *assets)
        assert "WEB_EXTENSION_PACK_VERIFIED" in log, log

    run("--path", project, "--import")
    for mode in ("ordinary", "host"):
        marker = ["--", "--2dog-host-pack"] if mode == "host" else []
        for extension in ("pck", "zip"):
            destination = work / f"{mode}-{extension}"
            destination.mkdir()
            pack = destination / f"game.{extension}"
            run("--path", project, "--export-pack", "Web", pack, *marker)
            verify_pack(pack, "embedded")
            assert set(destination.iterdir()) == {pack}, f"Unexpected sidecar in {destination}"

    full = work / "full"
    full.mkdir()
    html = full / "game.html"
    run("--path", project, "--export-debug", "Web", html)
    verify_pack(full / "game.pck", "external")
    assert sorted(json.loads(html.read_text())["gdextensionLibs"]) == sorted(Path(asset).name for asset in assets)
    for asset in assets:
        assert (full / Path(asset).name).read_text() == asset
    print("Web GDExtension delivery passed for ordinary and host PCK/ZIP and full HTML export.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        main(Path(sys.argv[1]).resolve(), Path(temp))
