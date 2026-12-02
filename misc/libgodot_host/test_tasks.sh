#!/usr/bin/env bash
set -eu

host=$(realpath "$1")
target=$2
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
project="$root/project"
mkdir -p "$project/child" "$root/aliases"
ln -s "$project/child" "$root/aliases/link"
printf 'config_version=5\n' > "$project/project.godot"
cp "$project/project.godot" "$project/child/project.godot"

# The raw link/.. resolves against its target. A missing component requires simplifying before resolving the link.
"$host" --project-path "$root/aliases/link/.." "$project/project.godot" "$target"
"$host" --project-path "$root/missing/../aliases/link" "$project/child/project.godot" "$target"

mkdir -p "$project/addons/host_test"
cat >> "$project/project.godot" <<'EOF'
[editor_plugins]
enabled=PackedStringArray("res://addons/host_test/plugin.cfg")
EOF
cat > "$project/export_presets.cfg" <<'EOF'
[preset.0]
name="Web"
platform="Web"
export_filter="all_resources"
include_filter=""
exclude_filter=""
[preset.0.options]
variant/extensions_support=false
EOF
cat > "$project/addons/host_test/plugin.cfg" <<'EOF'
[plugin]
name="Host argument check"
script="plugin.gd"
EOF
cat > "$project/addons/host_test/plugin.gd" <<'EOF'
@tool
extends EditorPlugin

func _enter_tree():
	if "--libgodot-test-argument" in OS.get_cmdline_args():
		var marker := FileAccess.open("res://export-marker.txt", FileAccess.WRITE)
		marker.store_string("\n".join(OS.get_cmdline_user_args()))
EOF

"$host" --export "$project" "$root/export.pck" "$target"
if [ "$target" = "editor" ]; then
	test -s "$root/export.pck"
	test "$(cat "$project/export-marker.txt")" = "--2dog-host-pack"
fi
