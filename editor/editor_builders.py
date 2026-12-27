"""Functions used to generate source files during build time"""

import hashlib
import os.path

import methods


def doc_data_class_path_builder(target, source, env):
    paths = dict(sorted(source[0].read().items()))
    data = "\n".join([f'\t{{"{key}", "{value}"}},' for key, value in paths.items()])
    with methods.generated_wrapper(str(target[0])) as file:
        file.write(
            f"""\
struct _DocDataClassPath {{
	const char *name;
	const char *path;
}};

inline constexpr int _doc_data_class_path_count = {len(paths)};
inline constexpr _DocDataClassPath _doc_data_class_paths[{len(paths) + 1}] = {{
	{data}
	{{nullptr, nullptr}},
}};
"""
        )


def register_exporters_builder(target, source, env):
    platforms = source[0].read()
    exp_inc = "\n".join([f'#include "platform/{p}/export/export.h"' for p in platforms])
    exp_reg = "\n\t".join([f"register_{p}_exporter();" for p in platforms])
    exp_type = "\n\t".join([f"register_{p}_exporter_types();" for p in platforms])
    with methods.generated_wrapper(str(target[0])) as file:
        file.write(
            f"""\
#include "register_exporters.h"

{exp_inc}

void register_exporters() {{
	{exp_reg}
}}

void register_exporter_types() {{
	{exp_type}
}}
"""
        )


def make_doc_header(target, source, env):
    buffer = b"".join([methods.get_buffer(src) for src in map(str, source)])
    decomp_size = len(buffer)
    buffer = methods.compress_buffer_zstd(buffer, env)

    with methods.generated_wrapper(str(target[0])) as file:
        file.write(f"""\
inline constexpr const char *_doc_data_hash = "{hashlib.sha256(buffer).hexdigest()}";
inline constexpr int _doc_data_compressed_size = {len(buffer)};
inline constexpr int _doc_data_uncompressed_size = {decomp_size};
inline constexpr const unsigned char _doc_data_compressed[] = {{
	{methods.format_buffer(buffer, 1)}
}};
""")


def make_editor_images_action(target, source, env):
    icons_names = []
    icons_raw = []

    for idx, svg in enumerate(source):
        path = str(svg)
        with open(path, encoding="utf-8", newline="\n") as file:
            icons_raw.append(methods.to_raw_cstring(file.read()))

        name = os.path.splitext(os.path.basename(path))[0]
        icons_names.append(f'"{name}"')

    icons_names_str = ",\n\t".join(icons_names)
    icons_raw_str = ",\n\t".join(icons_raw)

    with methods.generated_wrapper(str(target[0])) as file:
        file.write(f"""\
inline constexpr int editor_doc_images_count = {len(icons_names)};
inline constexpr const char *editor_doc_images_sources[] = {{
	{icons_raw_str}
}};

inline constexpr const char *editor_doc_images_names[] = {{
	{icons_names_str}
}};
""")


def make_translations(target, source, env):
    target_h, target_cpp = str(target[0]), str(target[1])

    category = os.path.basename(target_h).split("_")[0]
    sorted_paths = sorted([src.abspath for src in source], key=lambda path: os.path.splitext(os.path.basename(path))[0])

    xl_names = []

    with methods.generated_wrapper(target_cpp) as file:
        offset = 0
        full_buffer = b""
        for path in sorted_paths:
            name = os.path.splitext(os.path.basename(path))[0]
            buffer = methods.get_buffer(path)
            if name == category:
                name = "source"

            full_buffer += buffer

            xl_names.append([name, len(buffer), offset])
            offset += len(buffer)

        decomp_size = len(full_buffer)
        full_buffer = methods.compress_buffer_zstd(full_buffer, env)

        file.write(f"""\
#include "{target_h}"

const unsigned int _{category}_decomp_size = {decomp_size};
const unsigned int _{category}_comp_size = {len(full_buffer)};
const unsigned char _{category}_translation_compressed[] = {{
	{methods.format_buffer(full_buffer, 1)}
}};

const EditorTranslationList _{category}_translations[] = {{
""")

        for x in xl_names:
            file.write(f'\t{{ "{x[0]}", {x[1]}, {x[2]} }},\n')

        file.write("""\
	{ nullptr, 0, 0 },
};
""")

    with methods.generated_wrapper(target_h) as file:
        file.write(f"""\

#ifndef EDITOR_TRANSLATION_LIST
#define EDITOR_TRANSLATION_LIST

struct EditorTranslationList {{
	const char* lang;
    unsigned int size;
    unsigned int offset;
}};

#endif // EDITOR_TRANSLATION_LIST

extern const unsigned int _{category}_decomp_size;
extern const unsigned int _{category}_comp_size;
extern const unsigned char _{category}_translation_compressed[];
extern const EditorTranslationList _{category}_translations[];
""")
