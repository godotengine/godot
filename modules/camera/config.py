def can_build(env, platform):

    return (
        platform == "macos"
        or platform == "windows"
        or (platform == "linuxbsd" and "-linux" in env["target_triple"].lower())
        or platform == "android"
        or platform == "ios"
        or platform == "visionos"
    )


def configure(env):
    pass
