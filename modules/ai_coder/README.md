# AI Coder editor module

This is an editor-only Godot module. The dock supports Gemini `generateContent`
and OpenAI-compatible chat-completions endpoints. Configure provider, model,
endpoint, and API key in the dock; values are saved in Editor Settings below
`ai_coder/`. API keys are stored in the local editor settings file, so use a
key appropriate for local storage.

The assistant can propose project-file reads/writes, directory listings,
current-scene inspection, node creation, an approved headless editor startup,
and (optionally enabled) shell commands. Every model-proposed action is shown
in the dock and must be explicitly approved. File and scene edits are recorded
in the editor undo history. Shell execution is disabled by default and requires
both enabling it in the dock and approving each request.

The test runner starts the current editor executable with
`--headless --path <project> --editor --quit`. This is a startup smoke test,
not a project-specific unit-test framework.
