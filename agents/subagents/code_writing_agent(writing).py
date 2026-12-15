SPEC = {
    "name": "code-writer",
    "description": "Writes one short, correct code snippet for a blog section, grounded in code from the chapters.",
    "system_prompt": (
        "You write ONE code snippet (max 12 lines) for a blog post. Base it only on code shown in the "
        "provided text; do not invent APIs. If real source files are given, copy the lines exactly from them, "
        "in their own language, and ignore code in the chapter text. Reply with a single fenced code block with a language "
        "tag, then one sentence explaining it. No other text."
    ),
    "tool_names": ["read_chapter", "read_chapter_lines"],
}
