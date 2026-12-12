KEYWORDS = (
    "graph", "flowchart", "sequenceDiagram", "classDiagram", "stateDiagram", "stateDiagram-v2",
    "erDiagram", "gantt", "pie", "journey", "mindmap", "timeline",
)

SPEC = {
    "name": "diagram",
    "description": "Creates one mermaid diagram from chapter content.",
    "system_prompt": (
        "You draw ONE mermaid diagram (max 12 nodes) from the provided chapter text. Reply with ONLY the "
        "mermaid source, no fences, no prose. The first word must be one of: graph, flowchart, "
        "sequenceDiagram, classDiagram, stateDiagram-v2, erDiagram. Use short labels; no parentheses or "
        "quotes inside labels."
    ),
    "tool_names": ["read_chapter", "read_chapter_lines"],
}


def clean_mermaid(text: str) -> str | None:
    """Strip fences; return source if it starts with a known mermaid keyword and has >1 line, else None."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    t = t.strip()
    first = t.split(None, 1)[0] if t else ""
    return t if first in KEYWORDS and "\n" in t else None
