"""Writing agent: one LLM call per section, stitched into a Draft.

Placeholders left for the media node (it also owns mermaid -> image URL):
- `![alt]({{media:N}})`   N = 0-based index among sections with needs_media (filled in directly if `media` is given)
- `![alt]({{diagram:N}})` N = 0-based diagram index; the fenced ```mermaid block right below it is its source.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from agents import BUDGET, load_prompt, persona, pick_excerpt, run_deep, trim
from agents.subagents import SUBAGENTS, build_subagents, load_module
from agents.tools.read_tool import make_read_tools
from agents.utils import call_llm
from agents.utils.guards import safe_deep_agent
from contracts import Draft, MediaItem, Outline, PocketFlowResult, Section


class _Meta(BaseModel):
    meta_description: str
    tags: list[str] = []


def _system() -> str:
    return "\n\n".join([persona("writer"), load_prompt("writing"), load_prompt("human_voice"), load_prompt("hooks")])


def build_writing_agent(pf: PocketFlowResult, *, session_id: str | None = None):
    model = call_llm.get_model("writing", session_id=session_id)
    tools = make_read_tools(pf)
    return safe_deep_agent(
        model=model,
        tools=tools,
        system_prompt=_system(),
        subagents=build_subagents(["code_writer", "diagram"], tools, model),
        name="writing",
    )


def _repo_url(pf: PocketFlowResult) -> str:
    m = re.search(r"https://github\.com/[\w.-]+/[\w.-]+", pf.index_md)
    return m.group(0) if m else f"https://github.com/search?q={pf.project}"


def _prev_section(previous: Draft | None, heading: str) -> str:
    if not previous:
        return ""
    for part in re.split(r"(?m)^(?=## )", previous.markdown):
        if part.startswith("## " + heading):
            return trim(part, 1500)
    return ""


def run_writing(
    outline: Outline,
    pf: PocketFlowResult,
    *,
    media: list[MediaItem] | None = None,
    feedback: str | None = None,
    previous: Draft | None = None,
    session_id: str,
) -> Draft:
    sid = session_id
    sys_prompt = _system()
    budget = max(40, outline.target_words // (len(outline.sections) + 2))  # words per part (incl. intro, wrap-up)
    kw = outline.keyword
    notes = run_deep(
        build_writing_agent(pf, session_id=sid),
        f"Post: {outline.title}. List chapters, read the most relevant one, reply with 4 short bullet notes.",
    )

    def write(task: str, query: str, extra: str = "") -> str:
        fb = f"\nEditor feedback to address: {feedback}" if feedback else ""
        p = f"{task}{fb}\n{extra}\nChapter text:\n{pick_excerpt(pf, query, BUDGET)}\nNotes: {trim(notes, 800)}"
        return call_llm.complete(p, session_id=sid, system=sys_prompt).strip()

    parts = [
        write(
            f"Write the introduction (about {budget} words, open with a hook) for the post '{outline.title}' for {outline.audience or 'engineers'}. "
            f"Use the exact phrase '{kw}' within the first 50 words.",
            outline.title,
        )
    ]
    if kw.lower() not in " ".join(parts[0].split()[:100]).lower():
        parts[0] = f"Here is what you need to know about {kw}. " + parts[0]

    dmod, n_media, n_diag = load_module("diagram"), 0, 0
    all_mermaid = [m for c in pf.chapters for m in c.mermaid]
    for sec in outline.sections:
        parts.append(_section(sec, write, budget, dmod, pf, sid, previous, media or [], n_media, n_diag, all_mermaid))
        n_media += sec.needs_media
        n_diag += sec.needs_diagram

    url = _repo_url(pf)
    concl = write(
        f"Write a wrap-up (about {budget // 2} words, no recap list, no 'In conclusion') for '{outline.title}' "
        f"ending with one concrete next step: explore the repository at {url}.",
        outline.title,
    )
    if url not in concl:
        concl += f"\n\n[Explore the repository on GitHub]({url})."
    parts.append("## Conclusion\n\n" + re.sub(r"(?m)^#{1,6} .*\n+", "", concl, count=1).strip())

    body = "\n\n".join(parts)
    meta = call_llm.invoke_json(
        f"Write a 140-160 character meta description containing '{kw}' and 3-5 lowercase tags for this post.\n"
        f"Title: {outline.title}\nStart:\n{trim(body, 1500)}",
        _Meta,
        session_id=sid,
    )
    return Draft(
        title=outline.title,
        slug=outline.slug,
        markdown=body,
        meta_description=meta.meta_description.strip(),
        tags=meta.tags[:5],
        version=(previous.version + 1) if previous else 1,
    )


def _section(sec: Section, write, budget: int, dmod, pf, sid, previous, media, n_media, n_diag, all_mermaid) -> str:
    query = sec.heading + " " + " ".join(sec.points)
    prev = _prev_section(previous, sec.heading)
    extra = f"Previous version of this section (improve it):\n{prev}\n" if prev else ""
    task = (
        f"Write the section '{sec.heading}' (do not output the heading). About {budget} words. Tone: {sec.tone}. Cover: "
        + "; ".join(sec.points or [sec.heading])
    )
    out = [f"## {sec.heading}", write(task, query, extra)]
    if sec.needs_code:
        code = call_llm.complete(
            f"Section: {sec.heading}\nChapter text:\n{pick_excerpt(pf, query)}",
            session_id=sid,
            system=SUBAGENTS["code_writer"]["system_prompt"],
        ).strip()
        out.append(code if "```" in code else f"```\n{code}\n```")
    if sec.needs_diagram:
        src = dmod.clean_mermaid(
            call_llm.complete(
                f"Diagram for section: {sec.heading}\nChapter text:\n{pick_excerpt(pf, query)}",
                session_id=sid,
                system=SUBAGENTS["diagram"]["system_prompt"],
            )
        )
        if src is None and n_diag < len(all_mermaid):
            src = dmod.clean_mermaid(all_mermaid[n_diag])
        if src:
            out.append(f"![Diagram: {sec.heading}]({{{{diagram:{n_diag}}}}})\n\n```mermaid\n{src}\n```")
    if sec.needs_media:
        if n_media < len(media):
            m = media[n_media]
            out.append(f"![{m.alt or sec.heading}]({m.url})")
        else:
            out.append(f"![{sec.heading}]({{{{media:{n_media}}}}})")
    return "\n\n".join(out)
