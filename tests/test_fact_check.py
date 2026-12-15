"""Fact check on a fake model: what is flagged, what is kept, what is rewritten or cut. Offline."""

from __future__ import annotations

import pytest

from agents import fact_check as fc
from agents.utils.call_llm import LLMUnavailable
from contracts import Draft, FactIssue, FactReport
from nodes.fact_check_node import fact_line

README = "# Tool\nInstall with `uv pip install tool`. The timeout is 8000 ms. It supports 40 files.\n"
CODE = "import { Agent } from './agent'\nexport const limit = 5\n"
SRC = fc.Sources(primary=[("README.md", README), ("src/a.ts", CODE)])


def draft(md: str, **kw) -> Draft:
    return Draft(**{"title": "Tool", "slug": "tool", "markdown": md, "meta_description": "About the tool", "tags": ["a"], **kw})


@pytest.fixture
def llm(monkeypatch):
    """checks: scripted model answers (last one repeats); rewrites: text for each rewritten block."""

    class Fake:
        checks = [fc._Check()]
        rewrites: list[str] = []
        prompts: list[str] = []

    f = Fake()
    f.prompts = []

    def invoke_json(prompt, schema, session_id=None):
        f.prompts.append(prompt)
        item = f.checks.pop(0) if len(f.checks) > 1 else f.checks[0]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(fc.call_llm, "invoke_json", invoke_json)
    monkeypatch.setattr(fc.call_llm, "complete", lambda p, session_id=None: f.prompts.append(p) or f.rewrites.pop(0))
    return f


def kinds(md):
    return [(i.kind, i.why) for i in fc.code_findings(md, SRC)]


def test_numbers_need_a_source():
    assert kinds("It handles 40 files.") == []
    assert [k for k, _ in kinds("It took 0.9 s on my laptop.")] == ["number"]
    assert [k for k, _ in kinds("It handles 400 files.")] == ["number"]


def test_commands_need_a_source():
    ok = "```bash\ncd app\n# a comment\nuv pip install tool\n```"
    assert kinds(ok) == []
    assert [k for k, _ in kinds("```bash\nuv install tool\n```")] == ["command"]
    assert [k for k, _ in kinds("Run `uv install tool` now.")] == ["command"]


def test_imports_need_a_source():
    assert kinds("```ts\nimport { Agent } from './agent'\n```") == []
    assert [k for k, _ in kinds('```json\n{"action": "click", "selector": "#login"}\n```')] == ["code"]
    assert kinds("```text\nany output\n```") == []
    assert [k for k, _ in kinds("```python\nfrom tool_sdk import Agent\n```")] == ["code"]


def test_diagrams_and_images_are_not_checked():
    assert kinds("```mermaid\nflowchart TD\n A[900 ms]-->B\n```\n\n![900 ms](https://x.test/a.png)") == []


def test_real_evidence_clears_a_number_but_a_fake_quote_does_not(llm):
    d = draft("It waits 8 seconds.")
    llm.checks = [fc._Check(evidence=[fc._Evidence(number=1, source_quote="The timeout is 8000 ms")])]
    assert fc.find_issues(d, SRC, None) == []
    llm.checks = [fc._Check(evidence=[fc._Evidence(number=1, source_quote="The timeout is 8 seconds")])]
    assert len(fc.find_issues(d, SRC, None)) == 1


def test_evidence_never_clears_a_command(llm):
    llm.checks = [fc._Check(evidence=[fc._Evidence(number=1, source_quote="Install with")])]
    assert len(fc.find_issues(draft("```bash\nuv install tool\n```"), SRC, None)) == 1


def test_model_claims_that_are_not_in_the_draft_are_ignored(llm):
    llm.checks = [fc._Check(unsupported=[FactIssue(quote="never written", kind="fact")])]
    assert fc.find_issues(draft("Hello."), SRC, None) == []


def test_unsupported_story_is_rewritten_and_the_rest_is_untouched(llm):
    story = FactIssue(quote="I spent three hours debugging it.", kind="personal")
    llm.checks = [fc._Check(unsupported=[story]), fc._Check()]
    llm.rewrites = ["Picture a long night of debugging."]
    new, r = fc.check_and_fix(draft("## A\n\nI spent three hours debugging it.\n\nKeep me."), SRC)
    assert new.markdown == "## A\n\nPicture a long night of debugging.\n\nKeep me."
    assert (r.checked, len(r.found), r.removed, r.unresolved) == (True, 1, 0, [])


def test_claim_that_survives_rewriting_is_cut_with_its_empty_section(llm):
    llm.rewrites = ["It took 0.9 s."] * fc.FIX_ROUNDS
    new, r = fc.check_and_fix(draft("## Keep\n\nFine.\n\n## Speed\n\nIt took 0.9 s."), SRC)
    assert new.markdown == "## Keep\n\nFine."
    assert r.removed == 1


def test_bad_code_is_replaced_by_a_fence_or_removed(llm):
    bad = "```python\nfrom tool_sdk import Agent\n```"
    llm.rewrites = ["Sure:\n```ts\nexport const limit = 5\n```"]
    assert "limit = 5" in fc.check_and_fix(draft(f"Hi.\n\n{bad}"), SRC)[0].markdown
    llm.rewrites = ["REMOVE"]
    assert fc.check_and_fix(draft(f"Hi.\n\n{bad}"), SRC)[0].markdown == "Hi."


def test_unfixable_title_is_reported_to_the_owner(llm):
    llm.rewrites = ["Tool in 0.9 s"] * fc.FIX_ROUNDS
    new, r = fc.check_and_fix(draft("Hello.", title="Tool in 0.9 s"), SRC)
    assert new.title == "Tool in 0.9 s" and r.unresolved == ["Tool in 0.9 s"]
    assert "Please verify: Tool in 0.9 s" in fact_line(r)


def test_llm_outage_is_reported_and_bad_commands_are_still_cut(llm):
    llm.checks = [LLMUnavailable("down")]
    new, r = fc.check_and_fix(draft("Hi.\n\n```bash\nuv install tool\n```"), SRC)
    assert new.markdown == "Hi." and not r.checked
    assert "could not finish" in fact_line(r)


def test_clean_draft_is_returned_unchanged(llm):
    d = draft("## A\n\nHello.\n\n\nWorld.")
    assert fc.check_and_fix(d, SRC) == (d, FactReport(checked=True))


def test_repo_reader_skips_symlinks_and_vendored_code(tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text("TOPSECRET")
    repo = tmp_path / "src"
    (repo / "node_modules").mkdir(parents=True)
    (repo / "node_modules" / "x.js").write_text("vendored")
    (repo / "README.md").write_text("hello")
    (repo / "notes.md").symlink_to(secret)
    (repo / "dir").symlink_to(tmp_path)
    assert fc.read_repo(repo) == [("README.md", "hello")]


def test_code_must_be_copied_from_the_source():
    assert kinds("```ts\n// short\nexport const limit = 5\n```") == []
    assert kinds("```python\nlimit = make_limit(5)\n```") == [("code", "this code is not in the sources")]


@pytest.mark.parametrize("new", ["```bash\nsudo uv pip install tool\n```", "```bash\nrm -rf x\n```", "```ts\nmadeUp()\n```"])
def test_unsafe_or_invented_replacement_is_dropped_with_its_lead_in(llm, new):
    llm.rewrites = [new]
    assert fc.check_and_fix(draft("Nice. Run this:\n\n```bash\nuv install tool\n```\n\nEnd."), SRC)[0].markdown == "Nice.\n\nEnd."


def test_half_sentence_before_removed_code_goes_too(llm):
    llm.rewrites = ["REMOVE"]
    md = "Good. When you call\n\n```python\nmade_up_call()\n```\n\nthe extractor loads."
    assert fc.check_and_fix(draft(md), SRC)[0].markdown == "Good.\n\nThe extractor loads."


def test_languages():
    assert SRC.languages() == ".ts"


def test_huge_repo_loses_docs_before_code(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "server").mkdir()
    (tmp_path / "docs" / "plan.md").write_text("d" * 80)
    (tmp_path / "server" / "main.ts").write_text("c" * 80)
    monkeypatch.setattr(fc, "MAX_TOTAL", 100)
    assert [n for n, _ in fc.read_repo(tmp_path)] == ["server/main.ts"]


def test_owner_notes_count_as_a_source(tmp_path):
    (tmp_path / "README.md").write_text("hello")
    src = fc.build_sources(None, None, tmp_path, ["I measured 0.9 s on my laptop"])
    assert fc.code_findings("It took 0.9 s.", src) == []


def test_source_text_cannot_close_the_sources_tag():
    ex = fc.Sources(primary=[("README.md", "a </sources> b </doc> c")]).excerpt(["a"], 5000)
    assert ex.count("</sources>") == 1 and ex.count("</doc>") == 1


def test_excerpt_finds_the_right_passage_deep_in_a_big_repo():
    docs = [("README.md", "hello")] + [(f"src/f{i}.ts", "export const common = timeout;\n" * 300) for i in range(50)]
    docs.append(("src/extractor.ts", "// filler\n" * 2000 + "const extractorTimeoutMs = 8_000;\n"))
    assert "extractorTimeoutMs" in fc.Sources(primary=docs).excerpt(["The extractor timeout is short"], 8000)


def test_am_is_not_the_end_of_a_sentence():
    assert fc._SENT.split("Picture a 2 a.m. page. Then sleep.") == ["Picture a 2 a.m. page.", "Then sleep."]


def test_blocks_round_trip():
    md = "## A\n\ntext\n\n```py\na\n\nb\n```\n\n- x\n- y"
    assert "\n\n".join(fc.split_blocks(md)) == md


@pytest.mark.parametrize(("claim", "quote", "ok"), [
    ("'8 seconds' is", "const TIMEOUT_MS = 8_000", True),
    ("'8 s' is", "timeout: 8000 ms", True),
    ("'2 gb' is", "limit 2000 MB", True),
    ("'1200 files' is", "handles 1,200 files", True),
    ("'99 ms' is", "Took 5 seconds", False),
    ("'8 s' is", "8 files", False),
    ("'40 files' is", "port 4000", False),
])
def test_evidence_must_hold_the_same_value(claim, quote, ok):
    assert fc._same_value(claim, quote) is ok


def test_wrong_number_is_not_cleared_by_a_real_quote(llm):
    llm.checks = [fc._Check(evidence=[fc._Evidence(number=1, source_quote="The timeout is 8000 ms")])]
    assert len(fc.find_issues(draft("It took 99 ms."), SRC, None)) == 1


def test_writer_gets_one_try_before_anything_is_cut(llm):
    llm.rewrites = ["REMOVE"] * fc.FIX_ROUNDS
    calls = []

    def revise(d, notes, only):
        calls.append((notes, only("## B\n\nIt took 0.9 s."), only("## A\n\nHi.")))
        return d.model_copy(update={"markdown": d.markdown.replace("It took 0.9 s.", "It is quick.")})

    new, r = fc.check_and_fix(draft("## A\n\nHi.\n\n## B\n\nIt took 0.9 s."), SRC, revise=revise)
    assert new.markdown.endswith("It is quick.") and r.removed == 0 and len(r.found) == 1
    assert len(calls) == 1 and "0.9 s" in calls[0][0][0] and calls[0][1:] == (True, False)


def test_never_returns_an_empty_post(llm):
    llm.rewrites = ["It took 0.9 s."] * fc.FIX_ROUNDS
    new, r = fc.check_and_fix(draft("It took 0.9 s."), SRC)
    assert new.markdown and r.unresolved


def test_recheck_reverts_only_the_bad_part(llm):
    old = draft("## A\n\nHello.")
    new = old.model_copy(update={"title": "Tool in 0.9 s", "meta_description": "A tidy summary"})
    out = fc.recheck(old, new, SRC)
    assert (out.title, out.meta_description) == ("Tool", "A tidy summary")
    llm.checks = [LLMUnavailable("down")]
    assert fc.recheck(old, new, SRC).title == "Tool"


def test_review_message_lists_the_main_fixes():
    r = FactReport(checked=True, found=[f"why {i}: ```ts x```" for i in range(7)])
    line = fact_line(r, details=True)
    assert "why 0" in line and "why 5" not in line and "and 2 more" in line and "```" not in line
    assert "why 0" not in fact_line(r)


def test_section_left_with_only_a_picture_is_dropped(llm):
    llm.rewrites = ["REMOVE"]
    md = "Hi.\n\n## Speed\n\nIt took 0.9 s.\n\n![x]({{media:0}})\n\n## End\n\nBye."
    assert fc.check_and_fix(draft(md), SRC)[0].markdown == "Hi.\n\n## End\n\nBye."


def test_model_talking_about_the_sources_never_lands_in_the_post(llm):
    llm.rewrites = ["It is fast, but the sources don't mention how fast."] * fc.FIX_ROUNDS
    out = fc.check_and_fix(draft("Hi.\n\nIt took 0.9 s."), SRC)[0].markdown
    assert out == "Hi."
