# Interfaces (binding for every module)

Models live in `contracts/state.py` (`from contracts import RepoCandidate, Draft, ...`).
All functions are synchronous. Python 3.12. Never log or return secrets.

## Core (agents/utils, owned by core)

```python
# agents/utils/settings.py
get_settings() -> Settings            # cached; frozen dataclass; repr() hides secrets
# env: BLOG_AGENT_ENV=<path to .env> else ./.env else repo-root .env; process env overrides file

# agents/utils/call_llm.py
ALLOWED_MODELS = {"GATEWAY": {"qwen3.5:4b", "gemma4:e2b"}, "GROQ": {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}}  # by LLM_PROVIDER
class LLMUnavailable(Exception): ...
get_model(role: str = "default", *, session_id: str | None = None, model: str | None = None) -> BaseChatModel
    # FallbackChatModel: primary -> fallback per call. bind_tools works, usable in create_deep_agent.
complete(prompt: str, *, session_id: str | None = None, system: str | None = None) -> str
invoke_json(messages_or_prompt: str | list[BaseMessage], schema: type[BaseModel], *, session_id: str | None = None) -> BaseModel
report_feedback(message, *, request_id=None, kind="bad_answer", severity="medium", session_id=None) -> bool

# agents/utils/guards.py
safe_deep_agent(*, model, tools, system_prompt, subagents=None, skills=None, response_format=None, name=None, **kw)
    # ALWAYS use this instead of create_deep_agent. State (virtual) filesystem only; `execute` & real-disk tools hidden+refused.
BLOCKED_TOOLS: frozenset[str]
```
`session_id` is the blog `thread_id` (sent as `X-Session-Id`, names `runs/<session_id>/llm.jsonl`).

## Tools

```python
# agents/tools/github_tool.py
rank_repos(owner: str, token: str | None, exclude_names: set[str] = frozenset(), top_n: int = 3) -> list[RepoCandidate]

# agents/tools/pocketflow_tool.py
run_pocketflow(repo_url: str, out_dir: Path, *, max_abstractions: int = 6, language: str = "english", timeout: int = 3600) -> PocketFlowResult
load_pocketflow_output(dir: Path) -> PocketFlowResult
mermaid_to_url(src: str) -> str

# agents/tools/media_tool.py
find_media(queries: list[str], *, kinds: tuple[str, ...] = ("photo", "meme", "gif"), per_kind: int = 2) -> list[MediaItem]

# agents/tools/website_mcp.py
class ToolNotAllowed(Exception): ...
class WebsiteClient:
    def __init__(self, url: str, token: str, transport=None): ...
        # transport: callable (tool_name: str, args: dict) -> dict, for tests (tests.conftest.FakeMCP.transport)
    def call_tool(self, name: str, args: dict) -> dict      # enforces allowlist, else ToolNotAllowed
    def list_blogs(self) -> list[dict]
    def get_blog(self, id_or_slug: str) -> dict
    def create_blog_draft(self, draft: Draft, seo: SeoReport) -> str           # returns blog id; status stays draft
    def update_blog_draft(self, blog_id: str, draft: Draft, seo: SeoReport) -> None
    def get_settings(self) -> dict
    def get_sitemap(self) -> list[str]
    def refresh_sitemap(self) -> dict
    def publish_approved(self, blog_id: str, decision: ReviewDecision) -> str   # returns public URL; raises unless decision.action == "approve"

# agents/tools/crosspost_tool.py
# Draft.hero_image = the post cover (default ""); set by the media node; must be an https URL on the CSP hosts
# (mermaid.ink, api.openverse.org, media.giphy.com, media<N>.giphy.com, i.imgflip.com). Sent as blog `image` and Dev.to `main_image` when non-empty.
post_devto(draft: Draft, canonical_url: str, *, api_key: str | None, published: bool = True) -> str | None
post_hashnode(draft: Draft, canonical_url: str, *, token: str | None, publication_id: str | None) -> str | None
    # None = skipped (missing creds) or failed; never raises on network errors

# agents/tools/preview_tool.py
create_preview(draft: Draft, seo: SeoReport, media: list[MediaItem], thread_id: str, *, token: str | None) -> str
    # secret gist URL, or file:// path fallback

# agents/tools/seo_tool.py
audit(draft: Draft, keyword: str, *, site_base_url: str) -> SeoReport

# agents/tools/whatsapp_tool.py
@dataclass
class Reply:
    action: Literal["approve", "changes", "choose", "status", "stop", "unknown"]
    text: str
    choice: int | None
parse_reply(text: str) -> Reply
class Channel(Protocol):
    def send_text(self, text: str) -> None
    def send_document(self, path: Path, caption: str) -> None
    def wait_for_reply(self, timeout_s: float) -> Reply | None
class NullChannel:            # records `.sent`, scripted replies
class WhatsAppChannel:        # WhatsAppChannel(owner_number: str, session_path: Path); .login() shows QR; plus Channel methods
```

## Agents

```python
# agents/research_agent.py
run_research(pf: PocketFlowResult, repo: RepoCandidate, *, session_id: str) -> ResearchBrief
# agents/planning_agent.py
run_planning(brief: ResearchBrief, pf: PocketFlowResult, *, session_id: str) -> Outline
# agents/writing_agent.py
run_writing(outline: Outline, pf: PocketFlowResult, *, media: list[MediaItem] | None = None,
            feedback: str | None = None, previous: Draft | None = None, session_id: str) -> Draft
# agents/critic_agent.py
run_critic(draft: Draft, outline: Outline, *, session_id: str) -> Critique
run_seo_optimize(draft: Draft, report: SeoReport, outline: Outline, *, session_id: str) -> Draft
```

## Graph nodes (nodes/*)

Each: `def <name>_node(state: BlogState, config) -> dict` returning a PARTIAL state update
(only changed keys). Never mutate `state`. Append failures to `errors`; set `status`.

## Test fixtures (tests/conftest.py)

- `fake_llm`: `.say(*responses)` scripts `complete`/`invoke_json`/`get_model` (patched in call_llm and already-imported agents/nodes modules; import the functions at module level BEFORE the fixture runs, or call `call_llm.complete` via the module).
- `fake_mcp`: `.transport` -> pass as `WebsiteClient(..., transport=fake_mcp.transport)`; `.responses[tool_name]` canned dict/callable; `.calls`/`.names` recorded.
- `null_channel`: records `.sent`, scripted `.replies`.
- `@pytest.mark.live` tests are skipped unless `-m live`; they use the real env (`BLOG_AGENT_ENV`).
- Non-live tests get a hermetic env (fake gateway, no real secrets) automatically.

## M2 additions

```python
# agents/tools/web_research_tool.py
search(q: str, n: int = 5) -> list[SearchResult]
fetch(url: str) -> WebPage          # raises UnsafeURLError(ValueError) on SSRF: non-http(s), private/loopback/
                                    # link-local/multicast/reserved IPs (also after redirects), >2 MB, >20 s
research_topic(source: Source) -> WebResearch
# agents/tools/media_tool.py
keywords(q: str) -> list[str]
# agents/tools/crosspost_tool.py
update_devto(article: str, draft: Draft, canonical_url: str, api_key: str | None) -> str | None
    # article = id or dev.to URL; PUT /api/articles/{id}
# agents/research_agent.py
research_topic(web: WebResearch, session_id: str | None = None) -> ResearchBrief
    # grounded only in fetched pages; references = page URLs
# agents/critic_agent.py
reflect(draft: Draft, critique: Critique, sources: list[str], session_id: str | None = None,
        engagement: EngagementReport | None = None) -> Reflection
    # engagement.engaging False -> never route "accept"; route "writing" with engagement.fixes as new_issues
# agents/engagement_agent.py
score(draft: Draft, session_id: str | None = None) -> EngagementReport
    # "impatient reader" persona; hook/clarity/skimmability/voice/overall 0-10 from the model;
    # reading_minutes (200 wpm, code+images excluded) and ai_tells come from agents/tools/readability.py
    # and override the model; engaging = overall >= 7 and reading_minutes <= 3 and len(ai_tells) <= 2
```

Posts are a 2-3 minute read: planner emits max 4 sections (intro and wrap-up included) and
`Outline.target_words` 450-650 (default 550); writer splits it into per-section word budgets.

New state keys: `source`, `web_research`, `reflection`, `reflection_rounds`. `Section.tone` defaults to "serious".

Note: blog images may only use hosts mermaid.ink, api.openverse.org, media*.giphy.com, i.imgflip.com (site CSP).

# agents/fact_check.py
build_sources(pf: PocketFlowResult | None, web: WebResearch | None, repo_dir: Path | None, owner_notes: list[str] | None = None) -> Sources
Sources.excerpt(parts: list[str], budget: int) -> str   # best passages for each part
check_and_fix(draft: Draft, src: Sources, *, session_id: str | None = None, revise=None) -> tuple[Draft, FactReport]   # revise: the writer's one try before cutting
recheck(before: Draft, after: Draft, src: Sources, *, session_id: str | None = None) -> Draft   # after SEO; reverts unsupported parts

`run_planning` and `run_writing` also take `sources: Sources | None` (real repo files); `run_writing` takes `repo_url: str`. New state keys: `fact_check`, `best`, `owner_notes`.

`revise(draft, notes: list[str], *, sources=None, only=None, session_id) -> Draft` in agents/writing_agent.py edits a draft section by section.

## MarketMe modules

New models in `contracts/state.py`: `Network`, `SocialPost`, `SocialResult`, `SimReport`, `BrowserResult`, `FeedbackRoute`, `StyleChoice`; `MediaItem.template`, `Draft.cover_style`; BlogState keys `feedback_route`, `media_shown`, `media_attempt`, `style`, `social`, `sims`, `networks`, `social_results`. All new fields are defaulted, so old checkpoints load.

```python
# agents/utils/store.py  (SQLite WAL at <BLOG_AGENT_RUNS_DIR or ./runs>/agent.sqlite; thread-safe; every text/JSON is redact()ed first)
get_store() -> Store                 # cached singleton; reset_store() closes it (tests)
Store(path=None); close()
add_event(text, *, run_id="", kind="log", level="info", stage="", data=None) -> int
events(after_id=0, run_id=None, kind=None, level=None, limit=200, newest=False) -> list[dict]   # ascending id; newest=True = latest `limit` rows, still ascending
add_message(text, *, direction: "in"|"out", via: "whatsapp"|"dashboard"|"agent", run_id="", document="", delivered=True) -> int
messages(after_id=0, limit=200, newest=False) -> list[dict]
upsert_run(run_id, *, title=None, source=None, status=None, stage=None); runs(limit=50); run(run_id) -> dict|None
save_post(run_id, network, *, version, text, status, title="", image="", url="", preview_url="", sim=None)   # upsert by (run_id, network)
posts(run_id=None, status=None, limit=100); get_post(run_id, network) -> dict|None
claim_publish(run_id, network, version) -> bool    # True exactly once per (run_id, network) until release_publish(run_id, network)
publish_claim(run_id, network) -> dict|None
use_media(run_id, key, kind, template=""); recent_media(posts=10, exclude_run=None) -> list[dict]   # {run_id,key,kind,template} of the last N distinct runs, newest first
use_style(run_id, style); recent_styles(posts=5, exclude_run=None) -> list[StyleChoice]   # newest first, latest style per run
add_browser_task(run_id, purpose, url, goal) -> int; finish_browser_task(id, result: BrowserResult); browser_tasks(limit=50)
add_sim(run_id, report: SimReport); sims(run_id=None, limit=50); prune(days=90) -> int   # events only

# agents/utils/redact.py
redact(text) -> str    # secret setting values (len>=6, incl. owner WhatsApp number), api_key=/key= values, Bearer and jev_ tokens -> ***

# agents/utils/settings.py (new)
browser_mcp_url, browser_mcp_api_key*, browser_cf_access_client_id*/_secret*   # CF keys default to CF_ACCESS_*, copied before the Groq branch blanks them
research_sites (str) / research_hosts -> tuple[str, ...]; mirofish_url ("" = off); x_handle; linkedin_profile_url; app_name
dashboard_password*, dashboard_host, dashboard_public_url
# typed int properties (ValueError naming the env var on bad input): mirofish_bar 0-100, mirofish_agents, mirofish_rounds, mirofish_timeout_s, dashboard_port
# (* = secret)

# agents/tools/browser_tool.py
configured() -> bool
run_task(url, goal, *, allowed_hosts=(), max_steps=60, timeout_s=600, purpose="research"|"post"|"verify", run_id="") -> BrowserResult
    # never raises for task problems; recorded in the store; credentials sent only to the configured host
research(topic, *, sites=None, max_sites=4, run_id="") -> list[BrowserResult]   # read-only, at most 2 goal rewrites

# agents/tools/mirofish.py
simulate(text, *, network, background="", run_id="") -> SimReport   # never raises; status "off" when MIROFISH_URL is empty

# agents/tools/channel_hub.py
class StaleVersion(Exception): ...
class ChannelHub(whatsapp: Channel | None, store):   # implements Channel
    send_text(text); send_document(path, caption); wait_for_reply(timeout_s)
    submit(text, *, via="dashboard", run_id="", version=None) -> None   # raises StaleVersion if version != the post awaiting review
    whatsapp_state() -> {"state": "off|connecting|qr|connected|disconnected", "qr": str|None}
    # every message both ways is stored; dashboard messages are mirrored to WhatsApp

# dashboard/app.py
create_app(hub, store, settings) -> Starlette
# dashboard/server.py
start(hub, store, settings) -> handle with stop()

# agents/feedback.py
route_feedback(text, *, session_id) -> FeedbackRoute

# agents/variety.py
MEDIA_WINDOW = 10; STYLE_WINDOW = 5
pick_style(store, run_id) -> StyleChoice; style_prompt(style) -> str

# agents/social_agent.py
write_social(source, network, *, link, style, sources, feedback=None, session_id) -> SocialPost

# agents/tools/social_tool.py
publish_social(post, *, approved_version, run_id, store) -> SocialResult
    # refuses a version mismatch; uses claim_publish; an unclear result is "unconfirmed" and never retried
```

Review replies for the package: `approve` | `approve <network>` | `skip <network>` | `changes: <text>` | `changes <network>: <text>` | `stop`.
