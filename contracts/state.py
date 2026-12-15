"""Shared pydantic models and the LangGraph state for the blog pipeline."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Network = Literal["blog", "linkedin", "x"]

__all__ = [
    "BlogState",
    "BrowserResult",
    "FeedbackRoute",
    "Network",
    "SimReport",
    "SocialPost",
    "SocialResult",
    "StyleChoice",
    "Chapter",
    "Critique",
    "Draft",
    "EngagementReport",
    "BestDraft",
    "FactIssue",
    "FactReport",
    "MediaItem",
    "Outline",
    "PocketFlowResult",
    "PublishResult",
    "Reflection",
    "RepoCandidate",
    "ResearchBrief",
    "ReviewDecision",
    "Section",
    "SearchResult",
    "SeoCheck",
    "SeoReport",
    "Source",
    "TopicIdea",
    "WebPage",
    "WebResearch",
]


class RepoCandidate(BaseModel):
    name: str
    full_name: str
    url: str
    description: str = ""
    stars: int = 0
    forks: int = 0
    pushed_at: str = ""
    language: str = ""
    open_issues: int = 0
    good_first_issues: int = 0
    help_wanted_issues: int = 0
    has_contributing: bool = False
    has_license: bool = False
    readme_chars: int = 0
    score: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class Chapter(BaseModel):
    index: int
    title: str
    path: str
    content: str
    mermaid: list[str] = Field(default_factory=list)


class PocketFlowResult(BaseModel):
    project: str
    output_dir: str
    index_md: str
    chapters: list[Chapter] = Field(default_factory=list)
    diagram_urls: list[str] = Field(default_factory=list)


class TopicIdea(BaseModel):
    title: str
    concept: str
    references: list[str] = Field(default_factory=list)
    why: str = ""
    angle: str = ""


class ResearchBrief(BaseModel):
    ideas: list[TopicIdea]
    chosen: TopicIdea
    key_facts: list[str] = Field(default_factory=list)


class Section(BaseModel):
    heading: str
    points: list[str] = Field(default_factory=list)
    needs_code: bool = False
    needs_diagram: bool = False
    needs_media: bool = False
    tone: Literal["funny", "serious", "reflective", "hands-on"] = "serious"


class Outline(BaseModel):
    title: str
    slug: str
    keyword: str
    secondary_keywords: list[str] = Field(default_factory=list)
    audience: str = ""
    sections: list[Section]
    target_words: int = 550  # 2-3 minute read (450-650)
    media_queries: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    title: str
    slug: str
    markdown: str
    meta_description: str = ""
    tags: list[str] = Field(default_factory=list)
    version: int = 1
    hero_image: str = ""  # post cover; set by media node; https URL on CSP hosts
    cover_style: str = ""  # StyleChoice.cover_style the cover was made with


class Critique(BaseModel):
    score: int = Field(ge=0, le=10)
    approved: bool
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class MediaItem(BaseModel):
    kind: Literal["photo", "gif", "meme", "diagram"]
    url: str
    alt: str = ""
    credit: str = ""
    license: str = ""
    source: str = ""
    placement_hint: str = ""
    template: str = ""  # meme template name, for variety tracking


class SeoCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class SeoReport(BaseModel):
    score: int = Field(ge=0, le=100)
    checks: list[SeoCheck] = Field(default_factory=list)
    title: str = ""
    meta_description: str = ""
    slug: str = ""
    keywords: list[str] = Field(default_factory=list)
    fixes_applied: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    action: Literal["approve", "changes", "stop"]
    feedback: str = ""


class PublishResult(BaseModel):
    site_id: str
    site_url: str
    devto_url: str | None = None
    hashnode_url: str | None = None
    sitemap_refreshed: bool = False


class Source(BaseModel):
    kind: Literal["repo", "topic"]
    url: str = ""
    text: str = ""


class SearchResult(BaseModel):
    url: str
    title: str = ""
    snippet: str = ""


class WebPage(BaseModel):
    url: str
    title: str = ""
    text: str = ""
    kind: Literal["doc", "post", "readme", "article"] = "article"


class WebResearch(BaseModel):
    query: str
    pages: list[WebPage] = Field(default_factory=list)
    search_results: list[SearchResult] = Field(default_factory=list)


class EngagementReport(BaseModel):
    """Impatient-reader score. reading_minutes / ai_tells are deterministic (agents/tools/readability.py)."""

    hook: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    skimmability: int = Field(ge=0, le=10)
    voice: int = Field(ge=0, le=10)
    overall: int = Field(ge=0, le=10)
    reading_minutes: float = 0.0
    ai_tells: list[str] = Field(default_factory=list)
    fixes: list[str] = Field(default_factory=list)
    engaging: bool = False  # overall >= 7 and reading_minutes <= 3 and len(ai_tells) <= 2


class BestDraft(BaseModel):
    """The best-scoring draft of this round, with the scores that belong to it."""

    draft: Draft
    critique: Critique
    engagement: EngagementReport

    @property
    def points(self) -> tuple[int, int]:
        return (self.critique.score + self.engagement.overall, self.critique.score)


class FactIssue(BaseModel):
    quote: str  # exact words from the draft
    why: str = ""
    kind: Literal["number", "command", "code", "personal", "fact"] = "fact"


class FactReport(BaseModel):
    checked: bool = False  # False: the model was unavailable, only plain-code checks ran
    has_sources: bool = True  # real repo files or fetched pages, not just AI-written chapters
    found: list[str] = Field(default_factory=list)  # unsupported claims in the draft as it came in
    removed: int = 0  # claims cut because rewriting did not fix them
    unresolved: list[str] = Field(default_factory=list)  # title/heading claims the owner must verify


class Reflection(BaseModel):
    critique_valid: bool
    kept_issues: list[str] = Field(default_factory=list)
    dropped_issues: list[str] = Field(default_factory=list)
    new_issues: list[str] = Field(default_factory=list)
    route: Literal["research", "planning", "writing", "accept"]
    rationale: str = ""


class SocialPost(BaseModel):
    network: Literal["linkedin", "x"]
    text: str
    version: int = 1
    link: str = ""


class SimReport(BaseModel):
    """MiroFish audience simulation result for one network."""

    network: Network
    status: Literal["done", "failed", "off"] = "off"
    score: int | None = Field(default=None, ge=0, le=100)
    passed: bool | None = None
    agents: int = 0
    rounds: int = 0
    likes: int = 0
    dislikes: int = 0
    reposts: int = 0
    comments: int = 0
    engaged: int = 0
    reactions: list[str] = Field(default_factory=list)
    note: str = ""


class BrowserResult(BaseModel):
    task_id: str = ""
    status: Literal["done", "blocked", "stopped", "failed", "timeout", "unavailable"]
    summary: str = ""
    data: dict | list | None = None
    missing: list[str] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    reason: str = ""
    error: str = ""
    cost_usd: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "done"


class FeedbackRoute(BaseModel):
    target: Literal["text", "media", "topic", "text_and_media"]
    media_request: str = ""
    topic: str = ""


class StyleChoice(BaseModel):
    format: str
    opening: str
    cover_style: str


class SocialResult(BaseModel):
    network: Literal["linkedin", "x"]
    status: Literal["posted", "unconfirmed", "failed", "skipped"]
    url: str = ""
    note: str = ""


class BlogState(TypedDict, total=False):
    thread_id: str
    repo_hint: str
    candidates: list[RepoCandidate]
    repo: RepoCandidate
    pocketflow: PocketFlowResult
    research: ResearchBrief
    outline: Outline
    draft: Draft
    critique: Critique
    critic_rounds: int
    media: list[MediaItem]
    seo: SeoReport
    preview_url: str
    site_draft_id: str
    review: ReviewDecision
    publish: PublishResult
    errors: list[str]
    status: str
    source: Source
    web_research: WebResearch
    reflection: Reflection
    reflection_rounds: int
    best: BestDraft | None
    fact_check: FactReport | None
    owner_notes: list[str]  # review feedback: the owner's own words count as a source
    feedback_route: FeedbackRoute | None
    media_shown: list[str]
    media_attempt: int
    style: StyleChoice | None
    social: list[SocialPost]
    sims: list[SimReport]
    networks: list[str]
    social_results: list[SocialResult]
