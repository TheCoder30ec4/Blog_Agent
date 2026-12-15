# Blog Agent

Turns one of your GitHub repos into a published blog post, with you approving every step that matters over WhatsApp.

Pipeline: pick a repo (or give a link or topic, see below), analyse it with PocketFlow, research and plan with deep agents, write, self-critique with a reflection loop (max 3 rounds), fact-check against the real source files, add diagrams and media, SEO-fix, save a draft on your website, send you a preview, and publish only after you reply `approve`. Every post ends with a `## Links & Resources` footer (repo, issues, contributing guide, GitHub profile, related projects, your website). Then it cross-posts to Dev.to and Hashnode with a canonical URL pointing at your site.

## Architecture

```mermaid
flowchart TD
    I[intake] -->|github repo url or nothing| A[select_repo]
    I -->|other link or free text| W[web_research: DuckDuckGo + fetch, then topic brief]
    A -->|no hint| B{{choose_repo: interrupt, 1/2/3}}
    A -->|repo hint| C
    B --> C[pocketflow]
    C --> D[research] --> E[planning]
    W --> E
    E --> F[writing] --> G[critic] --> R[reflect]
    R -->|route: research, rounds < 3| D
    R -->|route: research, topic path: pages reused| W
    R -->|route: planning| E
    R -->|route: writing| F
    R -->|accept, or 3 rounds done| FC[fact_check] --> H[media]
    H --> S[seo]
    S -->|no images, first time| H
    S --> J[review_prepare: site draft + preview]
    J --> K{{human_review: interrupt}}
    K -->|changes: ...| F
    K -->|stop| Z((END))
    K -->|approve| L[publish: site, sitemap, Dev.to, Hashnode]
    L --> Z
```

The agents use personas (researcher, writer, critic). After the critic, the critic re-reads its own critique against the draft and the sources (`reflect`) and picks where to loop back: more research, a new plan, a rewrite, or accept. At most 3 reflection rounds; then the run goes on with the best-scoring draft, not always the last one. The writer gets each problem together with the critic's suggested fix and edits the sections it concerns; the rest stays word for word. Only a new plan, new research or your own `changes:` writes the post again.

State is checkpointed in SQLite (`runs/checkpoints.sqlite`), so a run survives restarts and can be resumed by thread id. Any LLM outage (primary and fallback models both down) ends the run cleanly with a WhatsApp notice.

## Setup

```bash
uv sync
brew install libmagic          # needed by neonize (WhatsApp)
cp .env.example .env           # then fill in the keys
```

LLM provider: `LLM_PROVIDER=GROQ` uses Groq with `GROQ_API_KEY` (`openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b`; override with `GROQ_MODEL` / `GROQ_FALLBACK_MODEL`). `LLM_PROVIDER=GATEWAY` (default) uses the self-hosted gateway with the `LLM_*` and `CF_ACCESS_*` keys. PocketFlow follows the same setting.

Environment (see `.env.example`): `LLM_PROVIDER`, `GROQ_API_KEY`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_FALLBACK_MODEL`, `CF_ACCESS_CLIENT_ID/SECRET`, `GITHUB_TOKEN`, `WEBSITE_MCP_URL`, `WEBSITE_MCP_API_TOKEN`, `SITE_BASE_URL`, `WHATSAPP_OWNER_NUMBER` (digits with country code), `DEVTO_API_KEY`, `HASHNODE_TOKEN`, `HASHNODE_PUBLICATION_ID`, `GIPHY_API_KEY`, `IMGFLIP_USER/PASS`. Cross-posting and media sources are skipped when their keys are missing.

Optional: `GITHUB_OWNER` (whose repos to rank; defaults to the token's own login) and `BLOG_AGENT_REPO_TIMEOUT_S` (repo choice timeout, default 1800).

The GitHub token needs the `gist` scope (secret gist previews) plus read access to your repos.

## Usage

```bash
uv run python main.py whatsapp-login           # scan the QR once, sends a test message
uv run python main.py run                      # rank repos, ask you to pick, run to completion
uv run python main.py run --repo https://github.com/you/project
uv run python main.py run --dry-run            # console I/O, never publishes
uv run python main.py run --topic "async rust patterns"   # topic mode: free text, or any non-GitHub link
uv run python main.py serve                    # long-running: WhatsApp "new <link or topic>" / "redo-media <thread>" / "status"
uv run python main.py redo-media THREAD        # rebuild media of a published post
uv run python main.py resume THREAD "approve"  # continue a paused thread
uv run pytest -q -m 'not live'                 # offline tests
```

## WhatsApp commands and dashboard

Send these from the owner number (`serve` mode):

- `new <github url | link | topic>`: full run (blog, LinkedIn, X), ends with your approval.
- `post <github url | link | topic>`: LinkedIn and X only.
- `post my work`: post about your recent work.
- `approve`, `changes: <what to change>`, `stop`: answer a preview. Per network: `approve x`, `skip linkedin`, `changes x: shorter`. Nothing is posted before you approve that exact text.
- `retry x` or `retry linkedin`: retry a failed social post.
- `redo-media <thread>`, `status`, `1`, `2`, `3` (repo choice).

The dashboard (same process, port `DASHBOARD_PORT`, default 8080) has chat, runs, posts, logs, browser and health tabs. It needs `DASHBOARD_PASSWORD` (16+ characters). The Health tab shows the WhatsApp QR code.

## Deploy

Docker: `compose.yaml` builds one service with a `/data` volume. Coolify deploys it from the public repo with the Docker Compose build pack. Step by step, with every variable: [docs/COOLIFY.md](docs/COOLIFY.md).

## Topic mode

Send `new <link or topic>` on WhatsApp (or `run --topic ...`):

- `new https://github.com/owner/repo` runs the repo path (PocketFlow).
- `new https://example.com/article` or `new async rust patterns` runs the topic path: no PocketFlow, no repo. The agent searches DuckDuckGo (HTML endpoint, no API key, best effort and rate limited) or fetches the link plus pages it links to (SSRF-guarded fetch, X/Twitter links via fxtwitter), writes only from those pages, and ends the post with a Sources footer.
- `new` alone ranks your repos as before.

## Fact check

PocketFlow chapters are AI-written, so the writer also gets passages from the cloned repo, and the finished draft is checked against the repo files (or the fetched pages for links and topics):

1. Plain code looks up every number with a unit, shell command and import in the sources. Code snippets must be copied from them.
2. The model lists other unsupported claims, including personal stories that never happened. It can only clear a number with a quote that really is in the sources.
3. Each unsupported claim is rewritten from the sources (2 rounds). If some remain, the writer gets one try to edit the sections that hold them. What is still unsupported after that is cut.
4. The SEO step may change the title, summary, headings or opening. Those are checked again, and an unsupported one goes back to the old text.

The review message lists the main fixes, and names a title or heading you should verify yourself. Your own `changes:` feedback counts as a source, so "say I measured 0.9 s" is kept. If the LLM is down, the message says that the check could not finish. The check lowers the risk of invented facts; it does not remove it, so still read the draft.

## Media and redo-media

The media step searches photos (Openverse), GIFs (GIPHY) and memes (Imgflip). If the writer left no `{{media:N}}` placeholders, one photo, one GIF and one meme are inserted under spread-out H2 headings. If SEO finds no images the run goes back to media once. The cover (`hero_image`) is the first photo, else the first GIF.

`redo-media <thread>` (WhatsApp or `main.py redo-media THREAD`) takes the published draft of that thread, strips images on hosts the site blocks, rebuilds media and diagrams, bumps the draft version and sends a preview. Only after you reply `approve` to that version are the site (update in place, stays published) and the Dev.to article updated. `changes` re-rolls the media, `stop` leaves the live post untouched.

Site CSP: blog images may only come from `mermaid.ink`, `api.openverse.org`, `media*.giphy.com` and `i.imgflip.com`.

## WhatsApp flow

1. Bot sends the top 3 repos with reasons. Reply `1`, `2` or `3` (no answer in 30 min picks #1).
2. Status lines follow each stage ("Researching...", "Draft v2 ready...").
3. Bot sends the preview link, SEO score and critic score. Reply:
   - `approve` publish
   - `changes: <what to change>` rewrite with your feedback, new preview
   - `stop` end the run, nothing published
4. After publishing you get the site, Dev.to and Hashnode links.

Only the owner number is listened to; messages from anyone else are ignored.

## Safety model

- The website client is allowlisted (list/get/create/update draft, settings, sitemap). `publish_blog` is reachable only through `publish_approved(blog_id, ReviewDecision)`, which raises unless the decision is `approve`. Drafts are always saved unpublished.
- The graph routes to `publish` only from an `approve` decision, and the publish node re-checks it.
- Approval is bound to the draft version you were shown ("approved draft vN"). Messages queued before a question are discarded ("Ignored N earlier message(s)"), so a stale `approve` can never publish a draft you did not see; publish refuses if the approved version differs from the current draft.
- Dry-run never publishes. Cross-post failures are logged and reported, and never block the site publish.
- Secrets come from env/`.env` only and are never printed; logs redact `api_key=`/`key=` query params and `Bearer` tokens, and httpx/httpcore log at WARNING. The WhatsApp client is closed when a run ends, also after a failure.

## Recommended platforms

Publish on your own site first, then cross-post to **Dev.to** and **Hashnode** with the canonical URL set to `https://ch-varun.xyz/blog/<slug>`. Both are developer audiences with free APIs, built-in discovery and tags, and both honour `canonical_url`, so search engines credit your domain while you still get their reach. Medium and LinkedIn have no usable publishing API for this, so they are left out.

## Length gate, media and exit (M15)

- When reflection hands over to media (accepted or round cap hit) and the draft reads over 3 min, `shorten_to(..., 560 words)` trims it first; the version bumps only if the text changed. A failed trim keeps the draft.
- The writing status ("Draft vN written ... critic reviewing next") is not the review message; only "Draft vN ready for review" asks for your reply.
- Media: an image URL appears once in the body and never repeats the hero.
- `run` and `redo-media` close WhatsApp with a 10 s timeout and force-exit if close hangs; `serve` keeps running.
