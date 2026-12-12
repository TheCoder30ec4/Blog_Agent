# Blog Agent

Turns one of your GitHub repos into a published blog post, with you approving every step that matters over WhatsApp.

Pipeline: pick a repo, analyse it with PocketFlow, research and plan with deep agents, write, self-critique (max 3 rounds), add diagrams and media, SEO-fix, save a draft on your website, send you a preview, and publish only after you reply `approve`. Every post ends with a `## Links & Resources` footer (repo, issues, contributing guide, GitHub profile, related projects, your website). Then it cross-posts to Dev.to and Hashnode with a canonical URL pointing at your site.

## Architecture

```mermaid
flowchart TD
    A[select_repo] -->|no hint| B{{choose_repo: interrupt, 1/2/3}}
    A -->|repo hint| C
    B --> C[pocketflow]
    C --> D[research] --> E[planning] --> F[writing]
    F --> G[critic]
    G -->|not approved, rounds < 3| F
    G --> H[media] --> I[seo] --> J[review_prepare: site draft + preview]
    J --> K{{human_review: interrupt}}
    K -->|changes: ...| F
    K -->|stop| Z((END))
    K -->|approve| L[publish: site, sitemap, Dev.to, Hashnode]
    L --> Z
```

State is checkpointed in SQLite (`runs/checkpoints.sqlite`), so a run survives restarts and can be resumed by thread id. Any LLM outage (qwen3.5:4b then gemma4:e2b both down) ends the run cleanly with a WhatsApp notice.

## Setup

```bash
uv sync
brew install libmagic          # needed by neonize (WhatsApp)
cp .env.example .env           # then fill in the keys
```

Environment (see `.env.example`): `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_FALLBACK_MODEL`, `CF_ACCESS_CLIENT_ID/SECRET`, `GITHUB_TOKEN`, `WEBSITE_MCP_URL`, `WEBSITE_MCP_API_TOKEN`, `SITE_BASE_URL`, `WHATSAPP_OWNER_NUMBER` (digits with country code), `DEVTO_API_KEY`, `HASHNODE_TOKEN`, `HASHNODE_PUBLICATION_ID`, `GIPHY_API_KEY`, `IMGFLIP_USER/PASS`. Cross-posting and media sources are skipped when their keys are missing.

Optional: `GITHUB_OWNER` (whose repos to rank; defaults to the token's own login) and `BLOG_AGENT_REPO_TIMEOUT_S` (repo choice timeout, default 1800).

The GitHub token needs the `gist` scope (secret gist previews) plus read access to your repos.

## Usage

```bash
uv run python main.py whatsapp-login           # scan the QR once, sends a test message
uv run python main.py run                      # rank repos, ask you to pick, run to completion
uv run python main.py run --repo https://github.com/you/project
uv run python main.py run --dry-run            # console I/O, never publishes
uv run python main.py serve                    # long-running: WhatsApp "new" / "start" / "status"
uv run python main.py resume THREAD "approve"  # continue a paused thread
uv run pytest -q -m 'not live'                 # offline tests
```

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
- Secrets come from env/`.env` only and are never printed.

## Recommended platforms

Publish on your own site first, then cross-post to **Dev.to** and **Hashnode** with the canonical URL set to `https://ch-varun.xyz/blog/<slug>`. Both are developer audiences with free APIs, built-in discovery and tags, and both honour `canonical_url`, so search engines credit your domain while you still get their reach. Medium and LinkedIn have no usable publishing API for this, so they are left out.
