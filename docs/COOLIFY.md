# Deploy MarketMe on Coolify

MarketMe runs as one Docker Compose app: the agent (`serve`) and its dashboard in one container, with state in one volume. Coolify builds it from the public repo. No secret is in the repo or the image; you enter them in Coolify.

## Steps

1. Stop the copy on your Mac first (`main.py serve` or `run`). Two copies would fight over one WhatsApp session. See "One copy only" below.
2. In Coolify, create a new resource: **Public repository**, paste the repo URL, branch `main`.
3. Build pack: **Docker Compose**. Compose file: `compose.yaml` (base directory `/`).
4. Open the `marketme` service. Set a domain such as `https://marketme.example.com` and port `8080`. Coolify's proxy issues HTTPS.
5. Fill in the variables from the table below. At least `DASHBOARD_PASSWORD` and `DASHBOARD_PUBLIC_URL` are needed to log in, plus your LLM keys.
6. Set `DASHBOARD_PUBLIC_URL` to the same `https://` domain. WhatsApp review links use it.
7. Deploy. Wait until the container shows **healthy**. The check calls `/healthz` on port 8080.
8. Open the dashboard, sign in with `DASHBOARD_PASSWORD`, then open the **Health** tab.
9. Scan the QR code shown there with WhatsApp (linked device). The bot sends a test message. Do this once; the session is kept in the volume.
10. Send `status` from your owner number to check the agent answers.

The volume `marketme_data` is mounted at `/data` and holds the SQLite store, the WhatsApp session, run files and logs. It survives redeploys.

## Variables

Set these in Coolify under the `marketme` service. Empty optional values are the same as unset.

| Name | Needed | What it is | Where it comes from |
| --- | --- | --- | --- |
| `DASHBOARD_PASSWORD` | needed | Dashboard login. 16 characters or more, else the dashboard stays off. | Make a random string (password manager). |
| `DASHBOARD_PUBLIC_URL` | needed | Public `https://` address of the dashboard, used in WhatsApp links. | Your Coolify domain for this app. |
| `DASHBOARD_PORT` | optional | Port inside the container. Keep `8080` unless you change the domain port too. | Default `8080`. |
| `LLM_PROVIDER` | optional | `GATEWAY` (default) or `GROQ`. | Your choice. |
| `GROQ_API_KEY` | needed if `GROQ` | Groq key. | Groq console. |
| `GROQ_MODEL` | optional | Primary Groq model. Default `openai/gpt-oss-120b`. | Groq model list. |
| `GROQ_FALLBACK_MODEL` | optional | Fallback Groq model. Default `openai/gpt-oss-20b`. | Groq model list. |
| `LLM_BASE_URL` | needed if `GATEWAY` | OpenAI-compatible gateway URL. | Your gateway. |
| `LLM_API_KEY` | needed if `GATEWAY` | Gateway key. | Your gateway. |
| `LLM_MODEL` | needed if `GATEWAY` | Primary model (`qwen3.5:4b` or `gemma4:e2b`). | Your gateway. |
| `LLM_FALLBACK_MODEL` | optional | Fallback model. | Your gateway. |
| `CF_ACCESS_CLIENT_ID` | optional | Cloudflare Access service token id for the gateway. | Cloudflare Zero Trust, service token. |
| `CF_ACCESS_CLIENT_SECRET` | optional | Cloudflare Access service token secret. | Cloudflare Zero Trust, service token. |
| `WHATSAPP_OWNER_NUMBER` | optional | Your number, digits with country code. Without it the dashboard runs alone and no WhatsApp. | Your phone. |
| `GITHUB_TOKEN` | optional | Ranks your repos. Needs `gist` scope for draft previews. `post my work` only uses public repos. | GitHub settings, personal token. |
| `GITHUB_OWNER` | optional | Whose repos to rank. Default: the token's login. | Your GitHub login. |
| `WEBSITE_MCP_URL` | optional | Your website's MCP server URL. Without it, nothing is saved to the site. | Your website. |
| `WEBSITE_MCP_API_TOKEN` | optional | Bearer token for that MCP server. | Your website. |
| `SITE_BASE_URL` | optional | Public base URL of your site. Default `https://ch-varun.xyz`. | Your site. |
| `DEVTO_API_KEY` | optional | Dev.to cross-post key. | Dev.to settings, API keys. |
| `HASHNODE_TOKEN` | optional | Hashnode token. | Hashnode developer settings. |
| `HASHNODE_PUBLICATION_ID` | optional | Hashnode publication id. | Hashnode dashboard. |
| `GIPHY_API_KEY` | optional | GIF search key. | GIPHY developers. |
| `IMGFLIP_USER` | optional | Imgflip account name for memes. | Imgflip account. |
| `IMGFLIP_PASS` | optional | Imgflip password. | Imgflip account. |
| `IMGFLIP_API_KEY` | optional | Imgflip API key. | Imgflip. |
| `UNSPLASH_ACCESS_KEY` | optional | Cover image fallback. | Unsplash developers. |
| `BROWSER_MCP_URL` | optional | Hosted browser agent URL (research and posting). | Your browser agent deployment. |
| `BROWSER_MCP_API_KEY` | optional | Browser agent key. | Your browser agent deployment. |
| `BROWSER_CF_ACCESS_CLIENT_ID` | optional | Cloudflare Access token for the browser host. Defaults to `CF_ACCESS_CLIENT_ID`. | Cloudflare Zero Trust. |
| `BROWSER_CF_ACCESS_CLIENT_SECRET` | optional | Its secret. Defaults to `CF_ACCESS_CLIENT_SECRET`. | Cloudflare Zero Trust. |
| `RESEARCH_SITES` | optional | Comma list of hosts the research browser may visit. | Your choice. |
| `MIROFISH_URL` | optional | MiroFish app URL. Empty means audience simulation is off. | The second Coolify app, see below. |
| `MIROFISH_BAR` | optional | Pass score 0 to 100. Default `50`. | Your choice. |
| `MIROFISH_AGENTS` | optional | Simulated agents. Default `10`. | Your choice. |
| `MIROFISH_ROUNDS` | optional | Simulation rounds. Default `3`. | Your choice. |
| `MIROFISH_TIMEOUT_S` | optional | Seconds to wait for a simulation. Default `900`. | Your choice. |
| `X_HANDLE` | optional | Your X handle. Needed for posting to X: the agent checks your profile after each post. | Your account. |
| `LINKEDIN_PROFILE_URL` | optional | Full profile URL (`https://www.linkedin.com/in/...`). Needed for posting to LinkedIn: the agent checks your profile after each post. | Your account. |
| `APP_NAME` | optional | Name shown in the dashboard. Default `MarketMe`. | Your choice. |

Fixed inside the container (do not set): `BLOG_AGENT_RUNS_DIR=/data`, `LOG_DIR=/data/logs`, `DASHBOARD_HOST=0.0.0.0`.

## Persistent volume

Coolify creates `marketme_data` on first deploy and mounts it at `/data`. The container runs as uid 1000 and the image sets `/data` to that owner, so it can write. If you see `Permission denied` under `/data`, run `chown -R 1000:1000` on the volume's host path.

## Update

Push to `main` and redeploy in Coolify. The volume stays. Before a risky update, take a backup (next section).

## Backup and restore

The SQLite files are in use while the app runs, so stop the app first.

1. In Coolify, stop the `marketme` service.
2. Back up: copy the `marketme_data` volume out, for example with a throwaway container:
   `docker run --rm -v marketme_data:/data -v "$PWD":/backup alpine tar czf /backup/marketme-data.tgz -C /data .`
3. Start the service again and check it is healthy.

Restore: stop the service, then `docker run --rm -v marketme_data:/data -v "$PWD":/backup alpine sh -c 'cd /data && tar xzf /backup/marketme-data.tgz'`, then start it. Keep the backup file private: it holds the WhatsApp session.

## One copy only

Run exactly one copy. Do not scale the service, and do not let a new deploy start before the old one stops. Coolify's default rolling update can overlap two containers for a moment. Stop the old one first, or accept that the second `serve` refuses to start. The agent takes an exclusive lock on the volume, so a second copy sharing the same volume exits with `Another `serve` already runs on this runs dir`. Never run a copy on your Mac at the same time.

## Optional: MiroFish audience simulation

`infra/mirofish/` is a second app: MiroFish backend, Neo4j and Ollama (embeddings only). It is a separate Coolify app from the same repo, with its own compose file.

- Memory: plan for 4 to 6 GB across its services. The Ollama image is about 3 GB compressed.
- Its scores are advice only until calibrated against real results. A failing score does not block you, and a passing one does not publish anything.
- Set `GROQ_API_KEY`, `NEO4J_PASSWORD` and `MIROFISH_SECRET_KEY` in that app (make the last two up: long random strings).
- It has no sign-in of its own. Never give it a public domain without Cloudflare Access or a similar lock in front: anyone who reaches it spends your Groq credit.
- Make the MiroFish backend reachable from the MarketMe container, then set `MIROFISH_URL` in MarketMe to its address. Its compose binds `127.0.0.1` only, so use a shared Docker network between the two apps. This wiring is not tested here.

## Trouble

| Symptom | Cause | Fix |
| --- | --- | --- |
| Compose error `set DASHBOARD_PASSWORD (16+ characters)` | Variable empty | Set `DASHBOARD_PASSWORD` in Coolify and redeploy. |
| Logs: `dashboard NOT started: DASHBOARD_PASSWORD is missing or under 16 characters` | Password too short | Use 16 characters or more. The agent still runs. |
| Container unhealthy, dashboard not reachable | Port or domain mismatch | Domain port must be `8080` (or `DASHBOARD_PORT`). |
| Logs: `Another \`serve\` already runs on this runs dir` | A second copy is running | Stop the other copy (Mac or old container). |
| `Permission denied` under `/data` | Volume owned by another uid | `chown -R 1000:1000` on the volume. |
| Health tab shows no QR | Already logged in, or still starting | Wait; press reconnect. If still none, check logs. |
| Links in WhatsApp messages point nowhere | `DASHBOARD_PUBLIC_URL` wrong | Set the `https://` domain and redeploy. |
| Posts never cross-post | Key missing | Check `DEVTO_API_KEY` / `HASHNODE_*`. Missing keys skip that network. |
| `docker compose config` shows secrets | It prints resolved values | Do not paste its output anywhere. |

## Local test (optional)

From the repo, with a throwaway password and no WhatsApp number:

```bash
DASHBOARD_PASSWORD=<16+ random chars> docker compose -p marketme-test up -d --build
```

Expose it on localhost only with an override file outside the repo that sets `ports: ["127.0.0.1:18080:8080"]` for the `marketme` service, and pass it with `-f`. Then `curl http://127.0.0.1:18080/healthz` should print `ok`. Clean up with `docker compose -p marketme-test down -v --rmi local`.
