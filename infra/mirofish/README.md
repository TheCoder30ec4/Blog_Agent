# MiroFish audience simulation

Separate service (MiroFish-Offline, AGPL-3.0, pinned commit `313fe642`). The blog agent only talks to it over REST
(`agents/tools/mirofish.py`); it never imports or copies its code.

## Setup
1. `cp .env.example .env`, fill `GROQ_API_KEY`, `NEO4J_PASSWORD`, `MIROFISH_SECRET_KEY`.
2. `docker compose up -d --build` (first start also pulls the `nomic-embed-text` embedding model, one-shot `ollama-pull`).
3. `curl http://127.0.0.1:5001/health`, then set `MIROFISH_URL=http://127.0.0.1:5001` for the agent. Empty = simulation off.

Coolify: create an application from this folder (Docker Compose, base directory `infra/mirofish`) and set the three secrets.
Nothing uses host paths. If the agent runs in another Coolify application, point `MIROFISH_URL` at the internal service URL.

## Ports and memory
Only the backend is published, on `127.0.0.1:5001` (override with `MIROFISH_PORT`). Neo4j and Ollama stay internal.
Limits: neo4j 1.5 GB, ollama 1.5 GB, backend 2 GB (about 5 GB total).

## Notes
- LLM is Groq `openai/gpt-oss-20b` for all MiroFish work; Ollama only makes embeddings.
- Build patches (the build fails if the pinned source no longer matches): LLM concurrency from `MIROFISH_LLM_CONCURRENCY`,
  and `--no-wait` so a run completes.
- Everything it produces is untrusted text.
