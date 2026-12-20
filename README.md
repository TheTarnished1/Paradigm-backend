# Oris Study App API (Frontier v4)

FastAPI backend for the Oris Study App. Handles real-time SSE streaming tutoring, multi-model failover on Groq, PDF/text/Markdown note extraction with page-indexed chunks, structured study-deck compilation, Feynman teach-back diagnostics, multi-note comparison, and optional cross-device workspace sync on **Neon Lakebase Postgres**.

The same app contract is deployed at `api/index.py` in `paradigm-frontend` for Vercel serverless hosting (exact parity except local `python-dotenv` loading).

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, active model, failover chain, and whether `GROQ_API_KEY` / `DATABASE_URL` are configured |
| `POST` | `/api/chat` | Non-streaming tutor chat, passage explanation, quiz generation/grading, Feynman evaluation, and multi-note comparison with optional course actions |
| `POST` | `/api/chat/stream` | Server-Sent Events (`text/event-stream`) token streaming with pre-first-token model failover, emitting `meta`, `token`, `diagnostic`, `action`, `done`, and `error` events |
| `POST` | `/api/upload` | Extracts normalized text and grounded chunks from `.pdf`, `.txt`, or `.md` files (4 MB max, truncated to 30,000 chars) |
| `POST` | `/api/notes/compile` | Compiles raw study notes into structured study plates (concept, formulas, exam traps, worked example, source refs) |
| `POST` | `/api/workspace/create` | Provisions a new Neon-backed workspace and returns `{ workspaceId, syncToken }` |
| `GET` / `PUT` | `/api/workspace` | Pulls or persists full workspace snapshots (courses, SM-2 schedule, mistakes, pinned sources, calibration, and 14-day `activityLog`) authenticated via `X-Oris-Workspace-Id` and `X-Oris-Sync-Token` |

### Supported Tasks & Failover Chain

- **Tasks:** `tutor_chat`, `explain_selection`, `quiz_generate`, `quiz_grade`, `feynman_evaluate`, `compare_sources`
- **Model Failover Chain:** `[GROQ_MODEL or "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]`
- **Cold-Start Optimization:** Lazy imports for `langchain_groq`, `langchain_core`, `pypdf`, and `psycopg` keep module import latency under `500 ms`.

### Supported Study Profiles

`deep_academic`, `focus_flow`, `lexical_clarity`, `direct_literal`, `scaffolded_mastery`

### Limits

- Max upload size: `4 MB` (`4 * 1024 * 1024` bytes)
- Max extracted text: `30,000` characters
- Max message length: `4,000` characters
- Max profile / custom note length: `2,000` characters
- Max study context length: `6,000` characters
- Max history turns forwarded to LLM: `10`
- Max grounding chunks per request: `6`

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | For LLM routes | unset | Groq API key (missing key returns HTTP `503` on LLM endpoints; server still boots) |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Primary Groq chat model (automatically fails over through `MODEL_CHAIN`) |
| `DATABASE_URL` | For Cloud Sync | unset | Neon Lakebase Postgres connection string |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated list of allowed CORS origins |
| `VERCEL_FORCE_PYTHON_STREAMING` | Vercel SSE | unset | Set to `1` in Vercel project env vars to stream SSE frames without buffering |

Local development loads `.env` via `python-dotenv`.

## Local Setup & Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

## Testing

```powershell
python test_api.py
```

`test_api.py` runs offline against FastAPI `TestClient` with monkeypatched LLM/DB adapters (covers health, chat, SSE streaming, failover, Feynman diagnostic trailer parsing, upload, note compilation, and workspace sync).

## Repository Layout

- `api.py` — FastAPI application
- `schema.sql` — Neon Lakebase Postgres DDL (`oris_workspaces`, `oris_courses`, `oris_progress`, `oris_mistakes`, `oris_sources`)
- `test_api.py` — offline endpoint, SSE, failover, and validation test suite
- `requirements.txt` — pinned runtime dependencies
- `legacy/` — archived Slack/CLI prototype files
