# Oris Study App API

FastAPI backend for the Oris Study App. Handles adaptive tutoring chat, PDF/text/Markdown note extraction with page-indexed chunks, and structured study-deck compilation via Groq (`openai/gpt-oss-20b` by default).

The same app contract is deployed at `api/index.py` in `paradigm-frontend` for Vercel serverless hosting.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, active model, and whether `GROQ_API_KEY` is configured |
| `POST` | `/api/chat` | Structured tutor chat, passage explanation, quiz generation, and quiz grading with preset directives, grounding chunks, and optional course actions |
| `POST` | `/api/upload` | Extracts normalized text and grounded chunks from `.pdf`, `.txt`, or `.md` files (4 MB max, truncated to 30,000 chars) |
| `POST` | `/api/notes/compile` | Compiles raw study notes into structured topics (concept, formulas, exam tips, worked example, source refs) |

### Supported Tutor Presets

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
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq chat model name |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated list of allowed CORS origins |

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

`test_api.py` runs offline against FastAPI `TestClient` with monkeypatched synapses (requires `httpx`).

## Repository Layout

- `api.py` — FastAPI application
- `test_api.py` — offline endpoint and validation test suite
- `requirements.txt` — pinned runtime dependencies
- `legacy/` — archived Slack/CLI prototype files
