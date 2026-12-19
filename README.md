# Oris Study App — Backend

Python & **FastAPI** backend service powering the **Oris Study App**—providing structured AI chat responses, course-management actions, and automated PDF text extraction.

- **Frontend Repo:** [TheTarnished1/paradigm-frontend](https://github.com/TheTarnished1/paradigm-frontend)
- **Live App:** [paradigm-frontend.vercel.app](https://paradigm-frontend.vercel.app)

---

## Key Features

- **Structured AI Chat (`POST /api/chat`):** Uses LangChain + Groq with JSON-schema structured outputs (`Pydantic`) to return both a conversational study reply and optional typed workspace actions (`ADD_COURSE`, `REMOVE_COURSE`).
- **PDF & Text Ingestion (`POST /api/upload`):** Accepts uploaded PDF and plain-text files (up to 10 MB), extracts page-by-page text, and returns bounded context ready for LLM queries.
- **Configurable CORS & Validation:** Enforces request/response validation via Pydantic models and origin allow-listing via `ALLOWED_ORIGINS`.

---

## Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic
- **AI & Document Parsing:** LangChain (`langchain-core`, `langchain-groq`), Groq API, PyPDF2
- **Deployment:** Render / Uvicorn ASGI server

---

## API Endpoints

### `POST /api/chat`
Accepts a user message, conversation history, and optional workspace/document context; returns a reply and optional structured action.

```json
{
  "message": "Add Algorithms 201 to my courses",
  "history": [],
  "context": ""
}
```

Response:
```json
{
  "reply": "Added Algorithms 201 to your study workspace.",
  "action": {
    "type": "ADD_COURSE",
    "payload": { "name": "Algorithms 201" }
  }
}
```

### `POST /api/upload`
Accepts a `multipart/form-data` `file` upload (`.pdf` or plain text, max 10 MB) and returns extracted text:

```json
{
  "extracted_text": "..."
}
```

---

## Local Setup

### 1. Create a virtual environment & install dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables
Create a `.env` file (or export variables):
```env
GROQ_API_KEY=your_groq_api_key
ALLOWED_ORIGINS=http://localhost:5173,https://paradigm-frontend.vercel.app
USER_PROFILE=Optional custom study profile context
```

### 3. Run the API server
```bash
uvicorn api:app --reload --port 8000
```

### 4. Run API tests
```bash
python test_api.py
```
