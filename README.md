# AI-Powered Dental Image Analysis and Recommendation Platform

## Prerequisites

- Python 3.10+
- Node.js 18+
- A trained YOLOv8 weights file at `models/best.pt`
- Optional `GEMINI_API_KEY` for Gemini API analysis and chat (falls back to rule-based responses when unset)

## Backend

```powershell
cd "C:\Users\rohit\Downloads\AI dental care"
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

The API and built React dashboard run together at `http://localhost:5000`, and `python app.py` opens the dashboard automatically in your browser (set `AUTO_OPEN_BROWSER=false` to disable auto-opening).

## Frontend (optional dev server)

```powershell
cd "C:\Users\rohit\Downloads\AI dental care\frontend"
npm install
npm run build
```

For hot-reload development, run `npm run dev` to serve the UI at `http://localhost:5173`. Set `VITE_API_BASE_URL` if the backend uses another URL. The dashboard can capture an image from the device camera; allow camera permission when prompted. Browser camera access requires localhost or HTTPS.

Reports are downloaded as PDF files including the YOLO annotated image.

LLM analysis and the post-analysis AI Dentist chat are composed with LangChain `ChatPromptTemplate` and `StrOutputParser` backed by the Google GenAI Interactions API (`google-genai`), falling back to the built-in rule-based logic when unavailable.

### Enable Gemini API

1. Copy `.env.example` to `.env` if you have not already.
2. Set `GEMINI_API_KEY` in `.env` or your system environment, and optionally set `GEMINI_MODEL` (defaults to `gemini-3.5-flash-lite`). Do not paste keys into chat or commit `.env`.
3. Restart the Flask backend. `GET /api/health` should report `llm_provider: "available"` and `Gemini (Google GenAI)`.

The dashboard marks each assessment as either an LLM-generated assessment or a rule-based fallback. An unset token, unavailable endpoint, or failed model request will continue to return a clearly marked fallback rather than pretending an LLM response was generated.

Health status is available at `GET /api/health`. Upload an image to `POST /api/analyze` with multipart field `image` and optional `symptoms`, and ask follow-up questions via `POST /api/chat`.
