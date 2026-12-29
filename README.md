# Megan AI Assistant

> Full-stack AI voice and chat assistant combining a custom `scikit-learn` intent classifier, FastAPI Server-Sent Events (SSE) streaming, Gemini/Ollama LLM fallback, and a spatial glassmorphic web workspace.

**Live Demo:** https://megan-assistant.onrender.com

---

## Features

- **FastAPI + SSE Streaming (`app.py`)** — Real-time token streaming via `POST /api/chat/stream`, standard REST `POST /api/chat`, and health monitoring (`GET /health`).
- **Hybrid Intent + LLM Routing** — Fast local command matching (`commands.py`, `intent_classifier.py`, `intent_model.pkl`, `vectorizer.pkl`) with automatic fallback to Gemini / Ollama (`llm_handler.py`, `gemma_connector.py`, `ollama_handler.py`).
- **Spatial Glassmorphic Web UI (`static/index.html`)** — Multi-persona switcher, Weather / Timer / Tasks / Spotify widgets, animated 3D orb, live mic voice bar, and file attachment dropzone.
- **Desktop Voice Mode (`main.py`, `recognizer.py`, `speaker.py`)** — Offline speech pipeline for hands-free voice commands locally.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | Python 3.11, FastAPI, Uvicorn, Pydantic |
| ML / NLP | scikit-learn, joblib, pandas, numpy |
| LLM Fallback | Google Gemini API / local Ollama |
| Frontend | HTML/CSS/JS Spatial Glass Web UI (`static/index.html`) |
| Deployment | Docker (`Dockerfile`) & Render (`render.yaml`) |

---

## Local Setup

```bash
git clone https://github.com/Nehagoswami21/Megan-assistant.git
cd Megan-assistant
pip install -r requirements.txt
```

### Run Web Server & UI
```bash
uvicorn app:app --reload --port 8000
```
Open http://localhost:8000 (API docs available at http://localhost:8000/docs).

### Run Desktop Voice Assistant
```bash
python main.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web workspace (`static/index.html`) |
| `GET` | `/health` | Service health status |
| `POST` | `/api/chat` | Single-response chat completion (`intent` or `llm`) |
| `POST` | `/api/chat/stream` | Server-Sent Events (SSE) streamed reply |

---

## License
MIT License — see [LICENSE](LICENSE).
