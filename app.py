import json
import os
import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from commands import handle_command, model as intent_model
from llm_handler import PERSONAS, get_llm_response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="Megan AI Assistant", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    persona: str = "friendly"
    user_name: str = ""
    home_city: str = ""


class ChatResponse(BaseModel):
    reply: str
    source: str


@app.get("/health")
def health():
    return {"status": "ok", "assistant": "Megan"}


@app.get("/api/status")
def system_status():
    providers = [
        name
        for name, env_var in (
            ("gemini", "GEMINI_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
        )
        if os.getenv(env_var)
    ]
    return {
        "assistant": "Megan",
        "version": app.version,
        "intent_model_loaded": intent_model is not None,
        "personas": list(PERSONAS.keys()),
        "configured_providers": providers or ["ollama_or_fallback"],
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


def _resolve_reply(req: ChatRequest) -> tuple[str, str]:
    result = handle_command(
        req.message,
        web_mode=True,
        user_name=req.user_name,
        home_city=req.home_city,
    )
    if result == "__USE_LLM__":
        reply = get_llm_response(
            req.message,
            history=req.history,
            persona=req.persona,
            user_name=req.user_name,
            home_city=req.home_city,
        )
        return reply, "llm"
    return result, "intent"


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    reply, source = _resolve_reply(req)
    return ChatResponse(reply=reply, source=source)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    reply, source = _resolve_reply(req)

    def event_gen():
        words = reply.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == 0 else " " + word
            yield f"data: {json.dumps({'token': chunk, 'source': source})}\n\n"
            time.sleep(0.018)
        yield f"data: {json.dumps({'done': True, 'source': source})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
