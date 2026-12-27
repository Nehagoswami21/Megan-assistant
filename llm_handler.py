import os
import requests

SYSTEM_PROMPT = (
    "You are Megan, a helpful, friendly, and concise AI assistant "
    "created by Neha Giri Goswami. Answer clearly and naturally."
)


def _call_gemini(prompt: str, history: list[dict], api_key: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    contents = []
    for msg in history[-10:]:
        role = "user" if msg.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    resp = requests.post(
        url,
        json={
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": contents,
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai_compatible(
    prompt: str, history: list[dict], api_key: str, base_url: str, model: str
) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history[-10:]:
        messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": messages},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_ollama(prompt: str, history: list[dict]) -> str:
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model = os.getenv("OLLAMA_MODEL", "gemma:2b")
    context_lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]]
    full_prompt = f"{SYSTEM_PROMPT}\n" + "\n".join(context_lines) + f"\nuser: {prompt}\nassistant:"

    resp = requests.post(
        ollama_url,
        json={"model": ollama_model, "prompt": full_prompt, "stream": False},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def get_llm_response(prompt: str, history: list[dict] | None = None) -> str:
    history = history or []

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            return _call_gemini(prompt, history, gemini_key)
        except Exception as e:
            return f"Error talking to Gemini: {e}"

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            return _call_openai_compatible(
                prompt,
                history,
                groq_key,
                "https://api.groq.com/openai/v1",
                os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            )
        except Exception as e:
            return f"Error talking to Groq: {e}"

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            return _call_openai_compatible(
                prompt,
                history,
                openai_key,
                "https://api.openai.com/v1",
                os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            )
        except Exception as e:
            return f"Error talking to OpenAI: {e}"

    try:
        return _call_ollama(prompt, history)
    except Exception:
        return (
            "I'm ready to help! For general AI answers, set GEMINI_API_KEY, "
            "GROQ_API_KEY, or OPENAI_API_KEY in your environment (or run Ollama locally)."
        )
