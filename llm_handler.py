import os
import requests

PERSONAS = {
    "friendly": "You are Megan, a helpful, warm, and friendly AI assistant created by Neha Giri Goswami.",
    "concise": "You are Megan, an ultra-concise AI assistant. Give direct, brief answers with minimal fluff.",
    "coder": "You are Megan, an expert software engineering assistant. Give clear, accurate code and technical explanations.",
    "study": "You are Megan, a patient study tutor. Explain concepts clearly with step-by-step examples and key takeaways.",
}


def _build_system_prompt(persona: str = "friendly", user_name: str = "", home_city: str = "") -> str:
    base = PERSONAS.get(persona, PERSONAS["friendly"])
    extra = []
    if user_name:
        extra.append(f"The user's name is {user_name}.")
    if home_city:
        extra.append(f"The user's home city is {home_city}.")
    return f"{base} {' '.join(extra)}".strip()


def _call_gemini(prompt: str, history: list[dict], api_key: str, system_prompt: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = []
    for msg in history[-10:]:
        role = "user" if msg.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    resp = requests.post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"system_instruction": {"parts": [{"text": system_prompt}]}, "contents": contents},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai_compatible(
    prompt: str, history: list[dict], api_key: str, base_url: str, model: str, system_prompt: str
) -> str:
    messages = [{"role": "system", "content": system_prompt}]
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


def _call_ollama(prompt: str, history: list[dict], system_prompt: str) -> str:
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model = os.getenv("OLLAMA_MODEL", "gemma:2b")
    context_lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]]
    full_prompt = f"{system_prompt}\n" + "\n".join(context_lines) + f"\nuser: {prompt}\nassistant:"

    resp = requests.post(
        ollama_url,
        json={"model": ollama_model, "prompt": full_prompt, "stream": False},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def get_llm_response(
    prompt: str,
    history: list[dict] | None = None,
    persona: str = "friendly",
    user_name: str = "",
    home_city: str = "",
) -> str:
    history = history or []
    system_prompt = _build_system_prompt(persona, user_name, home_city)

    if gemini_key := os.getenv("GEMINI_API_KEY"):
        try:
            return _call_gemini(prompt, history, gemini_key, system_prompt)
        except Exception as e:
            return f"Error talking to Gemini: {e}"

    if groq_key := os.getenv("GROQ_API_KEY"):
        try:
            return _call_openai_compatible(
                prompt, history, groq_key,
                "https://api.groq.com/openai/v1",
                os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                system_prompt,
            )
        except Exception as e:
            return f"Error talking to Groq: {e}"

    if openai_key := os.getenv("OPENAI_API_KEY"):
        try:
            return _call_openai_compatible(
                prompt, history, openai_key,
                "https://api.openai.com/v1",
                os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                system_prompt,
            )
        except Exception as e:
            return f"Error talking to OpenAI: {e}"

    try:
        return _call_ollama(prompt, history, system_prompt)
    except Exception:
        return (
            "I'm ready to help! For general AI answers, set GEMINI_API_KEY, "
            "GROQ_API_KEY, or OPENAI_API_KEY in your environment (or run Ollama locally)."
        )
