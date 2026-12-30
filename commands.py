import ast
import datetime
import operator
import os
import re
import urllib.parse
import webbrowser
import joblib
import requests
from user_profile import get_user_profile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIDENCE_THRESHOLD = 0.65

try:
    model = joblib.load(os.path.join(BASE_DIR, "intent_model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))
except Exception as e:
    print(f"Warning: Could not load intent model: {e}")
    model = None
    vectorizer = None

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def _try_calculate(command: str) -> str | None:
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", command, re.I)
    if pct:
        val = (float(pct.group(1)) / 100.0) * float(pct.group(2))
        return f"{pct.group(1)}% of {pct.group(2)} is **{val:g}**."

    expr_match = re.match(
        r"^(?:calculate|calc|what is|evaluate)?\s*([\d\s\+\-\*\/\(\)\.\%]+)\??$",
        command.strip(),
        re.I,
    )
    if expr_match:
        expr = expr_match.group(1).strip()
        if any(op in expr for op in "+-*/%"):
            try:
                tree = ast.parse(expr, mode="eval")
                res = _safe_eval(tree.body)
                return f"`{expr}` = **{res:g}**"
            except Exception:
                return None
    return None


def _try_wikipedia(command: str) -> str | None:
    match = re.match(r"^(?:who is|what is|tell me about)\s+(.+?)\??$", command.strip(), re.I)
    if not match:
        return None
    topic = match.group(1).strip()
    if len(topic.split()) > 5:
        return None
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic)}"
        resp = requests.get(url, headers={"User-Agent": "MeganAI/2.0"}, timeout=6)
        if resp.status_code == 200:
            extract = resp.json().get("extract")
            if extract:
                return extract
    except Exception:
        pass
    return None


def _extract_city(command: str, default_city: str = "Delhi") -> str:
    match = re.search(r"\b(?:in|at|for)\s+([a-zA-Z\s]+)", command, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip("?.!")
    return default_city or "Delhi"


def get_weather_report(city: str) -> str:
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        results = geo_resp.json().get("results")
        if not results:
            return f"I couldn't find weather data for '{city}'."

        loc = results[0]
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=10,
        )
        current = weather_resp.json().get("current", {})
        return (
            f"Current weather in **{loc.get('name', city)}**: "
            f"{current.get('temperature_2m')}°C, "
            f"humidity {current.get('relative_humidity_2m')}%, "
            f"wind {current.get('wind_speed_10m')} km/h."
        )
    except Exception as e:
        return f"Sorry, I couldn't fetch the weather right now ({e})."


def handle_command(
    command: str,
    web_mode: bool = False,
    user_name: str = "",
    home_city: str = "",
) -> str:
    text = command.strip().lower()
    if not text:
        return "__USE_LLM__"

    calc_result = _try_calculate(command)
    if calc_result:
        return calc_result

    if model is None or vectorizer is None:
        return "__USE_LLM__"

    try:
        X = vectorizer.transform([text])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            if float(probs.max()) < CONFIDENCE_THRESHOLD:
                wiki = _try_wikipedia(command)
                if wiki and not any(
                    os.getenv(k) for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY")
                ):
                    return wiki
                return "__USE_LLM__"
            prediction = model.classes_[probs.argmax()]
        else:
            prediction = model.predict(X)[0]

        if prediction == "greet":
            import random
            name = get_user_profile("assistant_name", "Megan")
            if user_name:
                greetings = [
                    f"Hello {user_name}! I'm {name}. How can I help you today?",
                    f"Hey {user_name}! What are we working on today?",
                    f"Hi {user_name}! Ready whenever you are.",
                ]
            else:
                greetings = [
                    f"Hello! I'm {name}. How can I help you today?",
                    f"Hey there! I'm {name}. What can I do for you?",
                    f"Hi! I'm {name}. Ask me anything!",
                ]
            return random.choice(greetings)

        if prediction == "tell_time":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is **{now}**."

        if prediction == "ask_name":
            return f"My name is {get_user_profile('assistant_name', 'Megan')}."

        if prediction == "ask_creator":
            return f"I was created by {get_user_profile('creator_name', 'Neha Giri Goswami')}."

        if prediction == "play_music":
            if not web_mode:
                webbrowser.open("https://open.spotify.com/")
                return "Opening Spotify for you."
            return "Here is Spotify to play your music: https://open.spotify.com/"

        if prediction == "exit":
            return "Goodbye! Have a great day."

        if prediction == "get_weather":
            city = _extract_city(command, default_city=home_city or "Delhi")
            return get_weather_report(city)

        if prediction == "ask_my_age":
            age = get_user_profile("user_age", None)
            return f"You told me you are {age} years old." if age else "I don't know your age yet."

        return "__USE_LLM__"

    except Exception as e:
        print(f"Command error: {e}")
        return "__USE_LLM__"
