import datetime
import os
import re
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


def _extract_city(command: str) -> str:
    match = re.search(r"\b(?:in|at|for)\s+([a-zA-Z\s]+)", command, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip("?.!")
    return "Delhi"


def get_weather_report(city: str) -> str:
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo_data = geo_resp.json()
        results = geo_data.get("results")
        if not results:
            return f"I couldn't find weather data for '{city}'."

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        resolved_name = loc.get("name", city)

        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=10,
        )
        current = weather_resp.json().get("current", {})
        temp = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")
        return (
            f"Current weather in {resolved_name}: {temp}°C, "
            f"humidity {humidity}%, wind {wind} km/h."
        )
    except Exception as e:
        return f"Sorry, I couldn't fetch the weather right now ({e})."


def handle_command(command: str, web_mode: bool = False) -> str:
    text = command.strip().lower()
    if not text or model is None or vectorizer is None:
        return "__USE_LLM__"

    try:
        X = vectorizer.transform([text])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            max_prob = float(probs.max())
            if max_prob < CONFIDENCE_THRESHOLD:
                return "__USE_LLM__"
            prediction = model.classes_[probs.argmax()]
        else:
            prediction = model.predict(X)[0]

        if prediction == "greet":
            name = get_user_profile("assistant_name", "Megan")
            return f"Hello! I'm {name}. How can I help you today?"

        if prediction == "tell_time":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is {now}."

        if prediction == "ask_name":
            name = get_user_profile("assistant_name", "Megan")
            return f"My name is {name}."

        if prediction == "ask_creator":
            creator = get_user_profile("creator_name", "Neha Giri Goswami")
            return f"I was created by {creator}."

        if prediction == "play_music":
            if not web_mode:
                webbrowser.open("https://open.spotify.com/")
                return "Opening Spotify for you."
            return "Here is Spotify to play your music: https://open.spotify.com/"

        if prediction == "exit":
            return "Goodbye! Have a great day."

        if prediction == "get_weather":
            city = _extract_city(command)
            return get_weather_report(city)

        if prediction == "ask_my_age":
            age = get_user_profile("user_age", None)
            if age:
                return f"You told me you are {age} years old."
            return "I don't know your age yet."

        return "__USE_LLM__"

    except Exception as e:
        print(f"Command error: {e}")
        return "__USE_LLM__"
