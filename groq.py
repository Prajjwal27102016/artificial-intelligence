# groq.py  (pip install openai python-dotenv)
# Reads your key from a .env file next to this file (or from the computer's environment), so no key is ever written in the code.
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).with_name(".env"))   # a variable already set in the computer's environment wins over the .env file

GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
# Optional: GROQ_MODELS=model-one,model-two in .env replaces the list above (models are tried in this order)
MODELS = [m.strip() for m in os.getenv("GROQ_MODELS", "").split(",") if m.strip()] or DEFAULT_MODELS


def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    key = os.getenv("GROQ_API_KEY", "").strip().strip("\"'")
    if not key or key == "YOUR_GROQ_API_KEY":
        return "Error: add your key to the .env file (copy .env.example to .env), like this:  GROQ_API_KEY=gsk_..."
    c = OpenAI(api_key=key, base_url=GROQ_URL)

    last_err = None
    for m in MODELS:
        try:
            # gpt-oss models think before they answer; "low" keeps the thinking short so the answer fits
            extra = {"reasoning_effort": "low"} if "gpt-oss" in m else {}
            r = c.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
            )
            text = r.choices[0].message.content
            if text and text.strip():
                return text
            last_err = Exception(f"{m} gave an empty answer")  # try the next model
        except Exception as e:
            last_err = e

    return (
        "Groq model failed.\n"
        f"Tried models: {MODELS}\n"
        "Fix:\n"
        "1) Wait a minute and run again (the free plan allows 30 requests a minute).\n"
        "2) Check that GROQ_API_KEY in your .env file is correct.\n"
        "3) Pick another model from https://console.groq.com/docs/models and put it in GROQ_MODELS in .env.\n"
        f"Details: {type(last_err).__name__}: {last_err}"
    )

