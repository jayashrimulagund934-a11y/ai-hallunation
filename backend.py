from dotenv import load_dotenv
import requests
import base64
import os

# Load environment variables first
load_dotenv()

# Get API key from .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if GROQ_API_KEY:
    GROQ_API_KEY = GROQ_API_KEY.strip()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def groq_request(payload):
    if not GROQ_API_KEY:
        raise RuntimeError("Groq API key not configured. Add GROQ_API_KEY to .env file.")
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    response = requests.post(f"{GROQ_BASE_URL}/responses", headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def analyze(image_file, text_input):
    # Convert image to base64
    image_bytes = image_file.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt = f"""
    You are an AI system that detects hallucinations between image and text.

    Return output in JSON format:

    {{
      "mismatch": true/false,
      "wrong_phrases": [],
      "corrected_text": "",
      "confidence": {{
        "image": 0-100,
        "text": 0-100
      }}
    }}

    Text: {text_input}
    """

    data = groq_request({
        "model": "openai/gpt-oss-20b",
        "input": prompt,
    })

    return data.get("output_text") or data.get("output", "")