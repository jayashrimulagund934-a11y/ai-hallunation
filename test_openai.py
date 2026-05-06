import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found in .env. Add your Groq key there.")

api_key = api_key.strip()
print("Using GROQ API key prefix:", api_key[:8] + "...", "length:", len(api_key))

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

try:
    response = requests.post(
        f"{GROQ_BASE_URL}/responses",
        headers=headers,
        json={"model": "openai/gpt-oss-20b", "input": "Hello"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    print(data.get("output_text") or data.get("output", ""))
except requests.exceptions.HTTPError as e:
    print("Groq API HTTP error:", e.response.status_code, e.response.text)
except Exception as e:
    print("Unexpected error:", e)
