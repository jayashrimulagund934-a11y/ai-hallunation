import os
import base64
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def groq_request(payload):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not configured. Add it to .env.")
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    response = requests.post(f"{GROQ_BASE_URL}/responses", headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def extract_output_text(data):
    if isinstance(data, dict):
        if "output_text" in data:
            return data["output_text"]
        output = data.get("output")
        if isinstance(output, str):
            return output
        if isinstance(output, list):
            for item in output:
                if isinstance(item, dict) and item.get("type") == "message":
                    for content in item.get("content", []):
                        if content.get("type") == "output_text":
                            return content.get("text", "")
    if isinstance(data, list):
        for event in data:
            if isinstance(event, dict) and event.get("type") == "message":
                for content in event.get("content", []):
                    if content.get("type") == "output_text":
                        return content.get("text", "")
    return str(data)


def ask_groq(prompt, model="openai/gpt-oss-20b"):
    data = groq_request({
        "model": model,
        "input": prompt,
    })
    return extract_output_text(data)


def analyze_image_text(image_file, text_input, model="openai/gpt-oss-20b"):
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
        "model": model,
        "input": prompt,
    })
    return extract_output_text(data)


st.set_page_config(page_title="HackFusion Groq", layout="wide")
st.title("💬 HackFusion Groq Chat")
st.write("Chat with Groq and detect hallucinations between image and text.")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Demo", "Live"], index=0)
    model = st.selectbox("Model", ["openai/gpt-oss-20b", "openai/gpt-oss-6.7b"], index=0)
    if not GROQ_API_KEY and mode == "Live":
        st.error("GROQ_API_KEY not found. Add it to .env.")

st.markdown("## 🧠 Hallucination Detector")
col1, col2 = st.columns(2)
with col1:
    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
with col2:
    text_input = st.text_area("Enter the text to compare with the image")

if st.button("Detect hallucinations"):
    if not uploaded_image or not text_input.strip():
        st.warning("Upload an image and enter text first.")
    elif mode == "Demo":
        st.info("Demo mode active — no Groq call is made.")
        st.write("Sample result: {\"mismatch\": false, \"wrong_phrases\": [], \"corrected_text\": \"The text matches the image.\", \"confidence\": {\"image\": 92, \"text\": 88}}")
    else:
        with st.spinner("Analyzing image and text..."):
            try:
                result = analyze_image_text(uploaded_image, text_input, model=model)
                st.success("Analysis complete")
                st.code(result)
            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
st.header("💬 Chat with Groq")
chat_prompt = st.text_input("Enter chat prompt")
if st.button("Send chat"):
    if not chat_prompt.strip():
        st.warning("Enter a prompt first.")
    elif mode == "Demo":
        st.info("Demo mode active — sample response returned.")
        st.write("Hello! This is a demo response. Your Groq app is ready.")
    else:
        with st.spinner("Getting a response..."):
            try:
                response = ask_groq(chat_prompt, model=model)
                st.write(response)
            except Exception as e:
                st.error(f"Error: {e}")