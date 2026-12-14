import os
import io
import wave
import asyncio
import tempfile
import subprocess
from flask import Flask, request, Response
from google import genai
from google.genai import types
from gtts import gTTS
import edge_tts

app = Flask(__name__)

VOICE = "ru-RU-SvetlanaNeural"
MODEL = "gemini-3.5-flash-lite"


async def text_to_mp3(text, output_path):
    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await asyncio.wait_for(communicate.save(output_path), timeout=2.5)
    except Exception:
        tts = gTTS(text=text, lang="ru")
        tts.save(output_path)


@app.route("/", methods=["GET"])
def index():
    return "AI Speaker запущен!", 200


@app.route("/ask", methods=["POST"])
def ask():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY не установлен", 500

    raw_audio = request.get_data()
    if not raw_audio:
        return "Аудио не получено", 400

    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(raw_audio)
    wav_bytes = wav_io.getvalue()

    system_prompt = (
        "Ты голосовой помощник. Отвечай сразу по сути на русском языке, "
        "максимум 1-2 коротких предложения, обычным текстом без символов и списков. "
        "НЕ повторяй вопрос пользователя."
    )

    client = genai.Client(api_key=api_key)
    response = None

    for current_model in [MODEL, "gemini-2.5-flash"]:
        try:
            response = client.models.generate_content(
                model=current_model,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=100,
                ),
                contents=[
                    "Ответь на вопрос в аудио:",
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                ],
            )
            break
        except Exception:
            continue

    answer_text = (
        response.text.strip()
        if response and response.text
        else "Повтори вопрос, пожалуйста."
    )

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = tmp.name

    try:
        asyncio.run(text_to_mp3(answer_text, mp3_path))
        pcm_data = subprocess.check_output(
            [
                "ffmpeg", "-y", "-i", mp3_path,
                "-af", "volume=2.2",
                "-f", "s16le", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", "pipe:1",
            ],
            stderr=subprocess.DEVNULL,
        )
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)

    return Response(pcm_data, mimetype="application/octet-stream")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
