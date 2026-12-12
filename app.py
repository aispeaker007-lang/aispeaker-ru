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

# Русский голос: "ru-RU-DmitryNeural" (мужской) или "ru-RU-SvetlanaNeural" (женский)
VOICE = "ru-RU-SvetlanaNeural"
MODEL = "gemini-3.5-flash-lite"


async def text_to_mp3(text, output_path):
    try:
        communicate = edge_tts.Communicate(text, "ru-RU-SvetlanaNeural")
        await communicate.save(output_path)
    except Exception:
        tts = gTTS(text=text, lang="ru")
        tts.save(output_path)


@app.route("/", methods=["GET"])
def index():
    return "AI Speaker is running!", 200


@app.route("/ask", methods=["POST"])
def ask():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "GEMINI_API_KEY not set", 500

    raw_audio = request.get_data()
    if not raw_audio:
        return "No audio received", 400

    # Упаковываем сырой 8-битный 8 кГц сигнал с ESP32 в WAV
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(raw_audio)
    wav_bytes = wav_io.getvalue()

    # Отправляем аудио в Gemini
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            (
                "Ты голосовой помощник. Послушай вопрос пользователя в аудио и сразу дай "
                "короткий и понятный ответ на русском языке (1-2 предложения, обычный текст "
                "без звёздочек и списков). НЕ повторяй и НЕ переписывай сам вопрос — сразу отвечай по сути."
            ),
        ],
    )
    answer_text = (response.text or "Я не расслышал, повтори пожалуйста.").strip()

    # Озвучиваем текст в MP3 и переводим через ffmpeg в PCM 16 кГц / 16 бит / моно
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = tmp.name

    try:
        asyncio.run(text_to_mp3(answer_text, mp3_path))
        pcm_data = subprocess.check_output(
            [
                "ffmpeg", "-y", "-i", mp3_path,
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
