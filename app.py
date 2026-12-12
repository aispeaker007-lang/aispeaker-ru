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

# Русский голос: "ru-RU-SvetlanaNeural" (женский) или "ru-RU-DmitryNeural" (мужской)
VOICE = "ru-RU-SvetlanaNeural"
MODEL = "gemini-3.5-flash-lite"

# Память последних сообщений
chat_history = []


async def text_to_mp3(text, output_path):
    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(output_path)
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

    # Упаковываем сырой 8-битный сигнал 8000 Гц в WAV
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(raw_audio)
    wav_bytes = wav_io.getvalue()

    # Формируем контекст из памяти
    history_block = ""
    if chat_history:
        history_block = (
            "Контекст предыдущего разговора (используй, если новый вопрос связан с прошлым):\n"
            + "\n".join(chat_history[-3:])
            + "\n\n"
        )

    system_prompt = (
        "Ты умный голосовой помощник. Пользователь задаёт тебе вопрос голосом в аудиофайле. "
        "Твоя задача — сразу дать понятный, полезный и развёрнутый ответ на русском языке (3-4 предложения). "
        "Пиши обычным разговорным текстом без звёздочек, списков, смайликов и лишних символов. "
        "СТРОГО ЗАПРЕЩЕНО повторять, цитировать или расшифровывать вопрос пользователя — сразу отвечай по сути."
    )

    # Отправляем аудио в Gemini
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
        ),
        contents=[
            f"{history_block}Послушай вопрос в аудио и ответь на него:",
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
        ],
    )
    answer_text = (response.text or "Я не расслышала вопрос, повтори пожалуйста.").strip()

    # Сохраняем ответ в память
    chat_history.append(f"Предыдущий ответ ассистента: {answer_text}")
    if len(chat_history) > 3:
        chat_history.pop(0)

    # Озвучиваем текст в MP3 и переводим через ffmpeg в PCM 16кГц с усилением громкости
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
    
